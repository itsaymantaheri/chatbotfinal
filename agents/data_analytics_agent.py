"""
STATOUR Data Analytics Agent — Fixed
======================================
Handles ANY dataset (Excel/CSV). Auto-detects schema.
Connected to Web Search for context enrichment.
Generates interactive Plotly charts.

Fixes from original:
- Uses BaseAgent (eliminates duplicated code)
- Secure exec() with timeout, restricted builtins, and safe print
- Thread-safe stdout capture (no more sys.stdout swap)
- Fixed retry loop off-by-one (was range(1, MAX_RETRIES) = only 2 retries)
- Proper temperature (0.1, not 1.0) for code generation
- Proper max_tokens (4096, not 1024) to prevent code truncation
- DataFrame copy in exec to prevent mutation of source data
- Structured logging throughout
- Integrated with shared cache and logger

Usage:
    from agents.data_analytics_agent import DataAnalyticsAgent

    agent = DataAnalyticsAgent()
    response = agent.chat("Top 5 nationalités en 2024")
    response = agent.chat("Montre l'évolution mensuelle")
"""

import os
import sys
import re
import glob
import signal
import contextlib
from io import StringIO
from datetime import datetime
from typing import Optional, List, Dict, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np

try:
    import plotly.express as px
    import plotly.graph_objects as go
    PLOTLY_AVAILABLE = True
except ImportError:
    px = None
    go = None
    PLOTLY_AVAILABLE = False

from config.settings import (
    SYSTEM_PROMPTS,
    ANALYTICS_TEMPERATURE,
    ANALYTICS_MAX_COMPLETION_TOKENS,
    DATA_DIR,
    CHARTS_DIR,
    MAX_CODE_RETRIES,
    EXEC_TIMEOUT_SECONDS,
)
from utils.base_agent import BaseAgent
from utils.logger import get_logger

logger = get_logger("statour.analytics")


# ══════════════════════════════════════════════════════════════════════════════
# Constants
# ══════════════════════════════════════════════════════════════════════════════

# History limit for analytics (system prompt can be large with schema)
ANALYTICS_MAX_HISTORY = 20

# French month names for date enrichment
MONTH_NAMES_FR = {
    1: "Janvier", 2: "Fevrier", 3: "Mars", 4: "Avril",
    5: "Mai", 6: "Juin", 7: "Juillet", 8: "Aout",
    9: "Septembre", 10: "Octobre", 11: "Novembre", 12: "Decembre",
}

# ══════════════════════════════════════════════════════════════════════════════
# Code Security
# ══════════════════════════════════════════════════════════════════════════════

# Blocked keywords in generated code — much stronger than original
BLOCKED_KEYWORDS = [
    # OS / filesystem
    "import os", "import sys", "import subprocess", "import shutil",
    "subprocess", "shutil", "rmdir", "unlink", "rmtree",
    "os.system", "os.popen", "os.exec", "os.remove", "os.unlink",
    "os.path", "os.environ",
    # Dangerous builtins
    "__import__", "eval(", "exec(", "compile(",
    "__builtins__", "__class__", "__subclasses__",
    "globals(", "locals(",
    "getattr(", "setattr(", "delattr(",
    # File I/O
    "open(", "write(", ".read(",
    "read_csv", "read_excel", "to_csv", "to_excel",
    "read_json", "read_sql", "read_html",
    # Interactive / debug
    "breakpoint(", "input(",
    # Network
    "import requests", "import urllib", "import http",
    "requests.get", "requests.post",
]

# Restricted builtins whitelist for exec sandbox
SAFE_BUILTINS = {
    "abs": abs, "all": all, "any": any, "bool": bool,
    "dict": dict, "enumerate": enumerate, "filter": filter,
    "float": float, "format": format, "frozenset": frozenset,
    "int": int, "isinstance": isinstance, "issubclass": issubclass,
    "len": len, "list": list, "map": map, "max": max, "min": min,
    "range": range, "reversed": reversed, "round": round,
    "set": set, "slice": slice, "sorted": sorted,
    "str": str, "sum": sum, "tuple": tuple, "type": type,
    "zip": zip,
    "True": True, "False": False, "None": None,
    # Note: print is injected separately as safe_print
}


# ══════════════════════════════════════════════════════════════════════════════
# Execution Timeout
# ══════════════════════════════════════════════════════════════════════════════

class ExecutionTimeout(Exception):
    """Raised when code execution exceeds the timeout."""
    pass


def _timeout_handler(signum, frame):
    """Signal handler for execution timeout."""
    raise ExecutionTimeout(
        f"Code execution timed out ({EXEC_TIMEOUT_SECONDS}s)"
    )


# ══════════════════════════════════════════════════════════════════════════════
# Safe Code Execution
# ══════════════════════════════════════════════════════════════════════════════

def _check_code_safety(code: str) -> Tuple[bool, str]:
    """
    Check if generated code contains blocked keywords.

    Args:
        code: Python code string.

    Returns:
        (is_safe, reason) — True if safe, False with reason if blocked.
    """
    code_lower = code.lower()
    for kw in BLOCKED_KEYWORDS:
        if kw.lower() in code_lower:
            return False, f"Blocked keyword: {kw}"
    return True, ""


def _clean_code(code: str) -> str:
    """
    Remove import statements that the LLM might sneak in.
    All libraries are pre-loaded in the execution namespace.

    Args:
        code: Raw Python code.

    Returns:
        Cleaned code with imports removed.
    """
    lines = code.split("\n")
    clean_lines = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("import ") or stripped.startswith("from "):
            logger.debug("Removed import line: %s", stripped[:60])
            continue
        clean_lines.append(line)
    return "\n".join(clean_lines)


def execute_code_safe(
    code: str,
    exec_globals: Dict,
    timeout_seconds: int = EXEC_TIMEOUT_SECONDS,
) -> Dict:
    """
    Execute Python code in a sandboxed environment.

    Security measures:
        - Blocked keyword check
        - Restricted __builtins__ (no open, eval, exec, etc.)
        - Custom safe_print replaces print (thread-safe, no sys.stdout swap)
        - Execution timeout via SIGALRM (Unix) or no timeout (Windows)
        - DataFrame copies prevent mutation of source data

    Args:
        code: Python code to execute.
        exec_globals: Execution namespace (contains df, pd, np, px, go, etc.).
        timeout_seconds: Maximum execution time in seconds.

    Returns:
        Dict with keys:
            - output (str): Captured print output
            - chart_path (str|None): Path to generated chart, if any
            - error (str|None): Error message, if any
    """
    result = {"output": "", "chart_path": None, "error": None}

    # ── Security check ──
    is_safe, reason = _check_code_safety(code)
    if not is_safe:
        result["error"] = f"Security: {reason}"
        logger.warning("Code blocked: %s", reason)
        return result

    # ── Thread-safe print capture ──
    # Instead of swapping sys.stdout (which is NOT thread-safe),
    # we inject a safe_print function into the exec namespace.
    output_lines = []

    def safe_print(*args, **kwargs):
        """Thread-safe print replacement for sandboxed execution."""
        sep = kwargs.get("sep", " ")
        end = kwargs.get("end", "\n")
        text = sep.join(str(a) for a in args) + end
        output_lines.append(text)

    # ── Build restricted namespace ──
    exec_globals["print"] = safe_print
    exec_globals["__builtins__"] = SAFE_BUILTINS.copy()

    # ── Set timeout (Unix only) ──
    has_alarm = hasattr(signal, "SIGALRM")
    old_handler = None

    if has_alarm:
        old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
        signal.alarm(timeout_seconds)

    # ── Execute ──
    try:
        exec(code, exec_globals, {})
        result["output"] = "".join(output_lines)

    except ExecutionTimeout:
        result["error"] = f"Execution timed out ({timeout_seconds}s limit)"
        logger.warning("Code execution timed out")

    except SyntaxError as e:
        result["error"] = f"SyntaxError: {e}"
        logger.warning("Code syntax error: %s", e)

    except KeyError as e:
        result["error"] = f"KeyError: {e} — check column names"
        logger.warning("Code key error (likely wrong column): %s", e)

    except Exception as e:
        result["error"] = f"{type(e).__name__}: {str(e)}"
        logger.warning("Code execution error: %s: %s", type(e).__name__, e)

    finally:
        if has_alarm:
            signal.alarm(0)  # Cancel the alarm
            if old_handler is not None:
                signal.signal(signal.SIGALRM, old_handler)

    return result


# ══════════════════════════════════════════════════════════════════════════════
# Data Analytics Agent
# ══════════════════════════════════════════════════════════════════════════════

class DataAnalyticsAgent(BaseAgent):
    """
    Data analytics agent for STATOUR.

    Features:
        - Auto-loads all Excel/CSV files from DATA_DIR
        - Auto-detects schema and enriches date columns
        - Generates Python code via LLM for data analysis
        - Executes code in secure sandbox with timeout
        - Creates interactive Plotly charts
        - Auto-retries with error context when code fails
        - Web search for external context when needed
        - Multi-dataset support with switching

    Inherits from BaseAgent:
        - Shared AzureOpenAI client
        - History trimming
        - Thread-safe LLM calls
        - Reset/length methods
    """

    def __init__(self):
        # ── Pre-init: Load datasets (needed for system prompt) ──
        self.datasets: Dict[str, Dict] = {}
        self.active_dataset_name: Optional[str] = None
        self.chart_count = 0

        logger.info("Scanning data folder: %s", DATA_DIR)
        self._auto_load_all_data()

        # ── Initialize web search ──
        self._init_web_search()

        # ── Build system prompt with schema info ──
        system_prompt = self._build_system_prompt()

        # ── Initialize BaseAgent ──
        super().__init__(
            system_prompt=system_prompt,
            agent_name="Analyste de Données STATOUR",
            temperature=ANALYTICS_TEMPERATURE,              # 0.1, not 1.0!
            max_tokens=ANALYTICS_MAX_COMPLETION_TOKENS,     # 4096, not 1024!
            max_history_messages=ANALYTICS_MAX_HISTORY,
        )

        logger.info(
            "%s ready — %d dataset(s), active: %s",
            self.agent_name,
            len(self.datasets),
            self.active_dataset_name or "None",
        )

    # ──────────────────────────────────────────────────────────────────────
    # Web Search Initialization
    # ──────────────────────────────────────────────────────────────────────

    def _init_web_search(self) -> None:
        """Initialize web search tool (optional — doesn't block agent startup)."""
        try:
            from tools.search_tools import TourismSearchTool
            self.searcher = TourismSearchTool()
            self.searcher_available = True
            logger.info("Web search: available")
        except Exception as e:
            self.searcher = None
            self.searcher_available = False
            logger.warning("Web search unavailable: %s", e)

    # ──────────────────────────────────────────────────────────────────────
    # Data Loading
    # ──────────────────────────────────────────────────────────────────────

    def _auto_load_all_data(self) -> None:
        """Scan DATA_DIR and load all Excel/CSV files."""
        if not os.path.exists(DATA_DIR):
            logger.warning("Data directory not found: %s", DATA_DIR)
            return

        all_files = (
            sorted(glob.glob(os.path.join(DATA_DIR, "*.xlsx")))
            + sorted(glob.glob(os.path.join(DATA_DIR, "*.csv")))
        )

        if not all_files:
            logger.warning("No data files found in %s", DATA_DIR)
            return

        for filepath in all_files:
            filename = os.path.basename(filepath)
            dataset_name = os.path.splitext(filename)[0]

            try:
                df = self._load_single_file(filepath)
                self.datasets[dataset_name] = {
                    "df": df,
                    "path": filepath,
                    "filename": filename,
                    "schema": self._auto_detect_schema(df, dataset_name),
                }
                logger.info(
                    "  ✅ %s: %s rows × %d cols",
                    filename, f"{len(df):,}", len(df.columns),
                )
            except Exception as e:
                logger.error("  ❌ %s: %s", filename, str(e)[:100])

        if self.datasets:
            self.active_dataset_name = list(self.datasets.keys())[0]

    def _load_single_file(self, filepath: str) -> pd.DataFrame:
        """Load a single Excel or CSV file into a DataFrame."""
        ext = os.path.splitext(filepath)[1].lower()

        if ext == ".xlsx":
            df = pd.read_excel(filepath)
        elif ext == ".csv":
            try:
                df = pd.read_csv(filepath, encoding="utf-8")
            except UnicodeDecodeError:
                df = pd.read_csv(filepath, encoding="latin-1")
        else:
            raise ValueError(f"Unsupported file format: {ext}")

        return self._auto_enrich(df)

    def _auto_enrich(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Auto-enrich DataFrame:
        - Parse date columns and create year/month/quarter columns
        - Fill numeric NaN with 0
        - Create total column if mre + tes exist
        """
        for col in df.columns:
            col_lower = col.lower()
            if any(kw in col_lower for kw in ["date", "dat", "periode", "period"]):
                try:
                    df[col] = pd.to_datetime(df[col])
                    c = col.replace(" ", "_").lower()
                    df[f"{c}_year"] = df[col].dt.year
                    df[f"{c}_month"] = df[col].dt.month
                    df[f"{c}_month_name"] = df[col].dt.month.map(MONTH_NAMES_FR)
                    df[f"{c}_quarter"] = df[col].dt.quarter
                    df[f"{c}_year_month"] = df[col].dt.strftime("%Y-%m")
                    logger.debug("Enriched date column: %s", col)
                except Exception:
                    pass

        # Fill numeric NaN
        for col in df.select_dtypes(include=[np.number]).columns:
            df[col] = df[col].fillna(0)

        # Auto-compute total if MRE and TES columns exist
        col_lower_map = {c.lower(): c for c in df.columns}
        if "mre" in col_lower_map and "tes" in col_lower_map:
            mre_col = col_lower_map["mre"]
            tes_col = col_lower_map["tes"]
            df["total"] = df[mre_col] + df[tes_col]
            logger.debug("Created 'total' = %s + %s", mre_col, tes_col)

        return df

    # ──────────────────────────────────────────────────────────────────────
    # Schema Detection
    # ──────────────────────────────────────────────────────────────────────

    def _auto_detect_schema(self, df: pd.DataFrame, name: str) -> str:
        """Generate a detailed schema description for the LLM."""
        lines = [
            f"DATASET: {name}",
            f"ROWS: {len(df):,}",
            f"COLUMNS: {len(df.columns)}",
            "",
        ]

        for col in df.columns:
            dtype = str(df[col].dtype)
            nunique = df[col].nunique()

            if pd.api.types.is_numeric_dtype(df[col]):
                lines.append(
                    f"  {col:30s} : {dtype:10s} | "
                    f"unique={nunique:,} | "
                    f"min={df[col].min():,} | "
                    f"max={df[col].max():,} | "
                    f"sum={df[col].sum():,}"
                )
            elif pd.api.types.is_datetime64_any_dtype(df[col]):
                lines.append(
                    f"  {col:30s} : {dtype:10s} | "
                    f"{df[col].min()} to {df[col].max()}"
                )
            else:
                samples = df[col].dropna().unique()[:8]
                s = ", ".join([str(v) for v in samples])
                if len(s) > 80:
                    s = s[:80] + "..."
                lines.append(
                    f"  {col:30s} : {dtype:10s} | "
                    f"unique={nunique:,} | ex: {s}"
                )

        return "\n".join(lines)

    def _get_value_samples(self, df: pd.DataFrame) -> str:
        """Generate sample unique values for text columns."""
        lines = ["\nSAMPLE VALUES (use these EXACT values for filtering):"]

        for col in df.select_dtypes(include=["object"]).columns:
            uniques = sorted(df[col].dropna().unique().tolist())
            if len(uniques) <= 30:
                vals = ", ".join([f'"{v}"' for v in uniques])
            else:
                sample = uniques[:15] + ["..."] + uniques[-5:]
                vals = ", ".join([f'"{v}"' for v in sample])
            lines.append(f"  {col}: [{vals}]")

        return "\n".join(lines)

    # ──────────────────────────────────────────────────────────────────────
    # System Prompt Builder
    # ──────────────────────────────────────────────────────────────────────

    def _build_system_prompt(self) -> str:
        """Build the system prompt with schema and value samples."""
        base = SYSTEM_PROMPTS.get(
            "analytics",
            "You are a data analytics agent."
        )

        schemas = []
        value_samples = []
        for name, info in self.datasets.items():
            schemas.append(info["schema"])
            value_samples.append(self._get_value_samples(info["df"]))

        schemas_text = "\n\n".join(schemas) if schemas else "No datasets loaded."
        values_text = "\n\n".join(value_samples) if value_samples else ""
        ds_list = ", ".join(self.datasets.keys()) if self.datasets else "None"
        active = self.active_dataset_name or "None"

        libraries = "pd, np"
        if PLOTLY_AVAILABLE:
            libraries += ", px (plotly.express), go (plotly.graph_objects)"

        return (
            f"{base}\n\n"
            f"DATASETS AVAILABLE: {ds_list}\n"
            f"ACTIVE DATASET: '{active}' (use as 'df'). "
            f"Others: datasets['name']\n\n"
            f"SCHEMAS:\n{schemas_text}\n\n"
            f"{values_text}\n\n"
            f"PRE-LOADED LIBRARIES: {libraries}, MONTH_NAMES_FR\n"
            f"SAVE CHARTS TO: fig.write_html('CHART_PATH')\n\n"
            f"CRITICAL REMINDERS:\n"
            f"- 'df' is already loaded. Do NOT read files. Do NOT import.\n"
            f"- Use EXACT column names from schema.\n"
            f"- Use EXACT values from SAMPLE VALUES for filtering.\n"
            f"- Always print() results. Always create a Plotly chart.\n"
            f"- Save chart with: fig.write_html('CHART_PATH')"
        )

    def _refresh_system_prompt(self) -> None:
        """Rebuild and update system prompt (e.g., after dataset switch)."""
        new_prompt = self._build_system_prompt()
        self.update_system_prompt(new_prompt)

    # ──────────────────────────────────────────────────────────────────────
    # Dataset Management
    # ──────────────────────────────────────────────────────────────────────

    def load_dataset(self, filepath: str) -> str:
        """Load a new dataset from file."""
        if not os.path.exists(filepath):
            full_path = os.path.join(DATA_DIR, filepath)
            if not os.path.exists(full_path):
                return f"❌ File not found: {filepath}"
            filepath = full_path

        filename = os.path.basename(filepath)
        dataset_name = os.path.splitext(filename)[0]

        try:
            df = self._load_single_file(filepath)
            self.datasets[dataset_name] = {
                "df": df,
                "path": filepath,
                "filename": filename,
                "schema": self._auto_detect_schema(df, dataset_name),
            }
            self.active_dataset_name = dataset_name
            self._refresh_system_prompt()

            logger.info(
                "Loaded dataset: %s (%s rows × %d cols)",
                dataset_name, f"{len(df):,}", len(df.columns),
            )
            return (
                f"✅ {filename}: {len(df):,} rows × {len(df.columns)} cols\n"
                f"   📌 Active: {dataset_name}"
            )
        except Exception as e:
            logger.error("Failed to load %s: %s", filepath, e)
            return f"❌ Error loading {filepath}: {e}"

    def switch_dataset(self, name: str) -> str:
        """Switch the active dataset."""
        if name in self.datasets:
            self.active_dataset_name = name
            self._refresh_system_prompt()
            df = self.datasets[name]["df"]
            logger.info("Switched to dataset: %s", name)
            return f"📌 Active: {name} ({len(df):,} rows)"

        available = ", ".join(self.datasets.keys())
        return f"❌ Not found: '{name}'. Available: {available}"

    # ──────────────────────────────────────────────────────────────────────
    # Code Extraction
    # ──────────────────────────────────────────────────────────────────────

    def _extract_code(self, response: str) -> Optional[str]:
        """Extract Python code from LLM response."""
        pattern = r"```python\s*\n(.*?)```"
        matches = re.findall(pattern, response, re.DOTALL)

        if not matches:
            return None

        code = matches[0].strip()
        code = _clean_code(code)

        if not code.strip():
            return None

        return code

    def _extract_text(self, response: str) -> str:
        """Extract text part only (remove code blocks)."""
        text = re.sub(
            r"```python\s*\n.*?```", "", response, flags=re.DOTALL
        ).strip()
        return text

    # ──────────────────────────────────────────────────────────────────────
    # Code Execution
    # ──────────────────────────────────────────────────────────────────────

    def _execute_analysis(self, code: str) -> Dict:
        """
        Execute analysis code in secure sandbox.

        Creates a unique chart path, builds execution namespace
        with DataFrame copies, and runs via execute_code_safe().

        Args:
            code: Python code to execute.

        Returns:
            Dict with output, chart_path, error.
        """
        if not self.active_dataset_name or self.active_dataset_name not in self.datasets:
            return {
                "output": "",
                "chart_path": None,
                "error": "No active dataset",
            }

        # ── Generate unique chart path ──
        self.chart_count += 1
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        chart_filename = f"chart_{timestamp}_{self.chart_count}.html"
        chart_path = os.path.join(CHARTS_DIR, chart_filename).replace("\\", "/")

        # Replace placeholder in code
        code = code.replace("CHART_PATH", chart_path)

        # ── Build execution namespace ──
        # IMPORTANT: Use .copy() to prevent code from mutating source DataFrames
        exec_globals = {
            "df": self.datasets[self.active_dataset_name]["df"].copy(),
            "datasets": {
                name: info["df"].copy()
                for name, info in self.datasets.items()
            },
            "pd": pd,
            "np": np,
            "MONTH_NAMES_FR": MONTH_NAMES_FR,
        }

        if PLOTLY_AVAILABLE:
            exec_globals["px"] = px
            exec_globals["go"] = go

        # ── Execute ──
        result = execute_code_safe(code, exec_globals, EXEC_TIMEOUT_SECONDS)

        # ── Check for chart file ──
        if os.path.exists(chart_path):
            result["chart_path"] = chart_path
            logger.debug("Chart generated: %s", chart_filename)

        return result

    # ──────────────────────────────────────────────────────────────────────
    # Web Context (optional enrichment)
    # ──────────────────────────────────────────────────────────────────────

    def _needs_web_search(self, message: str) -> bool:
        """Determine if a message needs web search context."""
        msg = message.lower()
        web_kw = [
            "actualite", "actualité", "news", "dernier communique",
            "aujourd'hui", "today", "mondial", "international",
            "mise a jour", "mise à jour", "update", "dernières",
        ]
        data_kw = [
            "graphique", "chart", "graph", "top", "nombre", "number",
            "combien", "how many", "total", "evolution", "trend",
            "poste", "nationalite", "nationalité", "region", "région",
            "mre", "tes", "donne", "give", "montre", "show",
            "liste", "list", "analyse", "analyze", "calcul",
        ]
        is_web = any(kw in msg for kw in web_kw)
        is_data = any(kw in msg for kw in data_kw)
        return is_web and not is_data

    def _get_web_context(self, query: str) -> str:
        """Get web context if searcher is available."""
        if not self.searcher_available or not self.searcher:
            return ""
        try:
            logger.debug("Fetching web context for: %s", query[:50])
            results = self.searcher.search(query, max_results=3)
            if results:
                parts = [
                    f"[{r['title']}] {r['content'][:150]}"
                    for r in results
                ]
                return "WEB CONTEXT:\n" + "\n".join(parts)
        except Exception as e:
            logger.warning("Web context fetch failed: %s", e)
        return ""

    # ──────────────────────────────────────────────────────────────────────
    # Error Fix Message Builder
    # ──────────────────────────────────────────────────────────────────────

    def _build_fix_message(self, error: str) -> str:
        """Build a detailed error fix message with schema context."""
        if not self.active_dataset_name or self.active_dataset_name not in self.datasets:
            return f"Error: {error}\nFix the code."

        active_df = self.datasets[self.active_dataset_name]["df"]

        fix_msg = (
            f"The code produced this error:\n{error}\n\n"
            f"Available columns: {list(active_df.columns)}\n"
            f"Column dtypes: {dict(active_df.dtypes.astype(str))}\n\n"
            f"Sample values for text columns:\n"
        )

        for col in active_df.select_dtypes(include=["object"]).columns:
            uniques = active_df[col].dropna().unique()[:10].tolist()
            fix_msg += f"  {col}: {uniques}\n"

        fix_msg += (
            "\nFix the code. Return ONLY a corrected ```python block. "
            "Use EXACT column names and EXACT values from above."
        )

        return fix_msg

    # ──────────────────────────────────────────────────────────────────────
    # Format Success Response
    # ──────────────────────────────────────────────────────────────────────

    def _format_success(self, assistant_message: str, exec_result: Dict) -> str:
        """Format a successful execution response."""
        parts = []

        text_part = self._extract_text(assistant_message)
        if text_part:
            parts.append(text_part)

        if exec_result.get("output"):
            output = exec_result["output"].strip()
            if output:
                parts.append(f"\n📋 Results:\n{output}")

        if exec_result.get("chart_path"):
            parts.append(f"\n📊 Chart: {exec_result['chart_path']}")

        return "\n".join(parts) if parts else "✅ Analysis complete."

    # ──────────────────────────────────────────────────────────────────────
    # Main Chat — Thread-safe
    # ──────────────────────────────────────────────────────────────────────

    def chat(self, user_message: str) -> str:
        """
        Process a data analytics request.

        Workflow:
            1. Check if datasets are available
            2. Optionally gather web context
            3. Call LLM to generate code
            4. Execute code in sandbox
            5. If execution fails, retry with error context
            6. Format and return results

        Args:
            user_message: The user's analytics question.

        Returns:
            Analysis results with optional chart path.
        """
        with self._lock:
            return self._chat_internal(user_message)

    def _chat_internal(self, user_message: str) -> str:
        """Internal chat logic (called with self._lock held)."""

        if not self.datasets:
            return (
                f"❌ No dataset loaded. Add Excel/CSV files to {DATA_DIR} "
                f"or use /load <filename>"
            )

        self._trim_history()

        # ── Gather optional web context ──
        web_context = ""
        if self._needs_web_search(user_message):
            web_context = self._get_web_context(user_message)

        # ── Build augmented message ──
        augmented = user_message
        if web_context:
            augmented = f"{user_message}\n\n---\n{web_context}"

        # ── Add to history and call LLM ──
        self.conversation_history.append({
            "role": "user", "content": augmented
        })

        assistant_message = self._call_llm()

        if assistant_message is None:
            self._pop_last_user_message()
            return "⚠️ No response. Please rephrase your question."

        # ── Store clean user message in history (not augmented) ──
        self.conversation_history[-1] = {
            "role": "user", "content": user_message
        }
        self.conversation_history.append({
            "role": "assistant", "content": assistant_message
        })

        # ── Extract code ──
        code = self._extract_code(assistant_message)
        if not code:
            # No code block — return text response as-is
            return assistant_message

        # ── Execute code ──
        logger.info("Executing analysis code...")
        exec_result = self._execute_analysis(code)

        # ── Success ──
        if not exec_result.get("error"):
            return self._format_success(assistant_message, exec_result)

        # ── Failure → Retry loop ──
        # FIX: Was range(1, MAX_RETRIES) which gave only MAX_RETRIES-1 attempts
        for attempt in range(1, MAX_CODE_RETRIES + 1):
            logger.warning(
                "Code error (attempt %d/%d): %s",
                attempt, MAX_CODE_RETRIES,
                exec_result["error"][:100],
            )

            fix_msg = self._build_fix_message(exec_result["error"])

            self.conversation_history.append({
                "role": "user", "content": fix_msg
            })

            fixed_response = self._call_llm()

            if fixed_response is None:
                logger.warning("Fix attempt %d: no LLM response", attempt)
                continue

            self.conversation_history.append({
                "role": "assistant", "content": fixed_response
            })

            fixed_code = self._extract_code(fixed_response)
            if not fixed_code:
                logger.warning("Fix attempt %d: no code block in response", attempt)
                continue

            logger.info("Re-executing (attempt %d/%d)...", attempt + 1, MAX_CODE_RETRIES + 1)
            exec_result = self._execute_analysis(fixed_code)

            if not exec_result.get("error"):
                logger.info("Fix attempt %d succeeded", attempt)
                return self._format_success(assistant_message, exec_result)

        # ── All retries failed ──
        text_part = self._extract_text(assistant_message)
        logger.error(
            "Code execution failed after %d attempts: %s",
            MAX_CODE_RETRIES, exec_result.get("error", "unknown"),
        )
        return (
            f"{text_part}\n\n"
            f"⚠️ Code execution failed after {MAX_CODE_RETRIES + 1} attempts: "
            f"{exec_result.get('error', 'Unknown error')}"
        )

    # ──────────────────────────────────────────────────────────────────────
    # Quick Commands
    # ──────────────────────────────────────────────────────────────────────

    def quick_stats(self, dataset_name: Optional[str] = None) -> str:
        """Get quick statistics for a dataset."""
        name = dataset_name or self.active_dataset_name
        if not name or name not in self.datasets:
            available = ", ".join(self.datasets.keys())
            return f"❌ Not found. Available: {available}"

        df = self.datasets[name]["df"]
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        txt_cols = df.select_dtypes(include=["object"]).columns.tolist()
        date_cols = df.select_dtypes(include=["datetime64"]).columns.tolist()

        lines = [
            f"📊 {name}",
            "=" * 50,
            f"Rows: {len(df):,} | Cols: {len(df.columns)}",
        ]

        if date_cols:
            for col in date_cols:
                lines.append(
                    f"Period: {df[col].min().strftime('%Y-%m')} → "
                    f"{df[col].max().strftime('%Y-%m')}"
                )

        if num_cols:
            lines.append("\nNumeric:")
            for col in num_cols[:8]:
                lines.append(f"  {col:25s}: {df[col].sum():>15,.0f}")

        if txt_cols:
            lines.append("\nCategories:")
            for col in txt_cols[:8]:
                lines.append(f"  {col:25s}: {df[col].nunique():,} unique")

        lines.append("=" * 50)
        return "\n".join(lines)

    def list_datasets(self) -> str:
        """List all loaded datasets."""
        if not self.datasets:
            return f"❌ No datasets. Add files to {DATA_DIR}"

        lines = ["📁 DATASETS", "=" * 50]
        for name, info in self.datasets.items():
            df = info["df"]
            mark = " ◀ ACTIVE" if name == self.active_dataset_name else ""
            lines.append(
                f"  {name:25s} | {len(df):>8,} rows | "
                f"{len(df.columns):>3} cols{mark}"
            )
        lines.append("=" * 50)
        return "\n".join(lines)

    def get_schema(self, dataset_name: Optional[str] = None) -> str:
        """Get schema for a dataset."""
        name = dataset_name or self.active_dataset_name
        if not name or name not in self.datasets:
            available = ", ".join(self.datasets.keys())
            return f"❌ Not found. Available: {available}"
        return self.datasets[name]["schema"]

    def get_sample(self, n: int = 5, dataset_name: Optional[str] = None) -> str:
        """Get sample rows from a dataset."""
        name = dataset_name or self.active_dataset_name
        if not name or name not in self.datasets:
            available = ", ".join(self.datasets.keys())
            return f"❌ Not found. Available: {available}"
        df = self.datasets[name]["df"]
        return f"📄 {name} (first {n} rows)\n{df.head(n).to_string()}"

    def get_columns(self, dataset_name: Optional[str] = None) -> str:
        """List columns for a dataset."""
        name = dataset_name or self.active_dataset_name
        if not name or name not in self.datasets:
            available = ", ".join(self.datasets.keys())
            return f"❌ Not found. Available: {available}"

        df = self.datasets[name]["df"]
        lines = [f"📋 {name} — Columns", "=" * 50]
        for i, col in enumerate(df.columns, 1):
            lines.append(
                f"  {i:3d}. {col:30s} "
                f"{str(df[col].dtype):15s} "
                f"{df[col].nunique():,} unique"
            )
        return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════════════════
# CLI Entry Point
# ══════════════════════════════════════════════════════════════════════════════

def main():
    """Interactive CLI for testing the Data Analytics Agent."""
    try:
        from config.settings import validate_config
        validate_config(require_tavily=False)
    except Exception as e:
        print(f"❌ Configuration error: {e}")
        return

    print()
    print("=" * 60)
    print("📊  STATOUR — Data Analytics Agent")
    print("    Ministère du Tourisme du Maroc")
    print("=" * 60)
    print()
    print("Commands:")
    print("  /datasets        — List loaded datasets")
    print("  /switch <name>   — Switch active dataset")
    print("  /load <file>     — Load new file")
    print("  /stats [name]    — Quick stats")
    print("  /schema [name]   — Dataset schema")
    print("  /columns [name]  — List columns")
    print("  /sample [name]   — Sample rows")
    print("  /reset           — Reset conversation")
    print("  /quit            — Exit")
    print()
    print("=" * 60)
    print()

    agent = DataAnalyticsAgent()

    while True:
        try:
            user_input = input("👤 You: ").strip()
            if not user_input:
                continue

            cmd = user_input.lower()

            if cmd == "/quit":
                print("\n👋 Goodbye!")
                break

            if cmd == "/reset":
                print(f"\n{agent.reset_conversation()}\n")
                continue

            if cmd == "/datasets":
                print(f"\n{agent.list_datasets()}\n")
                continue

            if cmd.startswith("/switch"):
                parts = user_input.split(maxsplit=1)
                if len(parts) > 1:
                    print(f"\n{agent.switch_dataset(parts[1].strip())}\n")
                else:
                    print("\n❌ Usage: /switch <name>\n")
                continue

            if cmd.startswith("/load"):
                parts = user_input.split(maxsplit=1)
                if len(parts) > 1:
                    print(f"\n{agent.load_dataset(parts[1].strip())}\n")
                else:
                    print("\n❌ Usage: /load <filename>\n")
                continue

            if cmd.startswith("/stats"):
                parts = user_input.split(maxsplit=1)
                name = parts[1].strip() if len(parts) > 1 else None
                print(f"\n{agent.quick_stats(name)}\n")
                continue

            if cmd.startswith("/schema"):
                parts = user_input.split(maxsplit=1)
                name = parts[1].strip() if len(parts) > 1 else None
                print(f"\n{agent.get_schema(name)}\n")
                continue

            if cmd.startswith("/columns"):
                parts = user_input.split(maxsplit=1)
                name = parts[1].strip() if len(parts) > 1 else None
                print(f"\n{agent.get_columns(name)}\n")
                continue

            if cmd.startswith("/sample"):
                parts = user_input.split(maxsplit=1)
                name = parts[1].strip() if len(parts) > 1 else None
                print(f"\n{agent.get_sample(5, name)}\n")
                continue

            print("\n⏳ Analyzing...")
            response = agent.chat(user_input)
            print(f"\n🤖 {agent.agent_name}:\n{response}\n")

        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ Unexpected error: {e}\n")
            logger.error("CLI error: %s", e, exc_info=True)


if __name__ == "__main__":
    main()