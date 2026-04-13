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
    response = agent.chat("Top 5 pays de résidence en 2024")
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
# Markdown Table Helper (injected into sandbox as `to_md`)
# ══════════════════════════════════════════════════════════════════════════════

def _df_to_markdown(df) -> str:
    """
    Convert a DataFrame to a clean markdown table string.
    Automatically formats numeric columns with thousands separators.
    Trailing newline ensures consecutive tables are visually separated.
    Called inside sandboxed code via: print(to_md(result))
    """
    import pandas as _pd
    df = df.copy()

    # Format numeric columns with commas
    for col in df.select_dtypes(include="number").columns:
        df[col] = df[col].apply(lambda x: f"{int(x):,}" if _pd.notna(x) else "")

    # Build markdown table
    headers = "| " + " | ".join(str(c) for c in df.columns) + " |"
    separator = "| " + " | ".join(":---" for _ in df.columns) + " |"
    rows = "\n".join(
        "| " + " | ".join(str(v) for v in row) + " |"
        for _, row in df.iterrows()
    )
    # Trailing \n so that consecutive print(to_md(...)) calls have a blank line between them
    return f"{headers}\n{separator}\n{rows}\n"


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

# Safe import whitelist — only data-science modules allowed in sandbox
_ALLOWED_IMPORTS = {
    "pandas", "numpy", "plotly", "plotly.express", "plotly.graph_objects",
    "plotly.graph_objs", "math", "statistics", "datetime", "collections",
    "itertools", "functools", "re", "json", "csv", "io", "copy",
}

def _safe_import(name, *args, **kwargs):
    """Restricted __import__ that only allows safe data-science modules."""
    top = name.split(".")[0]
    if top in _ALLOWED_IMPORTS or name in _ALLOWED_IMPORTS:
        return __import__(name, *args, **kwargs)
    raise ImportError(f"Module '{name}' is not allowed in the analytics sandbox.")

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
    "__import__": _safe_import,  # allow safe imports (pandas, numpy, plotly...)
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
            f"CHART PATH PLACEHOLDER: use fig.write_html('CHART_PATH') — only when chart is requested.\n\n"
            f"CRITICAL REMINDERS:\n"
            f"- 'df' is already loaded. Do NOT read files. Do NOT import.\n"
            f"- Use EXACT column names from schema.\n"
            f"- Use EXACT values from SAMPLE VALUES for filtering.\n"
            f"- Always print() results.\n"
            f"- Only call fig.write_html('CHART_PATH') when a chart is explicitly requested."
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
            "months_fr": MONTH_NAMES_FR,   # alias — model sometimes uses this name
            # Helper: renders a DataFrame as a markdown table string
            "to_md": _df_to_markdown,
        }

        # Always inject plotly directly — don't rely on module-level PLOTLY_AVAILABLE flag
        # which can be False due to import timing issues or environment quirks.
        try:
            import plotly.express as _px
            import plotly.graph_objects as _go
            exec_globals["px"] = _px
            exec_globals["go"] = _go
        except ImportError:
            logger.warning("Plotly not available; chart generation will fail")

        # ── Prepend critical helpers to the code so they're always defined ──
        # Prevents NameError on months_fr even if the model forgets to define it
        code_preamble = (
            "months_fr = MONTH_NAMES_FR\n"
            "MONTHS = MONTH_NAMES_FR\n"
        )
        code = code_preamble + code

        # ── Execute ──
        result = execute_code_safe(code, exec_globals, EXEC_TIMEOUT_SECONDS)

        # ── Check for chart file ──
        if os.path.exists(chart_path):
            result["chart_path"] = chart_path
            logger.debug("Chart generated: %s", chart_filename)
            # Chart was generated successfully — clear the error (it may be from
            # post-chart code like a summary print that doesn't affect the output)
            if result.get("error"):
                logger.info(
                    "Chart generated despite error '%s' — treating as success",
                    result["error"][:80],
                )
                result["error"] = None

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
            "poste", "nationalite", "pays de résidence", "region", "région",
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
        )

        # ── NameError: spell out the undefined variable explicitly ──
        import re as _re
        name_match = _re.search(r"NameError: name '(\w+)' is not defined", error)
        if name_match:
            undef_var = name_match.group(1)
            fix_msg += (
                f"⚠️  '{undef_var}' does not exist in the execution environment.\n"
                f"    Each run starts FRESH — you must define '{undef_var}' inside your code.\n\n"
            )

        fix_msg += (
            f"Available columns: {list(active_df.columns)}\n"
            f"Column dtypes: {dict(active_df.dtypes.astype(str))}\n\n"
            f"Sample values for text columns:\n"
        )

        for col in active_df.select_dtypes(include=["object"]).columns:
            uniques = active_df[col].dropna().unique()[:10].tolist()
            fix_msg += f"  {col}: {uniques}\n"

        fix_msg += (
            "\nReturn the COMPLETE corrected code as a single ```python block.\n"
            "CRITICAL: Each execution starts FRESH — no intermediate variables survive between attempts.\n"
            "You MUST redefine ALL variables (df_monthly, df_mre, grouped, etc.) from scratch in the new block.\n"
            "Do NOT write partial fixes — write the full code from start to finish.\n"
            "\nRules:\n"
            "- Use EXACT column names and EXACT values from above.\n"
            "- Pre-loaded variables: df, pd, np, px (plotly.express), go (plotly.graph_objects), to_md, months_fr (=MONTH_NAMES_FR).\n"
            "- Do NOT use import statements — all libraries are already available.\n"
            "- Do NOT use globals(), locals(), getattr(), setattr(), eval(), exec(), open().\n"
            "- NEVER index with integers like df[0] or series[0] — use df.iloc[0] or df['column_name'].\n"
            "- When grouping/pivoting: access columns by name, not by position.\n"
            "- Print DataFrames with: print(to_md(result)) — never use to_string().\n"
            "- Save chart with: fig.write_html('CHART_PATH')\n"
            "- Always call print() on results.\n"
        )

        return fix_msg

    # ──────────────────────────────────────────────────────────────────────
    # Format Success Response
    # ──────────────────────────────────────────────────────────────────────

    @staticmethod
    def _clean_response_text(text: str, is_exec_output: bool = False) -> str:
        """
        Clean LLM text or exec output before showing to user.
        Removes script/code references and fixes display labels.
        Applied to BOTH text_part and exec_output.
        """
        import re

        if not text:
            return text

        # ── A. Fix column label: any variant of Nationalité → Pays de résidence ──
        # Applied to both text and exec output (tables have these headers)
        text = re.sub(r"Nationalit[eéè]s?", "Pays de résidence", text, flags=re.IGNORECASE)
        text = text.replace("nationalité", "pays de résidence")
        text = text.replace("nationalités", "pays de résidence")
        text = text.replace("Nationalité", "Pays de résidence")
        text = text.replace("Nationalités", "Pays de résidence")

        if is_exec_output:
            # exec output — fix column labels + replace NaN values
            text = re.sub(r'\+?nan%?', 'N/A', text, flags=re.IGNORECASE)
            text = re.sub(r'\bNaN\b', 'N/A', text)
            return text.strip()

        # ── B. Remove sentences/lines containing script/code references ──
        # Strategy: split into sentences, filter out any that mention the internal mechanism.
        # IMPORTANT: keep keywords specific — avoid broad words that cause false positives.
        # "ci-dessous" alone is NOT in the list (it appears in "(chiffres clés ci-dessous)" legitimately).
        SCRIPT_KEYWORDS = [
            "script",            # matches "le script", "un script", "ce script"
            "le code",           # matches "le code ci-dessous", "le code suivant"
            "ce code",           # "ce code calcule"
            "the code",          # English variant
            "exécutez",          # "exécutez-le", "exécutez ce code"
            "lancez",            # "lancez le script"
            "run this",          # English variant
            "calculé par le",    # "calculé par le code"
            "le programme",      # "le programme calcule"
            "ce programme",      # "ce programme affiche"
            "le calcul suivant", # formal precede-code phrase
            "voici le calcul",   # precedes code block
            "code ci-dessous",   # compound phrase — specific
            "script ci-dessous", # compound phrase — specific
            "code suivant",      # "le code suivant calcule"
            "script suivant",    # "le script suivant"
            "voici un code",     # "voici un code qui"
            "voici le code",     # "voici le code:"
            "le script ci",      # "le script ci-dessous"
            "effectue le calcul",# "effectue le calcul suivant"
        ]

        # Split by sentence-ending punctuation followed by space/newline
        sentences = re.split(r'(?<=[.!?])\s+', text)
        clean_sentences = []
        for sentence in sentences:
            lower = sentence.lower()
            if any(kw in lower for kw in SCRIPT_KEYWORDS):
                continue  # drop this sentence entirely
            clean_sentences.append(sentence)
        text = " ".join(clean_sentences)

        # ── C. Strip "Dans le dataset apf_data" / "Dans le dataset X" ──
        text = re.sub(r"(?i)dans le dataset\s+\S+[,.]?\s*", "", text)

        # ── D. Strip label lines (📋 Résultats:, etc.) ──
        text = re.sub(r"(?im)^[📋📊✅]\s*(résultats?|results?|analyse)\s*:?\s*$\n?", "", text)
        text = re.sub(r"(?im)^(résultats?\s*:)\s*$\n?", "", text)

        # ── E. Strip PART N — labels ──
        text = re.sub(r"(?m)^PART\s+\d+\s*[—–\-]+\s*[^\n]*\n?", "", text)

        # ── F. Collapse multiple blank lines ──
        text = re.sub(r"\n{3,}", "\n\n", text)

        # ── G. Discard text containing unresolved Python f-string placeholders ──
        # Pattern: {variable_name:format_spec} e.g. {total:,} {pct_change:+.1%} {fr:,}
        # These appear when the model writes its narrative with Python format strings
        # instead of actual computed values. The exec_output has the real values.
        if re.search(r'\{[a-z_][a-z_0-9]*:[^}]{1,20}\}', text):
            return ""  # suppress — exec_output will display the real numbers

        return text.strip()

    def _format_success(self, assistant_message: str, exec_result: Dict) -> str:
        """Format a successful execution response."""
        parts = []

        text_part = self._extract_text(assistant_message)
        if text_part:
            text_part = self._clean_response_text(text_part, is_exec_output=False)
            if text_part:
                parts.append(text_part)

        if exec_result.get("output"):
            output = exec_result["output"].strip()
            if output:
                # Strip file path lines
                clean_lines = [
                    line for line in output.split("\n")
                    if not ((".html" in line or os.sep in line)
                            and any(c in line for c in ["charts/", "charts\\", "chart_", ".html"]))
                ]
                output = "\n".join(clean_lines).strip()
                # Fix column labels in exec output
                output = self._clean_response_text(output, is_exec_output=True)
            if output:
                parts.append(f"\n{output}")

        if exec_result.get("chart_path"):
            parts.append(f"\n📊 Chart: {exec_result['chart_path']}")

        return "\n".join(parts) if parts else "✅ Analyse terminée."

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
            # Connection errors are transient — retry the full LLM call once
            logger.warning("Analytics LLM returned None — retrying full call...")
            assistant_message = self._call_llm()

        if assistant_message is None:
            self._pop_last_user_message()
            return "⚠️ Impossible de joindre le service d'analyse. Veuillez réessayer dans quelques instants."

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
                self.conversation_history.pop()  # rollback orphan user message
                continue

            self.conversation_history.append({
                "role": "assistant", "content": fixed_response
            })

            fixed_code = self._extract_code(fixed_response)
            if not fixed_code:
                logger.warning("Fix attempt %d: no code block in response", attempt)
                self.conversation_history.pop()  # rollback assistant (no code)
                self.conversation_history.pop()  # rollback user fix_msg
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
    # Streaming Chat (SSE)
    # ──────────────────────────────────────────────────────────────────────

    def stream_chat(self, user_message: str):
        """
        Stream the analytics response as Server-Sent Events.

        Yields dicts that the caller should JSON-encode and send as SSE:
            {'type': 'token',   'text': '...'}   – partial LLM text
            {'type': 'status',  'text': '...'}   – phase label
            {'type': 'output',  'text': '...'}   – code execution output
            {'type': 'chart',   'url':  '...'}   – chart URL
            {'type': 'done',    'meta': {...}}    – final metadata
            {'type': 'error',   'text': '...'}   – fatal error
        """
        import json as _json

        with self._lock:
            yield {"type": "status", "text": "Analyse en cours…"}

            # ── Web context (optional) ──
            web_context = None
            if self._needs_web_search(user_message):
                web_context = self._get_web_context(user_message)

            augmented = user_message
            if web_context:
                augmented = f"{user_message}\n\n---\n{web_context}"

            self.conversation_history.append({"role": "user", "content": augmented})

            # ── Stream LLM tokens ──
            full_response = ""
            code_started = False

            for token in self._stream_llm():
                full_response += token
                # Once we hit the code block, stop streaming visible tokens
                if "```python" in full_response and not code_started:
                    code_started = True
                    # Yield any remaining text before the code fence
                    text_before_code = full_response.split("```python")[0]
                    # Already streamed character by character — nothing extra needed
                if not code_started:
                    yield {"type": "token", "text": token}

            if not full_response:
                # Retry once on connection drop
                yield {"type": "status", "text": "Reconnexion…"}
                for token in self._stream_llm():
                    full_response += token
                    if "```python" in full_response and not code_started:
                        code_started = True
                    if not code_started:
                        yield {"type": "token", "text": token}

            if not full_response:
                self._pop_last_user_message()
                yield {"type": "error", "text": "Impossible de joindre le service d'analyse. Veuillez réessayer."}
                return

            # ── Store assistant message ──
            self.conversation_history[-1] = {"role": "user", "content": user_message}
            self.conversation_history.append({"role": "assistant", "content": full_response})

            # ── Apply text cleanup ──
            text_part = self._extract_text(full_response)
            if text_part:
                text_part = self._clean_response_text(text_part, is_exec_output=False)

            # ── Execute code if present ──
            code = self._extract_code(full_response)
            chart_url = None

            if code:
                yield {"type": "status", "text": "Exécution du code…"}
                exec_result = self._execute_analysis(code)

                # Retry loop on code failure
                for attempt in range(1, MAX_CODE_RETRIES + 1):
                    if not exec_result.get("error"):
                        break
                    yield {"type": "status", "text": f"Correction du code (tentative {attempt})…"}
                    fix_msg = self._build_fix_message(exec_result["error"])
                    self.conversation_history.append({"role": "user", "content": fix_msg})
                    fixed_response = self._call_llm()
                    if fixed_response is None:
                        self.conversation_history.pop()
                        continue
                    self.conversation_history.append({"role": "assistant", "content": fixed_response})
                    fixed_code = self._extract_code(fixed_response)
                    if not fixed_code:
                        self.conversation_history.pop()
                        self.conversation_history.pop()
                        continue
                    yield {"type": "status", "text": f"Ré-exécution du code…"}
                    exec_result = self._execute_analysis(fixed_code)

                # Output
                if exec_result.get("output"):
                    output = exec_result["output"].strip()
                    clean_lines = [
                        line for line in output.split("\n")
                        if not ((".html" in line or os.sep in line)
                                and any(c in line for c in ["charts/", "charts\\", "chart_", ".html"]))
                    ]
                    output = self._clean_response_text("\n".join(clean_lines).strip(), is_exec_output=True)
                    if output:
                        yield {"type": "output", "text": output}

                if exec_result.get("chart_path"):
                    chart_url = "/charts/" + os.path.basename(exec_result["chart_path"])
                    yield {"type": "chart", "url": chart_url}

                if exec_result.get("error"):
                    yield {"type": "output", "text": f"⚠️ {exec_result['error']}"}

            yield {"type": "done", "meta": {"chart_url": chart_url}}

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