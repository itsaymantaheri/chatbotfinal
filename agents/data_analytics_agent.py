"""
STATOUR Data Analytics Agent — Universal Edition
==================================================
Handles ANY dataset (Excel/CSV). Auto-detects schema.
Connected to Researcher Agent + Web Search.
Generates interactive Plotly charts.

Usage:
    python agents/data_analytics_agent.py
"""

import os
import sys
import re
import glob
from datetime import datetime
from io import StringIO

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from openai import AzureOpenAI
from config.settings import (
    AZURE_OPENAI_API_KEY,
    AZURE_OPENAI_ENDPOINT,
    AZURE_OPENAI_API_VERSION,
    AZURE_OPENAI_DEPLOYMENT,
    SYSTEM_PROMPTS,
    AGENT_TEMPERATURE,
    DATA_DIR,
)
from tools.search_tools import TourismSearchTool


CHARTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "charts")
os.makedirs(CHARTS_DIR, exist_ok=True)

MAX_HISTORY = 20
MAX_RETRIES = 3
AGENT_MAX_TOKENS = 4096

BLOCKED_KEYWORDS = [
    "import os", "import sys", "subprocess", "shutil",
    "rmdir", "unlink", "remove(", "rmtree",
    "__import__", "eval(", "open(", "write(",
]

MONTH_NAMES_FR = {
    1: "Janvier", 2: "Fevrier", 3: "Mars", 4: "Avril",
    5: "Mai", 6: "Juin", 7: "Juillet", 8: "Aout",
    9: "Septembre", 10: "Octobre", 11: "Novembre", 12: "Decembre",
}


class DataAnalyticsAgent:

    def __init__(self):
        self.client = AzureOpenAI(
            api_key=AZURE_OPENAI_API_KEY,
            azure_endpoint=AZURE_OPENAI_ENDPOINT,
            api_version=AZURE_OPENAI_API_VERSION,
        )
        self.deployment = AZURE_OPENAI_DEPLOYMENT
        self.agent_name = "Analyste de Donnees STATOUR"

        print("=" * 60)
        print("📊 Initializing Data Analytics Agent")
        print("=" * 60)

        self.datasets = {}
        self.active_dataset_name = None

        print("\n📂 Scanning data folder...")
        self._auto_load_all_data()

        # Initialize web search only (no separate ResearcherAgent to avoid double init)
        print("\n🌐 Initializing web search...")
        try:
            self.searcher = TourismSearchTool()
            self.searcher_available = True
            print("   ✅ Tavily connected")
        except Exception as e:
            self.searcher = None
            self.searcher_available = False
            print(f"   ⚠️ Web search unavailable: {e}")

        self.system_prompt = self._build_system_prompt()
        self.conversation_history = [
            {"role": "system", "content": self.system_prompt}
        ]
        self.chart_count = 0

        print(f"\n✅ {self.agent_name} ready")
        print(f"   📁 {len(self.datasets)} dataset(s) loaded")
        if self.active_dataset_name:
            print(f"   📌 Active: {self.active_dataset_name}")
        print("=" * 60 + "\n")

    # ── Auto Load ─────────────────────────────────────────────────────────────

    def _auto_load_all_data(self):
        if not os.path.exists(DATA_DIR):
            print(f"   ⚠️ Data directory not found: {DATA_DIR}")
            return

        all_files = (
            glob.glob(os.path.join(DATA_DIR, "*.xlsx"))
            + glob.glob(os.path.join(DATA_DIR, "*.csv"))
        )

        if not all_files:
            print(f"   ⚠️ No data files found in {DATA_DIR}")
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
                print(f"   ✅ {filename}: {len(df):,} rows x {len(df.columns)} cols")
            except Exception as e:
                print(f"   ❌ {filename}: {e}")

        if self.datasets:
            self.active_dataset_name = list(self.datasets.keys())[0]

    def _load_single_file(self, filepath: str) -> pd.DataFrame:
        ext = os.path.splitext(filepath)[1].lower()
        if ext == ".xlsx":
            df = pd.read_excel(filepath)
        elif ext == ".csv":
            try:
                df = pd.read_csv(filepath, encoding="utf-8")
            except UnicodeDecodeError:
                df = pd.read_csv(filepath, encoding="latin-1")
        else:
            raise ValueError(f"Unsupported: {ext}")
        return self._auto_enrich(df)

    def _auto_enrich(self, df: pd.DataFrame) -> pd.DataFrame:
        for col in df.columns:
            if any(kw in col.lower() for kw in ["date", "dat", "periode", "period"]):
                try:
                    df[col] = pd.to_datetime(df[col])
                    c = col.replace(" ", "_").lower()
                    df[f"{c}_year"] = df[col].dt.year
                    df[f"{c}_month"] = df[col].dt.month
                    df[f"{c}_month_name"] = df[col].dt.month.map(MONTH_NAMES_FR)
                    df[f"{c}_quarter"] = df[col].dt.quarter
                    df[f"{c}_year_month"] = df[col].dt.strftime("%Y-%m")
                except Exception:
                    pass

        for col in df.select_dtypes(include=[np.number]).columns:
            df[col] = df[col].fillna(0)

        if "mre" in df.columns and "tes" in df.columns:
            df["total"] = df["mre"] + df["tes"]

        return df

    # ── Schema Detection ──────────────────────────────────────────────────────

    def _auto_detect_schema(self, df: pd.DataFrame, name: str) -> str:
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
                    f"  {col:30s} : {dtype:10s} | unique={nunique:,} | "
                    f"min={df[col].min():,} | max={df[col].max():,} | sum={df[col].sum():,}"
                )
            elif pd.api.types.is_datetime64_any_dtype(df[col]):
                lines.append(
                    f"  {col:30s} : {dtype:10s} | {df[col].min()} to {df[col].max()}"
                )
            else:
                samples = df[col].dropna().unique()[:8]
                s = ", ".join([str(v) for v in samples])
                if len(s) > 80:
                    s = s[:80] + "..."
                lines.append(
                    f"  {col:30s} : {dtype:10s} | unique={nunique:,} | ex: {s}"
                )

        return "\n".join(lines)

    # ── Value Samples for LLM Context ─────────────────────────────────────────

    def _get_value_samples(self, df: pd.DataFrame) -> str:
        """Generate sample unique values for text columns so LLM knows exact values."""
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

    # ── System Prompt ─────────────────────────────────────────────────────────

    def _build_system_prompt(self) -> str:
        base = SYSTEM_PROMPTS.get("analytics", "You are a data analytics agent.")

        schemas = []
        value_samples = []
        for name, info in self.datasets.items():
            schemas.append(info["schema"])
            value_samples.append(self._get_value_samples(info["df"]))
        schemas_text = "\n\n".join(schemas) if schemas else "No datasets."
        values_text = "\n\n".join(value_samples) if value_samples else ""

        ds_list = ", ".join(self.datasets.keys()) if self.datasets else "None"
        active = self.active_dataset_name or "None"

        return (
            f"{base}\n\n"
            f"DATASETS: {ds_list}\n"
            f"ACTIVE: '{active}' (use as 'df'). Others: datasets['name']\n\n"
            f"SCHEMAS:\n{schemas_text}\n\n"
            f"{values_text}\n\n"
            f"LIBRARIES: pd, np, px (plotly.express), go (plotly.graph_objects), MONTH_NAMES_FR\n"
            f"SAVE CHARTS: fig.write_html('CHART_PATH')\n\n"
            f"CRITICAL CODE RULES:\n"
            f"- The variable 'df' is already loaded as a pandas DataFrame. Do NOT load or read files.\n"
            f"- Do NOT use import statements. All libraries are pre-loaded.\n"
            f"- Use EXACT column names from the schema above.\n"
            f"- Use EXACT values from SAMPLE VALUES above for filtering (e.g., nationalite=='Inde' not 'India').\n"
            f"- For year filtering, use the enriched column date_stat_year (integer), e.g., df[df['date_stat_year']==2025]\n"
            f"- Always print() results.\n"
            f"- Always create a relevant Plotly chart and save with fig.write_html('CHART_PATH').\n"
            f"- Chart must be DIRECTLY related to the question asked.\n"
            f"- Never generate charts about unrelated topics.\n"
            f"- Use plotly_white template. Colors: ['#1B4F72', '#C0392B', '#27AE60', '#F39C12', '#8E44AD']\n"
            f"- Format numbers with :, in f-strings.\n"
            f"- Match user language (French/English).\n\n"
            f"RESPONSE FORMAT:\n"
            f"- Max 3 lines of text insight before the code block.\n"
            f"- Then a single ```python code block.\n"
            f"- Nothing after the code block."
        )

    # ── Load / Switch ─────────────────────────────────────────────────────────

    def load_dataset(self, filepath: str) -> str:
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
            self.system_prompt = self._build_system_prompt()
            self.conversation_history[0] = {
                "role": "system",
                "content": self.system_prompt,
            }

            return (
                f"✅ {filename}: {len(df):,} rows x {len(df.columns)} cols\n"
                f"   📌 Active: {dataset_name}"
            )
        except Exception as e:
            return f"❌ Error: {e}"

    def switch_dataset(self, name: str) -> str:
        if name in self.datasets:
            self.active_dataset_name = name
            self.system_prompt = self._build_system_prompt()
            self.conversation_history[0] = {
                "role": "system",
                "content": self.system_prompt,
            }
            df = self.datasets[name]["df"]
            return f"📌 Active: {name} ({len(df):,} rows)"
        return f"❌ Not found. Available: {', '.join(self.datasets.keys())}"

    # ── Safety ────────────────────────────────────────────────────────────────

    def _is_safe_code(self, code: str) -> tuple:
        for kw in BLOCKED_KEYWORDS:
            if kw in code:
                return False, f"Blocked: {kw}"
        return True, ""

    # ── Code Extraction ───────────────────────────────────────────────────────

    def _extract_code(self, response: str) -> str | None:
        pattern = r"```python\s*\n(.*?)```"
        matches = re.findall(pattern, response, re.DOTALL)
        if matches:
            code = matches[0].strip()
            # Remove any import lines the LLM sneaks in
            lines = code.split("\n")
            clean = [
                l
                for l in lines
                if not l.strip().startswith("import ")
                and not l.strip().startswith("from ")
            ]
            return "\n".join(clean)
        return None

    # ── Code Execution ────────────────────────────────────────────────────────

    def _execute_analysis(self, code: str) -> dict:
        result = {"output": "", "chart_path": None, "error": None}

        is_safe, reason = self._is_safe_code(code)
        if not is_safe:
            result["error"] = f"Blocked: {reason}"
            return result

        self.chart_count += 1
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        chart_filename = f"chart_{timestamp}_{self.chart_count}.html"
        chart_path = os.path.join(CHARTS_DIR, chart_filename)
        code = code.replace("CHART_PATH", chart_path)

        datasets_dict = {name: info["df"] for name, info in self.datasets.items()}
        active_df = None
        if self.active_dataset_name and self.active_dataset_name in self.datasets:
            active_df = self.datasets[self.active_dataset_name]["df"]

        exec_globals = {
            "df": active_df,
            "datasets": datasets_dict,
            "pd": pd,
            "np": np,
            "px": px,
            "go": go,
            "MONTH_NAMES_FR": MONTH_NAMES_FR,
        }
        exec_locals = {}

        old_stdout = sys.stdout
        sys.stdout = captured = StringIO()

        try:
            exec(code, exec_globals, exec_locals)
            result["output"] = captured.getvalue()
            if os.path.exists(chart_path):
                result["chart_path"] = chart_path
        except Exception as e:
            result["error"] = f"{type(e).__name__}: {str(e)}"
        finally:
            sys.stdout = old_stdout

        return result

    # ── Context: Web Search ───────────────────────────────────────────────────

    def _needs_web_search(self, message: str) -> bool:
        msg = message.lower()
        web_kw = [
            "actualite", "news", "dernier communique",
            "aujourd'hui", "today", "mondial", "international",
            "mise a jour", "update",
        ]
        data_kw = [
            "graphique", "chart", "graph", "top", "nombre", "number",
            "combien", "how many", "total", "evolution", "trend",
            "poste", "nationalite", "region", "mre", "tes",
            "donne", "give", "montre", "show", "liste", "list",
            "2023", "2024", "2025", "2026",
        ]
        is_web = any(kw in msg for kw in web_kw)
        is_data = any(kw in msg for kw in data_kw)
        return is_web and not is_data

    def _get_web_context(self, query: str) -> str:
        if not self.searcher_available or not self.searcher:
            return ""
        try:
            print("   🌐 Web search...")
            results = self.searcher.search(query, max_results=3)
            if results and results[0].get("title") != "Erreur":
                parts = [f"[{r['title']}] {r['content'][:150]}" for r in results]
                return "WEB:\n" + "\n".join(parts)
        except Exception:
            pass
        return ""

    # ── History ───────────────────────────────────────────────────────────────

    def _trim_history(self):
        if len(self.conversation_history) > MAX_HISTORY + 1:
            system = self.conversation_history[0]
            recent = self.conversation_history[-(MAX_HISTORY):]
            self.conversation_history = [system] + recent

    # ── Main Chat ─────────────────────────────────────────────────────────────

    def chat(self, user_message: str) -> str:
        if not self.datasets:
            return f"❌ No dataset loaded. Use /load <file> or add files to {DATA_DIR}"

        self._trim_history()

        # Gather web context only when needed
        extra = []
        if self._needs_web_search(user_message):
            ctx = self._get_web_context(user_message)
            if ctx:
                extra.append(ctx)

        augmented = user_message
        if extra:
            augmented = f"{user_message}\n\n---\n" + "\n".join(extra)

        self.conversation_history.append({"role": "user", "content": augmented})

        # First LLM call
        assistant_message = self._call_llm()
        if assistant_message is None:
            self.conversation_history.pop()
            return "⚠️ No response. Please rephrase your question."

        # Store clean user message in history (not augmented)
        self.conversation_history[-1] = {"role": "user", "content": user_message}
        self.conversation_history.append(
            {"role": "assistant", "content": assistant_message}
        )

        # Extract and execute code
        code = self._extract_code(assistant_message)
        if not code:
            return assistant_message

        print("   ⚙️ Executing...")
        exec_result = self._execute_analysis(code)

        # If execution succeeded
        if not exec_result["error"]:
            return self._format_success(assistant_message, exec_result)

        # If execution failed — retry loop
        for attempt in range(1, MAX_RETRIES):
            print(f"   ⚠️ Code error, fixing {attempt}/{MAX_RETRIES}...")
            active_df = self.datasets[self.active_dataset_name]["df"]

            fix_msg = (
                f"The code produced this error:\n{exec_result['error']}\n\n"
                f"Available columns: {list(active_df.columns)}\n"
                f"Available dtypes: {dict(active_df.dtypes.astype(str))}\n\n"
                f"Sample values for text columns:\n"
            )
            for col in active_df.select_dtypes(include=["object"]).columns:
                uniques = active_df[col].dropna().unique()[:10].tolist()
                fix_msg += f"  {col}: {uniques}\n"
            fix_msg += (
                f"\nFix the code. Return ONLY a corrected ```python block. "
                f"Use EXACT column names and EXACT values from above."
            )

            self.conversation_history.append({"role": "user", "content": fix_msg})

            fixed_response = self._call_llm()
            if fixed_response is None:
                continue

            self.conversation_history.append(
                {"role": "assistant", "content": fixed_response}
            )

            fixed_code = self._extract_code(fixed_response)
            if not fixed_code:
                continue

            print(f"   ⚙️ Re-executing (attempt {attempt + 1})...")
            exec_result = self._execute_analysis(fixed_code)

            if not exec_result["error"]:
                return self._format_success(assistant_message, exec_result)

        # All retries failed
        error_text = self._extract_text(assistant_message)
        return f"{error_text}\n\n⚠️ Code execution failed after {MAX_RETRIES} attempts: {exec_result['error']}"

    def _call_llm(self) -> str | None:
        """Call Azure OpenAI and return the response text, or None on failure."""
        try:
            response = self.client.chat.completions.create(
                model=self.deployment,
                messages=self.conversation_history,
                temperature=AGENT_TEMPERATURE,
                max_completion_tokens=AGENT_MAX_TOKENS,
            )
            msg = response.choices[0].message.content
            if msg and msg.strip():
                return msg
            return None
        except Exception as e:
            print(f"   ❌ LLM error: {e}")
            return None

    def _extract_text(self, response: str) -> str:
        """Extract text part only (remove code blocks)."""
        text = re.sub(r"```python\s*\n.*?```", "", response, flags=re.DOTALL).strip()
        return text

    def _format_success(self, assistant_message: str, exec_result: dict) -> str:
        """Format successful execution output."""
        parts = []

        text_part = self._extract_text(assistant_message)
        if text_part:
            parts.append(text_part)

        if exec_result["output"]:
            parts.append(f"\n📋 Results:\n{exec_result['output']}")

        if exec_result["chart_path"]:
            parts.append(f"\n📊 Chart: {exec_result['chart_path']}")

        return "\n".join(parts)

    # ── Quick Commands ────────────────────────────────────────────────────────

    def quick_stats(self, dataset_name: str = None) -> str:
        name = dataset_name or self.active_dataset_name
        if not name or name not in self.datasets:
            return f"❌ Not found. Available: {', '.join(self.datasets.keys())}"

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
                    f"Period: {df[col].min().strftime('%Y-%m')} → {df[col].max().strftime('%Y-%m')}"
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
        if not self.datasets:
            return f"❌ No datasets. Folder: {DATA_DIR}"
        lines = ["📁 DATASETS", "=" * 50]
        for name, info in self.datasets.items():
            df = info["df"]
            mark = " ◀ ACTIVE" if name == self.active_dataset_name else ""
            lines.append(
                f"  {name:25s} | {len(df):>8,} rows | {len(df.columns):>3} cols{mark}"
            )
        lines.append("=" * 50)
        return "\n".join(lines)

    def get_schema(self, dataset_name: str = None) -> str:
        name = dataset_name or self.active_dataset_name
        if not name or name not in self.datasets:
            return f"❌ Not found. Available: {', '.join(self.datasets.keys())}"
        return self.datasets[name]["schema"]

    def get_sample(self, n: int = 5, dataset_name: str = None) -> str:
        name = dataset_name or self.active_dataset_name
        if not name or name not in self.datasets:
            return f"❌ Not found. Available: {', '.join(self.datasets.keys())}"
        return f"📄 {name} (first {n} rows)\n{self.datasets[name]['df'].head(n).to_string()}"

    def get_columns(self, dataset_name: str = None) -> str:
        name = dataset_name or self.active_dataset_name
        if not name or name not in self.datasets:
            return f"❌ Not found. Available: {', '.join(self.datasets.keys())}"
        df = self.datasets[name]["df"]
        lines = [f"📋 {name} — Columns", "=" * 50]
        for i, col in enumerate(df.columns, 1):
            lines.append(
                f"  {i:3d}. {col:30s} {str(df[col].dtype):15s} {df[col].nunique():,} unique"
            )
        return "\n".join(lines)

    def reset_conversation(self):
        self.conversation_history = [
            {"role": "system", "content": self.system_prompt}
        ]
        return "🔄 Reset."

    def get_conversation_length(self) -> int:
        return len(self.conversation_history) - 1


# ─── Main ─────────────────────────────────────────────────────────────────────


def main():
    print()
    print("=" * 60)
    print("📊  STATOUR — Data Analytics Agent")
    print("    Ministere du Tourisme du Maroc")
    print("=" * 60)
    print()
    print("Commands:")
    print("  /datasets        — List loaded datasets")
    print("  /switch <name>   — Switch active dataset")
    print("  /load <file>     — Load new file")
    print("  /stats           — Quick stats")
    print("  /schema          — Dataset schema")
    print("  /columns         — List columns")
    print("  /sample          — Sample rows")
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

            if user_input.lower() == "/quit":
                print("\n👋 Goodbye!")
                break

            if user_input.lower() == "/reset":
                print(f"\n{agent.reset_conversation()}\n")
                continue

            if user_input.lower() == "/datasets":
                print(f"\n{agent.list_datasets()}\n")
                continue

            if user_input.lower().startswith("/switch"):
                parts = user_input.split(maxsplit=1)
                if len(parts) > 1:
                    print(f"\n{agent.switch_dataset(parts[1].strip())}\n")
                else:
                    print("\n❌ Usage: /switch <name>\n")
                continue

            if user_input.lower().startswith("/load"):
                parts = user_input.split(maxsplit=1)
                if len(parts) > 1:
                    print(f"\n{agent.load_dataset(parts[1].strip())}\n")
                else:
                    print("\n❌ Usage: /load <filename>\n")
                continue

            if user_input.lower().startswith("/stats"):
                parts = user_input.split(maxsplit=1)
                name = parts[1].strip() if len(parts) > 1 else None
                print(f"\n{agent.quick_stats(name)}\n")
                continue

            if user_input.lower().startswith("/schema"):
                parts = user_input.split(maxsplit=1)
                name = parts[1].strip() if len(parts) > 1 else None
                print(f"\n{agent.get_schema(name)}\n")
                continue

            if user_input.lower().startswith("/columns"):
                parts = user_input.split(maxsplit=1)
                name = parts[1].strip() if len(parts) > 1 else None
                print(f"\n{agent.get_columns(name)}\n")
                continue

            if user_input.lower().startswith("/sample"):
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


if __name__ == "__main__":
    main()