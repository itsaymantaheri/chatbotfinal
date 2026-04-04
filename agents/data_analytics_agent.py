"""
STATOUR Multi-Agent Chatbot — Data Analytics Agent
===================================================
Loads APF tourism data into Pandas and answers analytical questions
using Azure OpenAI for intent parsing + pre-built analytical functions.
Generates Plotly charts saved as HTML.

Author: STATOUR Project Team
"""

import os
import sys
import json
import re
from datetime import datetime

import pandas as pd
import numpy as np

# --- Path setup -----------------------------------------------------------
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config.settings import (
    AZURE_OPENAI_API_KEY,
    AZURE_OPENAI_ENDPOINT,
    AZURE_OPENAI_API_VERSION,
    AZURE_OPENAI_DEPLOYMENT,
    AGENT_TEMPERATURE,
    AGENT_MAX_COMPLETION_TOKENS,
    SYSTEM_PROMPTS,
    APF_DATA_PATH,
)

from openai import AzureOpenAI

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
CHARTS_DIR = os.path.join(PROJECT_ROOT, "charts")
os.makedirs(CHARTS_DIR, exist_ok=True)

AVAILABLE_FUNCTIONS = """
AVAILABLE ANALYTICAL FUNCTIONS (you must pick ONE per user request):

1.  total_arrivals        — Total MRE + TES with optional filters
2.  arrivals_by_year      — Yearly breakdown of arrivals
3.  arrivals_by_month     — Monthly breakdown (within a year or across all)
4.  top_nationalities     — Top N nationalities by arrivals
5.  bottom_nationalities  — Bottom N nationalities by arrivals
6.  top_border_posts      — Top N border posts by arrivals
7.  arrivals_by_region    — Arrivals per region
8.  arrivals_by_continent — Arrivals per continent
9.  arrivals_by_transport — Arrivals by voie (Aerienne/Maritime/Terrestre)
10. compare_mre_tes       — Compare MRE vs TES volumes with optional filters
11. yoy_growth            — Year-over-year growth rates
12. monthly_seasonality   — Average monthly pattern (seasonality profile)
13. nationality_evolution — Evolution of a specific nationality over time
14. region_ranking        — Rank regions by total arrivals
15. border_post_by_type   — Aggregate by border post type (Airport/Port/Land)
16. time_series           — Raw monthly time series with optional filters
17. share_analysis        — Percentage share of a dimension within a total
18. general_stats         — Descriptive statistics of the full dataset
19. custom_filter         — Apply arbitrary filters and return aggregated results
"""

FUNCTION_CALL_INSTRUCTIONS = """
Based on the user question, respond with ONLY a valid JSON object (no markdown, no explanation) specifying:
{
    "function": "<function_name from the list>",
    "params": { ... parameters ... },
    "chart_type": "bar" | "line" | "pie" | "stacked_bar" | "heatmap" | "none",
    "chart_title": "<descriptive chart title in French>",
    "explanation_request": "<what the user wants explained, in French>"
}

PARAMETER OPTIONS for params:
- "year": integer or null (e.g., 2024)
- "years": list of integers or null (e.g., [2023, 2024])
- "nationality": string or null
- "region": string or null
- "continent": string or null
- "voie": string or null ("V Aérienne", "V Maritime", "V Terrestre")
- "border_post": string or null
- "top_n": integer (default 10)
- "segment": "mre" | "tes" | "both" (default "both")
- "group_by": string or null — column name to group by

If the user explicitly asks for a chart/graphique/visualisation, set chart_type.
If the question is purely numerical, set chart_type to "none".
If unsure, default to "bar" for rankings, "line" for time series, "pie" for shares.

RESPOND WITH JSON ONLY. NO OTHER TEXT.
"""


# ---------------------------------------------------------------------------
# Data Analytics Agent
# ---------------------------------------------------------------------------
class DataAnalyticsAgent:
    """Analytical agent that interprets natural language questions about
    Moroccan tourism data using Pandas + Plotly, powered by Azure OpenAI."""

    def __init__(self):
        print("[Analytics] Initializing Data Analytics Agent...")

        # --- Azure OpenAI client ---
        self.client = AzureOpenAI(
            api_key=AZURE_OPENAI_API_KEY,
            azure_endpoint=AZURE_OPENAI_ENDPOINT,
            api_version=AZURE_OPENAI_API_VERSION,
        )
        self.deployment = AZURE_OPENAI_DEPLOYMENT

        # --- Load data ---
        self.df = self._load_data()

        # --- Conversation history ---
        self.system_prompt = SYSTEM_PROMPTS["analytics"] + (
            "\n\nREGLE ABSOLUE: Tes reponses doivent etre en francais, "
            "structurees et orientees decision. "
            "Utilise des bullet points et des chiffres precis."
        )
        self.conversation_history = []

        # --- Schema description for LLM ---
        self.schema_description = self._build_schema_description()

        # --- Chart counter ---
        self.chart_count = 0

        print(f"[Analytics] Ready. {len(self.df)} rows loaded.")
        print(f"[Analytics] Date range: {self.df['date_stat'].min()} to {self.df['date_stat'].max()}")
        print(f"[Analytics] Charts directory: {CHARTS_DIR}")

    # -----------------------------------------------------------------------
    # Data loading
    # -----------------------------------------------------------------------
    def _load_data(self) -> pd.DataFrame:
        """Load and prepare the APF dataset."""
        print(f"[Analytics] Loading data from {APF_DATA_PATH}...")

        if not os.path.exists(APF_DATA_PATH):
            raise FileNotFoundError(f"Data file not found: {APF_DATA_PATH}")

        df = pd.read_excel(APF_DATA_PATH, engine="openpyxl")
        print(f"[Analytics] Raw data: {df.shape[0]} rows, {df.shape[1]} columns")

        # Ensure date column is datetime
        df["date_stat"] = pd.to_datetime(df["date_stat"])

        # Extract helper columns
        df["year"] = df["date_stat"].dt.year
        df["month"] = df["date_stat"].dt.month
        df["month_name"] = df["date_stat"].dt.strftime("%B")
        df["year_month"] = df["date_stat"].dt.to_period("M").astype(str)

        # Total arrivals column
        df["total"] = df["mre"].fillna(0) + df["tes"].fillna(0)

        # Border post type
        df["post_type"] = df["poste_frontiere"].apply(self._classify_post)

        # Clean string columns
        for col in ["nationalite", "poste_frontiere", "region", "continent", "voie"]:
            df[col] = df[col].astype(str).str.strip()

        print(f"[Analytics] Data prepared. Columns: {list(df.columns)}")
        return df

    @staticmethod
    def _classify_post(name: str) -> str:
        """Classify a border post by its prefix."""
        name = str(name).strip()
        if name.startswith("A ") or name.startswith("A-"):
            return "Aeroport"
        elif name.startswith("P ") or name.startswith("P-"):
            return "Port"
        elif name.startswith("PF ") or name.startswith("PF-"):
            return "Poste Terrestre"
        return "Autre"

    def _build_schema_description(self) -> str:
        """Build a concise schema description for the LLM."""
        years = sorted(self.df["year"].unique())
        regions = sorted(self.df["region"].unique())
        continents = sorted(self.df["continent"].unique())
        voies = sorted(self.df["voie"].unique())
        num_nationalities = self.df["nationalite"].nunique()
        num_posts = self.df["poste_frontiere"].nunique()

        return (
            f"DATASET: APF Tourism Border Data — Morocco\n"
            f"Rows: {len(self.df):,} | Period: {years[0]}-{years[-1]}\n"
            f"Segments: MRE (Marocains Residant a l'Etranger), TES (Touristes Etrangers Sejournistes)\n"
            f"Years available: {years}\n"
            f"Regions ({len(regions)}): {regions}\n"
            f"Continents ({len(continents)}): {continents}\n"
            f"Transport modes: {voies}\n"
            f"Nationalities: {num_nationalities} distinct values\n"
            f"Border posts: {num_posts} distinct values\n"
            f"Key columns: nationalite, poste_frontiere, region, continent, voie, "
            f"date_stat, mre, tes, total, year, month, post_type\n"
        )

    # -----------------------------------------------------------------------
    # Analytical functions (the safe function library)
    # -----------------------------------------------------------------------
    def _apply_filters(self, df: pd.DataFrame, params: dict) -> pd.DataFrame:
        """Apply common filters from params to a dataframe copy."""
        filtered = df.copy()

        if params.get("year"):
            filtered = filtered[filtered["year"] == int(params["year"])]
        if params.get("years"):
            filtered = filtered[filtered["year"].isin([int(y) for y in params["years"]])]
        if params.get("nationality"):
            val = params["nationality"]
            filtered = filtered[filtered["nationalite"].str.contains(val, case=False, na=False)]
        if params.get("region"):
            val = params["region"]
            filtered = filtered[filtered["region"].str.contains(val, case=False, na=False)]
        if params.get("continent"):
            val = params["continent"]
            filtered = filtered[filtered["continent"].str.contains(val, case=False, na=False)]
        if params.get("voie"):
            val = params["voie"]
            filtered = filtered[filtered["voie"].str.contains(val, case=False, na=False)]
        if params.get("border_post"):
            val = params["border_post"]
            filtered = filtered[filtered["poste_frontiere"].str.contains(val, case=False, na=False)]

        return filtered

    def _get_value_columns(self, segment: str) -> list:
        """Return the numeric columns to aggregate based on segment."""
        segment = (segment or "both").lower()
        if segment == "mre":
            return ["mre"]
        elif segment == "tes":
            return ["tes"]
        return ["mre", "tes", "total"]

    def fn_total_arrivals(self, params: dict) -> dict:
        filtered = self._apply_filters(self.df, params)
        cols = self._get_value_columns(params.get("segment"))
        result = {col: int(filtered[col].sum()) for col in cols}
        result["rows_matched"] = len(filtered)
        return {"title": "Total des arrivees", "data": result}

    def fn_arrivals_by_year(self, params: dict) -> dict:
        filtered = self._apply_filters(self.df, params)
        cols = self._get_value_columns(params.get("segment"))
        grouped = filtered.groupby("year")[cols].sum().reset_index()
        grouped = grouped.sort_values("year")
        return {
            "title": "Arrivees par annee",
            "data": grouped.to_dict(orient="records"),
            "columns": ["year"] + cols,
        }

    def fn_arrivals_by_month(self, params: dict) -> dict:
        filtered = self._apply_filters(self.df, params)
        cols = self._get_value_columns(params.get("segment"))
        grouped = filtered.groupby("year_month")[cols].sum().reset_index()
        grouped = grouped.sort_values("year_month")
        return {
            "title": "Arrivees par mois",
            "data": grouped.to_dict(orient="records"),
            "columns": ["year_month"] + cols,
        }

    def fn_top_nationalities(self, params: dict) -> dict:
        filtered = self._apply_filters(self.df, params)
        top_n = int(params.get("top_n", 10))
        segment = params.get("segment", "both")
        sort_col = "total" if segment == "both" else segment
        cols = self._get_value_columns(segment)
        grouped = filtered.groupby("nationalite")[cols].sum().reset_index()
        grouped = grouped.sort_values(sort_col, ascending=False).head(top_n)
        return {
            "title": f"Top {top_n} nationalites",
            "data": grouped.to_dict(orient="records"),
            "columns": ["nationalite"] + cols,
        }

    def fn_bottom_nationalities(self, params: dict) -> dict:
        filtered = self._apply_filters(self.df, params)
        top_n = int(params.get("top_n", 10))
        segment = params.get("segment", "both")
        sort_col = "total" if segment == "both" else segment
        cols = self._get_value_columns(segment)
        grouped = filtered.groupby("nationalite")[cols].sum().reset_index()
        grouped = grouped[grouped[sort_col] > 0]
        grouped = grouped.sort_values(sort_col, ascending=True).head(top_n)
        return {
            "title": f"Bottom {top_n} nationalites",
            "data": grouped.to_dict(orient="records"),
            "columns": ["nationalite"] + cols,
        }

    def fn_top_border_posts(self, params: dict) -> dict:
        filtered = self._apply_filters(self.df, params)
        top_n = int(params.get("top_n", 10))
        cols = self._get_value_columns(params.get("segment"))
        sort_col = cols[-1]
        grouped = filtered.groupby("poste_frontiere")[cols].sum().reset_index()
        grouped = grouped.sort_values(sort_col, ascending=False).head(top_n)
        return {
            "title": f"Top {top_n} postes frontieres",
            "data": grouped.to_dict(orient="records"),
            "columns": ["poste_frontiere"] + cols,
        }

    def fn_arrivals_by_region(self, params: dict) -> dict:
        filtered = self._apply_filters(self.df, params)
        cols = self._get_value_columns(params.get("segment"))
        sort_col = cols[-1]
        grouped = filtered.groupby("region")[cols].sum().reset_index()
        grouped = grouped.sort_values(sort_col, ascending=False)
        return {
            "title": "Arrivees par region",
            "data": grouped.to_dict(orient="records"),
            "columns": ["region"] + cols,
        }

    def fn_arrivals_by_continent(self, params: dict) -> dict:
        filtered = self._apply_filters(self.df, params)
        cols = self._get_value_columns(params.get("segment"))
        sort_col = cols[-1]
        grouped = filtered.groupby("continent")[cols].sum().reset_index()
        grouped = grouped.sort_values(sort_col, ascending=False)
        return {
            "title": "Arrivees par continent",
            "data": grouped.to_dict(orient="records"),
            "columns": ["continent"] + cols,
        }

    def fn_arrivals_by_transport(self, params: dict) -> dict:
        filtered = self._apply_filters(self.df, params)
        cols = self._get_value_columns(params.get("segment"))
        sort_col = cols[-1]
        grouped = filtered.groupby("voie")[cols].sum().reset_index()
        grouped = grouped.sort_values(sort_col, ascending=False)
        return {
            "title": "Arrivees par voie de transport",
            "data": grouped.to_dict(orient="records"),
            "columns": ["voie"] + cols,
        }

    def fn_compare_mre_tes(self, params: dict) -> dict:
        filtered = self._apply_filters(self.df, params)
        group_by = params.get("group_by", "year")
        if group_by not in filtered.columns:
            group_by = "year"
        grouped = filtered.groupby(group_by)[["mre", "tes", "total"]].sum().reset_index()
        grouped = grouped.sort_values(group_by)
        grouped["mre_pct"] = (grouped["mre"] / grouped["total"] * 100).round(1)
        grouped["tes_pct"] = (grouped["tes"] / grouped["total"] * 100).round(1)
        return {
            "title": f"Comparaison MRE vs TES par {group_by}",
            "data": grouped.to_dict(orient="records"),
            "columns": [group_by, "mre", "tes", "total", "mre_pct", "tes_pct"],
        }

    def fn_yoy_growth(self, params: dict) -> dict:
        filtered = self._apply_filters(self.df, params)
        cols = self._get_value_columns(params.get("segment"))
        yearly = filtered.groupby("year")[cols].sum().reset_index().sort_values("year")
        for col in cols:
            yearly[f"{col}_growth_pct"] = yearly[col].pct_change().apply(
                lambda x: round(x * 100, 2) if pd.notna(x) else None
            )
        return {
            "title": "Croissance annuelle (YoY)",
            "data": yearly.to_dict(orient="records"),
            "columns": list(yearly.columns),
        }

    def fn_monthly_seasonality(self, params: dict) -> dict:
        filtered = self._apply_filters(self.df, params)
        cols = self._get_value_columns(params.get("segment"))
        monthly_avg = filtered.groupby("month")[cols].mean().reset_index()
        monthly_avg = monthly_avg.sort_values("month")
        month_names = {
            1: "Janvier", 2: "Fevrier", 3: "Mars", 4: "Avril",
            5: "Mai", 6: "Juin", 7: "Juillet", 8: "Aout",
            9: "Septembre", 10: "Octobre", 11: "Novembre", 12: "Decembre"
        }
        monthly_avg["month_name"] = monthly_avg["month"].map(month_names)
        for col in cols:
            monthly_avg[col] = monthly_avg[col].round(0).astype(int)
        return {
            "title": "Profil de saisonnalite mensuelle (moyenne)",
            "data": monthly_avg.to_dict(orient="records"),
            "columns": ["month", "month_name"] + cols,
        }

    def fn_nationality_evolution(self, params: dict) -> dict:
        nationality = params.get("nationality", "France")
        filtered = self.df[self.df["nationalite"].str.contains(nationality, case=False, na=False)]
        cols = self._get_value_columns(params.get("segment"))
        yearly = filtered.groupby("year")[cols].sum().reset_index().sort_values("year")
        return {
            "title": f"Evolution de {nationality}",
            "data": yearly.to_dict(orient="records"),
            "columns": ["year"] + cols,
        }

    def fn_region_ranking(self, params: dict) -> dict:
        filtered = self._apply_filters(self.df, params)
        grouped = filtered.groupby("region")[["mre", "tes", "total"]].sum().reset_index()
        grouped = grouped.sort_values("total", ascending=False).reset_index(drop=True)
        grouped.index += 1
        grouped["rang"] = grouped.index
        return {
            "title": "Classement des regions",
            "data": grouped.to_dict(orient="records"),
            "columns": ["rang", "region", "mre", "tes", "total"],
        }

    def fn_border_post_by_type(self, params: dict) -> dict:
        filtered = self._apply_filters(self.df, params)
        cols = self._get_value_columns(params.get("segment"))
        grouped = filtered.groupby("post_type")[cols].sum().reset_index()
        grouped = grouped.sort_values(cols[-1], ascending=False)
        return {
            "title": "Arrivees par type de poste frontiere",
            "data": grouped.to_dict(orient="records"),
            "columns": ["post_type"] + cols,
        }

    def fn_time_series(self, params: dict) -> dict:
        filtered = self._apply_filters(self.df, params)
        cols = self._get_value_columns(params.get("segment"))
        ts = filtered.groupby("year_month")[cols].sum().reset_index()
        ts = ts.sort_values("year_month")
        return {
            "title": "Serie temporelle mensuelle",
            "data": ts.to_dict(orient="records"),
            "columns": ["year_month"] + cols,
        }

    def fn_share_analysis(self, params: dict) -> dict:
        filtered = self._apply_filters(self.df, params)
        group_by = params.get("group_by", "continent")
        if group_by not in filtered.columns:
            group_by = "continent"
        segment = params.get("segment", "both")
        sort_col = "total" if segment == "both" else segment
        cols = self._get_value_columns(segment)
        grouped = filtered.groupby(group_by)[cols].sum().reset_index()
        grand_total = grouped[sort_col].sum()
        grouped["part_pct"] = (grouped[sort_col] / grand_total * 100).round(2)
        grouped = grouped.sort_values(sort_col, ascending=False)
        return {
            "title": f"Repartition par {group_by}",
            "data": grouped.to_dict(orient="records"),
            "columns": [group_by] + cols + ["part_pct"],
        }

    def fn_general_stats(self, params: dict) -> dict:
        filtered = self._apply_filters(self.df, params)
        stats = {
            "total_rows": len(filtered),
            "total_mre": int(filtered["mre"].sum()),
            "total_tes": int(filtered["tes"].sum()),
            "total_arrivals": int(filtered["total"].sum()),
            "years": sorted(filtered["year"].unique().tolist()),
            "num_nationalities": int(filtered["nationalite"].nunique()),
            "num_border_posts": int(filtered["poste_frontiere"].nunique()),
            "num_regions": int(filtered["region"].nunique()),
            "avg_monthly_mre": int(filtered.groupby("year_month")["mre"].sum().mean()),
            "avg_monthly_tes": int(filtered.groupby("year_month")["tes"].sum().mean()),
        }
        return {"title": "Statistiques generales", "data": stats}

    def fn_custom_filter(self, params: dict) -> dict:
        filtered = self._apply_filters(self.df, params)
        group_by = params.get("group_by")
        cols = self._get_value_columns(params.get("segment"))
        if group_by and group_by in filtered.columns:
            grouped = filtered.groupby(group_by)[cols].sum().reset_index()
            grouped = grouped.sort_values(cols[-1], ascending=False)
            return {
                "title": f"Resultats filtres groupes par {group_by}",
                "data": grouped.to_dict(orient="records"),
                "columns": [group_by] + cols,
            }
        else:
            result = {col: int(filtered[col].sum()) for col in cols}
            result["rows_matched"] = len(filtered)
            return {"title": "Resultats filtres", "data": result}

    # -----------------------------------------------------------------------
    # Function dispatcher
    # -----------------------------------------------------------------------
    FUNCTION_MAP = {
        "total_arrivals": "fn_total_arrivals",
        "arrivals_by_year": "fn_arrivals_by_year",
        "arrivals_by_month": "fn_arrivals_by_month",
        "top_nationalities": "fn_top_nationalities",
        "bottom_nationalities": "fn_bottom_nationalities",
        "top_border_posts": "fn_top_border_posts",
        "arrivals_by_region": "fn_arrivals_by_region",
        "arrivals_by_continent": "fn_arrivals_by_continent",
        "arrivals_by_transport": "fn_arrivals_by_transport",
        "compare_mre_tes": "fn_compare_mre_tes",
        "yoy_growth": "fn_yoy_growth",
        "monthly_seasonality": "fn_monthly_seasonality",
        "nationality_evolution": "fn_nationality_evolution",
        "region_ranking": "fn_region_ranking",
        "border_post_by_type": "fn_border_post_by_type",
        "time_series": "fn_time_series",
        "share_analysis": "fn_share_analysis",
        "general_stats": "fn_general_stats",
        "custom_filter": "fn_custom_filter",
    }

    def _dispatch(self, function_name: str, params: dict) -> dict:
        """Call the appropriate analytical function."""
        method_name = self.FUNCTION_MAP.get(function_name)
        if not method_name:
            return {"title": "Erreur", "data": f"Fonction inconnue: {function_name}"}
        method = getattr(self, method_name, None)
        if not method:
            return {"title": "Erreur", "data": f"Methode non trouvee: {method_name}"}
        return method(params)

    # -----------------------------------------------------------------------
    # Chart generation
    # -----------------------------------------------------------------------
    def _generate_chart(self, result: dict, chart_type: str, chart_title: str) -> str:
        """Generate a Plotly chart and save as HTML. Returns filepath."""
        try:
            import plotly.graph_objects as go
            import plotly.express as px
        except ImportError:
            return "[Plotly non installe — chart non genere]"

        data = result.get("data")
        if not data or isinstance(data, (str, dict)):
            return "[Pas de donnees tabulaires pour generer un graphique]"

        df_chart = pd.DataFrame(data)
        columns = result.get("columns", list(df_chart.columns))

        if len(columns) < 2:
            return "[Colonnes insuffisantes pour un graphique]"

        x_col = columns[0]
        # Pick the best numeric column for y
        numeric_cols = [c for c in columns[1:] if c in df_chart.columns and pd.api.types.is_numeric_dtype(df_chart[c])]
        if not numeric_cols:
            return "[Pas de colonne numerique pour le graphique]"

        self.chart_count += 1
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"chart_{self.chart_count:03d}_{timestamp}.html"
        filepath = os.path.join(CHARTS_DIR, filename)

        fig = None

        if chart_type == "line":
            fig = go.Figure()
            for col in numeric_cols:
                fig.add_trace(go.Scatter(
                    x=df_chart[x_col], y=df_chart[col],
                    mode="lines+markers", name=col.upper()
                ))

        elif chart_type == "pie":
            y_col = numeric_cols[0]
            fig = go.Figure(data=[go.Pie(
                labels=df_chart[x_col], values=df_chart[y_col],
                textinfo="label+percent", hole=0.3
            )])

        elif chart_type == "stacked_bar":
            fig = go.Figure()
            for col in numeric_cols:
                fig.add_trace(go.Bar(
                    x=df_chart[x_col], y=df_chart[col], name=col.upper()
                ))
            fig.update_layout(barmode="stack")

        elif chart_type == "heatmap":
            if len(numeric_cols) >= 1 and len(df_chart) > 1:
                fig = go.Figure(data=go.Heatmap(
                    z=[df_chart[c].tolist() for c in numeric_cols],
                    x=df_chart[x_col].tolist(),
                    y=[c.upper() for c in numeric_cols],
                    colorscale="YlOrRd"
                ))

        else:  # default: bar
            fig = go.Figure()
            for col in numeric_cols:
                fig.add_trace(go.Bar(
                    x=df_chart[x_col], y=df_chart[col], name=col.upper()
                ))

        if fig is None:
            return "[Impossible de generer le graphique]"

        fig.update_layout(
            title=dict(text=chart_title, font=dict(size=18)),
            template="plotly_white",
            font=dict(family="Arial", size=12),
            legend=dict(orientation="h", yanchor="bottom", y=-0.25),
            margin=dict(l=60, r=40, t=80, b=60),
            height=500,
        )

        fig.write_html(filepath, include_plotlyjs="cdn")
        print(f"[Analytics] Chart saved: {filepath}")
        return filepath

    # -----------------------------------------------------------------------
    # LLM interaction
    # -----------------------------------------------------------------------
    def _parse_user_intent(self, user_message: str) -> dict:
        """Use LLM to parse user question into a function call specification."""
        parsing_prompt = (
            "Tu es un parseur de requetes analytiques pour les donnees touristiques du Maroc.\n\n"
            f"SCHEMA DU DATASET:\n{self.schema_description}\n\n"
            f"{AVAILABLE_FUNCTIONS}\n\n"
            f"{FUNCTION_CALL_INSTRUCTIONS}"
        )

        try:
            response = self.client.chat.completions.create(
                model=self.deployment,
                temperature=AGENT_TEMPERATURE,
                max_completion_tokens=AGENT_MAX_COMPLETION_TOKENS,
                messages=[
                    {"role": "system", "content": parsing_prompt},
                    {"role": "user", "content": user_message},
                ],
            )

            raw = response.choices[0].message.content.strip()
            print(f"[Analytics] LLM intent parse raw: {raw[:200]}...")

            # Clean potential markdown wrapping
            if raw.startswith("```"):
                raw = re.sub(r"^```(?:json)?\s*", "", raw)
                raw = re.sub(r"\s*```$", "", raw)

            parsed = json.loads(raw)
            return parsed

        except json.JSONDecodeError as e:
            print(f"[Analytics] JSON parse error: {e}")
            print(f"[Analytics] Raw response: {raw}")
            return {
                "function": "general_stats",
                "params": {},
                "chart_type": "none",
                "chart_title": "",
                "explanation_request": user_message,
            }
        except Exception as e:
            print(f"[Analytics] Intent parsing error: {e}")
            return {
                "function": "general_stats",
                "params": {},
                "chart_type": "none",
                "chart_title": "",
                "explanation_request": user_message,
            }

    def _generate_narrative(self, user_message: str, result: dict, chart_path: str) -> str:
        """Use LLM to generate a French analytical narrative from the data results."""
        result_text = json.dumps(result, ensure_ascii=False, default=str)

        # Truncate if too long
        if len(result_text) > 3000:
            result_text = result_text[:3000] + "\n... [donnees tronquees]"

        chart_note = ""
        if chart_path and not chart_path.startswith("["):
            chart_note = f"\n\nUn graphique a ete genere et sauvegarde: {os.path.basename(chart_path)}"

        narrative_messages = [
            {"role": "system", "content": self.system_prompt},
            {
                "role": "user",
                "content": (
                    f"Question de l'utilisateur: {user_message}\n\n"
                    f"Resultats de l'analyse:\n{result_text}"
                    f"{chart_note}\n\n"
                    "Fournis une reponse analytique structuree en francais. "
                    "Utilise des bullet points, des chiffres precis, et des interpretations "
                    "orientees decision. Si un graphique a ete genere, mentionne-le."
                ),
            },
        ]

        try:
            response = self.client.chat.completions.create(
                model=self.deployment,
                temperature=AGENT_TEMPERATURE,
                max_completion_tokens=AGENT_MAX_COMPLETION_TOKENS,
                messages=narrative_messages,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            return f"[Erreur generation narrative: {e}]\n\nDonnees brutes:\n{result_text}"

    # -----------------------------------------------------------------------
    # Main chat method
    # -----------------------------------------------------------------------
    def chat(self, user_message: str) -> str:
        """Process a user message and return an analytical response."""
        print(f"\n[Analytics] Processing: {user_message}")

        # Step 1: Parse user intent into function call
        intent = self._parse_user_intent(user_message)
        function_name = intent.get("function", "general_stats")
        params = intent.get("params", {})
        chart_type = intent.get("chart_type", "none")
        chart_title = intent.get("chart_title", "")

        print(f"[Analytics] Function: {function_name} | Params: {params} | Chart: {chart_type}")

        # Step 2: Execute analytical function
        try:
            result = self._dispatch(function_name, params)
        except Exception as e:
            result = {"title": "Erreur d'execution", "data": str(e)}
            print(f"[Analytics] Execution error: {e}")

        # Step 3: Generate chart if requested
        chart_path = ""
        if chart_type and chart_type != "none":
            chart_path = self._generate_chart(result, chart_type, chart_title or result.get("title", ""))

        # Step 4: Generate narrative response
        narrative = self._generate_narrative(user_message, result, chart_path)

        # Append chart info to response
        if chart_path and not chart_path.startswith("["):
            narrative += f"\n\n📊 Graphique sauvegarde: {chart_path}"

        # Update conversation history
        self.conversation_history.append({"role": "user", "content": user_message})
        self.conversation_history.append({"role": "assistant", "content": narrative})

        return narrative

    # -----------------------------------------------------------------------
    # Utility methods
    # -----------------------------------------------------------------------
    def reset(self):
        """Reset conversation history."""
        self.conversation_history = []
        print("[Analytics] Conversation reset.")

    def get_schema(self) -> str:
        """Return schema description."""
        return self.schema_description

    def get_sample(self, n: int = 5) -> str:
        """Return sample rows as string."""
        return self.df.head(n).to_string()

    def list_charts(self) -> list:
        """List generated chart files."""
        if os.path.exists(CHARTS_DIR):
            return [f for f in os.listdir(CHARTS_DIR) if f.endswith(".html")]
        return []


# ---------------------------------------------------------------------------
# Terminal interface
# ---------------------------------------------------------------------------
def main():
    """Run the Data Analytics Agent in terminal mode."""
    print("=" * 70)
    print("  STATOUR — Data Analytics Agent")
    print("  Analyse des donnees touristiques du Maroc")
    print("=" * 70)
    print()
    print("Commandes speciales:")
    print("  /reset   — Reinitialiser la conversation")
    print("  /schema  — Afficher le schema des donnees")
    print("  /sample  — Afficher un echantillon de donnees")
    print("  /charts  — Lister les graphiques generes")
    print("  /quit    — Quitter")
    print()

    agent = DataAnalyticsAgent()

    print()
    print("Pret! Posez vos questions sur les donnees touristiques.")
    print("-" * 70)

    while True:
        try:
            user_input = input("\n🧑 Vous: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\nAu revoir!")
            break

        if not user_input:
            continue

        # Special commands
        if user_input.lower() == "/quit":
            print("\nAu revoir!")
            break

        elif user_input.lower() == "/reset":
            agent.reset()
            print("Conversation reinitialisee.")
            continue

        elif user_input.lower() == "/schema":
            print(f"\n{agent.get_schema()}")
            continue

        elif user_input.lower() == "/sample":
            print(f"\n{agent.get_sample()}")
            continue

        elif user_input.lower() == "/charts":
            charts = agent.list_charts()
            if charts:
                print(f"\n📊 Graphiques generes ({len(charts)}):")
                for c in charts:
                    print(f"   - {c}")
            else:
                print("\nAucun graphique genere.")
            continue

        # Process analytical question
        response = agent.chat(user_input)
        print(f"\n🤖 Analytics: {response}")


if __name__ == "__main__":
    main()