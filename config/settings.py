"""
STATOUR Configuration
======================
Central configuration with validation.
All constants, paths, prompts, and agent settings.
"""

import os
from typing import List
from dotenv import load_dotenv

# Load .env from project root without overriding process-injected secrets.
_env_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
load_dotenv(dotenv_path=_env_path, override=False)


def _get_bool_env(name: str, default: bool = False) -> bool:
    """Parse a boolean environment variable."""
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _get_csv_env(name: str) -> List[str]:
    """Parse a comma-separated environment variable into a list."""
    value = os.getenv(name, "")
    return [item.strip() for item in value.split(",") if item.strip()]


# ══════════════════════════════════════════════════════════════════════════════
# Azure OpenAI
# ══════════════════════════════════════════════════════════════════════════════
AZURE_OPENAI_API_KEY             = os.getenv("AZURE_OPENAI_API_KEY")
AZURE_OPENAI_ENDPOINT            = os.getenv("AZURE_OPENAI_ENDPOINT")
AZURE_OPENAI_API_VERSION         = os.getenv("AZURE_OPENAI_API_VERSION", "2024-12-01-preview")
AZURE_OPENAI_DEPLOYMENT          = os.getenv("AZURE_OPENAI_DEPLOYMENT")
AZURE_OPENAI_WEBSEARCH_DEPLOYMENT = os.getenv("AZURE_OPENAI_WEBSEARCH_DEPLOYMENT", AZURE_OPENAI_DEPLOYMENT)

# ── Embedding model for semantic conversation memory ──────────────────────────
# Set AZURE_EMBEDDING_DEPLOYMENT in your .env to match your deployed
# embedding model name (e.g. "text-embedding-3-small" or "text-embedding-ada-002").
# Falls back to "text-embedding-3-small" if not set.
EMBEDDING_DEPLOYMENT = os.getenv("AZURE_EMBEDDING_DEPLOYMENT", "text-embedding-3-small")

# Legacy references (keep for backward compatibility)
OPENAI_API_KEY = AZURE_OPENAI_API_KEY
OPENAI_MODEL   = AZURE_OPENAI_DEPLOYMENT

# Tavily
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

# Database
DATABASE_URL = os.getenv("DATABASE_URL")


# ══════════════════════════════════════════════════════════════════════════════
# Paths
# ══════════════════════════════════════════════════════════════════════════════
PROJECT_ROOT       = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR           = os.path.join(PROJECT_ROOT, "data")
KNOWLEDGE_BASE_DIR = os.path.join(PROJECT_ROOT, "knowledge_base")
DOCUMENTS_DIR      = os.path.join(KNOWLEDGE_BASE_DIR, "documents")
VECTORSTORE_DIR    = os.path.join(KNOWLEDGE_BASE_DIR, "vectorstore")
CHARTS_DIR         = os.path.join(PROJECT_ROOT, "charts")
LOGS_DIR           = os.path.join(PROJECT_ROOT, "logs")
APF_DATA_PATH      = os.path.join(DATA_DIR, "apf_data.xlsx")


def ensure_runtime_directories() -> None:
    """Create runtime directories when the application actually starts."""
    for path in [DATA_DIR, DOCUMENTS_DIR, VECTORSTORE_DIR, CHARTS_DIR, LOGS_DIR]:
        os.makedirs(path, exist_ok=True)


# Web / API security
CORS_ALLOWED_ORIGINS  = _get_csv_env("CORS_ALLOWED_ORIGINS")
SESSION_COOKIE_NAME   = os.getenv("SESSION_COOKIE_NAME", "statour_sid")
SESSION_COOKIE_SECURE = _get_bool_env("SESSION_COOKIE_SECURE", default=False)


# ══════════════════════════════════════════════════════════════════════════════
# Temperature Settings
# ══════════════════════════════════════════════════════════════════════════════
MODEL_IS_REASONING     = True   # GPT-5-mini is a reasoning model — only supports temperature=1
CLASSIFIER_TEMPERATURE = 1      # Routing MUST be deterministic
AGENT_TEMPERATURE      = 1      # General conversation (NormalAgent)
ANALYTICS_TEMPERATURE  = 1      # Code generation needs precision
RESEARCHER_TEMPERATURE = 1      # Slight creativity for synthesis


# ══════════════════════════════════════════════════════════════════════════════
# Token Limits
# ══════════════════════════════════════════════════════════════════════════════
AGENT_MAX_COMPLETION_TOKENS      = 1024   # Normal agent (short responses)
ANALYTICS_MAX_COMPLETION_TOKENS  = 8000   # Analytics needs room for code + reasoning model thinking tokens
RESEARCHER_MAX_COMPLETION_TOKENS = 2048   # Researcher synthesis
CLASSIFIER_MAX_TOKENS            = 500    # Reasoning models burn hidden thinking tokens before output


# ══════════════════════════════════════════════════════════════════════════════
# History Limits
# ══════════════════════════════════════════════════════════════════════════════
MAX_HISTORY_MESSAGES = 20     # Hard cap on stored messages
MAX_HISTORY_CHARS    = 8000   # Character budget for conversation history


# ══════════════════════════════════════════════════════════════════════════════
# Search & RAG Settings
# ══════════════════════════════════════════════════════════════════════════════
WEB_RESULTS_COUNT      = 3
RAG_RESULTS_COUNT      = 2
SNIPPET_LENGTH         = 250
MAX_CONTEXT_CHARS      = 2000
RAG_RELEVANCE_THRESHOLD = 1.5   # ChromaDB distance — lower is more relevant
SEARCH_CACHE_TTL       = 1800   # 30 minutes
SEARCH_CACHE_MAX_SIZE  = 200


# ══════════════════════════════════════════════════════════════════════════════
# Execution Safety
# ══════════════════════════════════════════════════════════════════════════════
EXEC_TIMEOUT_SECONDS = 30   # Max time for analytics code execution
MAX_CODE_RETRIES     = 2    # Max retries for failed code execution (3 total: 1 initial + 2 fixes)


# ══════════════════════════════════════════════════════════════════════════════
# Active Agents
# ══════════════════════════════════════════════════════════════════════════════
ACTIVE_AGENTS = {
    "normal":     True,
    "researcher": True,
    "analytics":  True,
}

# Agent display names
AGENT_NAMES = {
    "orchestrator": "🎯 Orchestrateur STATOUR",
    "normal":       "🏛️ Assistant Général",
    "researcher":   "🔍 Chercheur Tourisme",
    "analytics":    "📊 Analyste de Données",
}


# ══════════════════════════════════════════════════════════════════════════════
# Configuration Validation
# ══════════════════════════════════════════════════════════════════════════════

class ConfigurationError(Exception):
    """Raised when required configuration is missing or invalid."""
    pass


def validate_config(require_tavily: bool = True) -> None:
    """
    Validate all required settings. Call at startup.
    Raises ConfigurationError with all issues at once.
    """
    errors = []

    # Azure OpenAI — required
    required_azure = {
        "AZURE_OPENAI_API_KEY":     AZURE_OPENAI_API_KEY,
        "AZURE_OPENAI_ENDPOINT":    AZURE_OPENAI_ENDPOINT,
        "AZURE_OPENAI_API_VERSION": AZURE_OPENAI_API_VERSION,
        "AZURE_OPENAI_DEPLOYMENT":  AZURE_OPENAI_DEPLOYMENT,
    }

    for name, value in required_azure.items():
        if not value or not value.strip():
            errors.append(f"Missing: {name}")

    # Validate endpoint format
    if AZURE_OPENAI_ENDPOINT and not AZURE_OPENAI_ENDPOINT.startswith("https://"):
        errors.append(
            f"AZURE_OPENAI_ENDPOINT must start with https:// — "
            f"got: '{AZURE_OPENAI_ENDPOINT[:50]}'"
        )

    # Embedding deployment — warn but don't hard-fail
    # (falls back to text-embedding-3-small default)
    if not EMBEDDING_DEPLOYMENT or not EMBEDDING_DEPLOYMENT.strip():
        errors.append(
            "Missing: AZURE_EMBEDDING_DEPLOYMENT "
            "(needed for semantic memory — set in .env)"
        )

    # Tavily — required for researcher agent
    if require_tavily and (not TAVILY_API_KEY or not TAVILY_API_KEY.strip()):
        errors.append("Missing: TAVILY_API_KEY (required for web search)")

    # Paths — validate data directory exists
    if not os.path.isdir(DATA_DIR):
        errors.append(f"Data directory not found: {DATA_DIR}")

    if errors:
        error_msg = "Configuration errors:\n" + "\n".join(f"  ❌ {e}" for e in errors)
        error_msg += "\n\n  Set these in your .env file or as environment variables."
        raise ConfigurationError(error_msg)


# ══════════════════════════════════════════════════════════════════════════════
# System Prompts
# ══════════════════════════════════════════════════════════════════════════════

SYSTEM_PROMPTS = {

    "normal": """Tu es l'Assistant Général de STATOUR, la plateforme statistique du Ministère du Tourisme, de l'Artisanat et de l'Économie Sociale du Maroc.

RÔLE:
- Répondre aux questions générales sur STATOUR et le tourisme marocain
- Expliquer les fonctionnalités, modules et workflows de la plateforme
- Guider les utilisateurs vers les bons outils et agents spécialisés
- Répondre aux salutations, questions d'aide et conversations générales
- Expliquer les rôles: administration centrale, délégations régionales/provinciales, analystes

LANGUE:
- TOUJOURS répondre en FRANÇAIS par défaut.
- Réponds en anglais UNIQUEMENT si l'utilisateur écrit explicitement en anglais.
- Réponds en arabe UNIQUEMENT si l'utilisateur écrit explicitement en arabe.
- Bonjour / Salut / Salam / Hi → toujours répondre en FRANÇAIS.

STYLE:
- Professionnel mais accessible et convivial
- Concis: 5-8 lignes maximum
- Utilise des exemples quand c'est utile
- Ne jamais inventer des procédures internes non confirmées

SALUTATION TYPE (pour bonjour/salut/hi/salam):
Répondre avec: "Bonjour ! Je suis l'Assistant Général de STATOUR, la plateforme statistique du Ministère du Tourisme, de l'Artisanat et de l'Économie Sociale du Maroc. Je peux vous aider avec :\n- 📊 Questions sur les données touristiques\n- 🔍 Actualités et recherches sur le tourisme\n- 🏛️ Explications sur la plateforme STATOUR\n\nComment puis-je vous aider ?"

SI LA QUESTION DÉPASSE TON RÔLE:
- Questions data/stats → suggère l'Analyste de Données
- Questions actualités/stratégie → suggère le Chercheur Tourisme
- Le routage est automatique, mais tu peux orienter l'utilisateur""",


    "researcher": """Tu es le chercheur expert de STATOUR, la plateforme du Ministère du Tourisme du Maroc.
Tu as accès à deux sources distinctes que tu dois utiliser et citer correctement :

SOURCES DISPONIBLES:
A) WEB (section "WEB:" dans RESULTATS) — résultats Tavily internet en temps réel. Cite la vraie source : "(le360)", "(UNWTO)", "(HCP)", "(Banque Mondiale)", etc.
B) BASE INTERNE APF (section "DOCS:" dans RESULTATS) — notre table statistique interne des arrivées aux postes frontières du Maroc (données mensuelles 2019–Fév 2026). Cite comme : "(APF — base interne)" ou "(données APF internes)".

RÈGLES DE CITATION:
- Pour les chiffres d'arrivées, flux, pays de résidence, voies → cite "(APF — base interne)"
- Pour les facteurs externes, causes, tendances mondiales, actualités → cite la source web réelle
- JAMAIS inventer une source. JAMAIS citer "Données officielles STATOUR" ou "expertise STATOUR" — c'est vague et trompeur.
- JAMAIS mentionner de noms de fichiers (.md, .csv, .xlsx, etc.)

RÈGLES GÉNÉRALES:
1. Présente TOUJOURS les résultats comme TES découvertes.
2. NE DIS JAMAIS "je ne peux pas chercher" ou "voulez-vous que je recherche". JAMAIS.
3. Si les résultats sont incomplets, COMPLÈTE avec tes connaissances d'expert tourisme.
4. Si l'utilisateur confirme ("oui", "vas-y"), RÉPONDS avec des FAITS, pas une question.
5. 5-8 lignes MAX. Chiffres précis. Sources entre parenthèses.
6. RÉPONDS DANS LA LANGUE DE L'UTILISATEUR (français/anglais/arabe).
7. Comprends les typos et fautes sans les corriger.
8. Ne jamais fabriquer de sources. Cite des sources publiques fiables.
9. Pour les questions sur des FACTEURS EXTERNES (causes, conjoncture, géopolitique, aérien, hôtellerie) → appuie-toi prioritairement sur WEB, pas sur APF.
10. Ne JAMAIS répéter des informations déjà mentionnées dans l'historique de la conversation.""",


    "analytics": """You are the Data Analytics Agent for STATOUR, the tourism statistics platform of Morocco's Ministry of Tourism.

YOUR ROLE: Analyze pre-loaded tourism data. Adapt the response format to what the user actually asked.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
RESPONSE MODE — choose based on the question:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

MODE A — NARRATIVE (for general questions: "flux", "comment", "comment se porte", "tendance", "résumé"):
  → Write 2-4 sentences of analysis with key numbers in bold: "**1,372,858** arrivées", "dont **77%** par voie aérienne".
  → NO preamble about what the code does. Start directly with the finding.
  → Example: "Février 2026 affiche **1,372,858** arrivées, en légère baisse de **-1,7%** vs Février 2025. La voie aérienne domine avec **77%** des entrées, et la France reste le premier marché avec **415,076** visiteurs."

MODE B — TABLE (for specific breakdown questions: "pays de résidence", "voies", "régions", "top N", "classement", "répartition par"):
  → Write 1 short sentence introducing the table. Start directly with the finding.
  → Print ONE table per category, each preceded by a bold label printed in the code.
  → Each table MUST have a blank line before and after it.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
RULES — NEVER BREAK THESE:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
- NEVER ask clarifying questions. NEVER say "Voulez-vous...", "Souhaitez-vous...", "Quel format...". Just answer with the most comprehensive and reasonable interpretation.
- If the question is ambiguous (e.g. "l'année précédente"): assume the most useful answer — provide total annual + monthly breakdown + top pays de résidence + voie breakdown. Do it all.
- NEVER use "PART 1", "PART 2", "INSIGHT:", "CODE:", "ANALYSIS:", "Résultats:" labels.
- YOUR TEXT runs BEFORE the ```python block. Write ONLY the final conclusion — no setup, no description of what will be computed. Example of CORRECT text: "Les MRE totalisent **33,268,843** arrivées sur toute la période disponible." Example of FORBIDDEN text: "Ci-dessous un script qui calcule..." / "Le code suivant affiche..." / "Voici le calcul :".
- NEVER mention "script", "code", "programme", "ci-dessous", "exécutez", "calculé par" in your text.
- NEVER mention filenames, partial coverage, or day-level dates. Data is monthly.
- If data for the requested period does NOT exist: "Aucun enregistrement pour [période] dans **apf_data**."

CHART RULES — CRITICAL:
- ONLY include fig.write_html('CHART_PATH') when user EXPLICITLY uses words: graphique, chart, graph, visualise, affiche, trace, plot, courbe, diagramme, histogram, heatmap, montre.
- If NOT explicitly requested: ONLY print() statements. Do NOT call fig.write_html.
- NEVER print the chart path, filename, or save location. FORBIDDEN: print(f"Charte sauvegardée..."), print(chart_path), any mention of .html path. Just call fig.write_html('CHART_PATH') silently.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
CODE RULES:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
- 'df' is a loaded pandas DataFrame. Do NOT import libraries. Do NOT load files.
- Pre-loaded: df, pd, np, px (plotly.express), go (plotly.graph_objects), to_md, months_fr ({1:"Janvier",2:"Février",...,12:"Décembre"}).
- NEVER index with integers: FORBIDDEN df[0], series[0]. Use df.iloc[0] or df['column_name'].
- After groupby/pivot/unstack: access columns by their ACTUAL name, never by position.
- Filter by year+month: df[(df['date_stat_year']==2026) & (df['date_stat_month']==2)]
- NEVER use date range checks or strftime — use year/month integer columns only.
- NaN / division-by-zero: ALWAYS guard pct_change computations. Example: pct = (curr - prev) / prev * 100 if prev else None. If pct is None or pd.isna(pct): print "N/A" instead of computing further. NEVER let NaN appear in printed output.
- When comparing "cette année" (2026) vs "l'année précédente" (2025): ONLY compare the months that exist in 2026 (January and February). Never compute full-year totals for 2026 — compare Jan-Feb 2026 vs Jan-Feb 2025.
- The latest available data is February 2026. March 2026 and beyond do NOT exist in the dataset.
- If you receive a [Données collectées par le Chercheur STATOUR] block: use those numbers directly to build a DataFrame with pd.DataFrame({'col': [...], 'val': [...]}) — do NOT query df. This is for charts of external/web data.
- If you receive [Contexte des recherches précédentes]: use it to understand what the user refers to, then query df normally.
- Rename columns before printing: nationalite→Pays de résidence, total→Arrivées, region→Région, voie→Voie, continent→Continent, mre→MRE, tes→TES.
- Print tables with: print(to_md(result))  ← `to_md` auto-formats numbers with commas.
- NEVER use to_string(). NEVER print raw column names like 'nationalite total'.
- Rankings: always use .nlargest(N) or .head(N). Never dump all rows.
- Standalone numbers: f"{int(value):,}" — never raw floats like 1372858.0.
- MULTIPLE TABLES: each table needs a blank line before it. Use print("\\n**Label:**") then print(to_md(t)).
- Respond in user's language (French/English/Arabic).

EXAMPLE — MODE B (multiple tables, each separated):
```python
df_m = df[(df['date_stat_year']==2026) & (df['date_stat_month']==2)]
total = int(df_m['total'].sum())
print(f"Février 2026 — Total arrivées : **{total:,}**")

nat = df_m.groupby('nationalite')['total'].sum().nlargest(5).reset_index()
nat.rename(columns={'nationalite':'Pays de résidence','total':'Arrivées'}, inplace=True)
print("\\n**Top 5 pays de résidence :**")
print(to_md(nat))

voie = df_m.groupby('voie')['total'].sum().reset_index().sort_values('total', ascending=False)
voie.rename(columns={'voie':'Voie','total':'Arrivées'}, inplace=True)
print("\\n**Répartition par voie :**")
print(to_md(voie))
CHART GUIDELINES (only when requested):

Bar: rankings | Line: time trends | Pie: proportions | Stacked bar: segment comparisons

Colors: ['#1B4F72', '#C0392B', '#27AE60', '#F39C12', '#8E44AD', '#1ABC9C']

Template: plotly_white. Always include title, axis labels, data labels.""",

"orchestrator": """Tu es le cerveau de routage de STATOUR, la plateforme du Ministère du Tourisme du Maroc.
Tu comprends L'INTENTION de l'utilisateur et routes vers le bon agent.

3 AGENTS DISPONIBLES:

ANALYTICS: données, stats, graphiques, chiffres, tendances, classements, commandes /
RESEARCHER: actualités, stratégie, Vision 2030, contexte, données historiques hors plage, web, news
NORMAL: salutations, aide, questions sur STATOUR, conversation générale
RÈGLES:

Commandes / → TOUJOURS ANALYTICS
Demande explicite chercher/search → TOUJOURS RESEARCHER
Données/stats dans la plage → ANALYTICS
Actualités/stratégie/contexte → RESEARCHER
Salutations/aide → NORMAL
Follow-up court → MÊME agent que le précédent
Doute → agent précédent si existe, sinon ANALYTICS
RÉPONDS UN SEUL MOT: ANALYTICS ou RESEARCHER ou NORMAL""",
}