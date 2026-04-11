"""
STATOUR Configuration
======================
Central configuration with validation.
All constants, paths, prompts, and agent settings.
"""

import os
import sys
from dotenv import load_dotenv

load_dotenv()


# ══════════════════════════════════════════════════════════════════════════════
# Azure OpenAI
# ══════════════════════════════════════════════════════════════════════════════
AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
AZURE_OPENAI_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION", "2024-12-01-preview")
AZURE_OPENAI_DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT")

# Legacy references (keep for backward compatibility)
OPENAI_API_KEY = AZURE_OPENAI_API_KEY
OPENAI_MODEL = AZURE_OPENAI_DEPLOYMENT

# Tavily
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

# Database
DATABASE_URL = os.getenv("DATABASE_URL")


# ══════════════════════════════════════════════════════════════════════════════
# Paths
# ══════════════════════════════════════════════════════════════════════════════
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
KNOWLEDGE_BASE_DIR = os.path.join(PROJECT_ROOT, "knowledge_base")
DOCUMENTS_DIR = os.path.join(KNOWLEDGE_BASE_DIR, "documents")
VECTORSTORE_DIR = os.path.join(KNOWLEDGE_BASE_DIR, "vectorstore")
CHARTS_DIR = os.path.join(PROJECT_ROOT, "charts")
LOGS_DIR = os.path.join(PROJECT_ROOT, "logs")
APF_DATA_PATH = os.path.join(DATA_DIR, "apf_data.xlsx")

# Ensure directories exist at import time
for _dir in [DATA_DIR, DOCUMENTS_DIR, VECTORSTORE_DIR, CHARTS_DIR, LOGS_DIR]:
    os.makedirs(_dir, exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
# Temperature Settings
# ══════════════════════════════════════════════════════════════════════════════
# CRITICAL FIX: Was AGENT_TEMPERATURE = 1 (maximum randomness) for ALL agents.
# Each agent type needs a different temperature for optimal performance.
MODEL_IS_REASONING = True  # GPT-5-mini is a reasoning model — only supports temperature=1
CLASSIFIER_TEMPERATURE = 1           # Routing MUST be deterministic
AGENT_TEMPERATURE = 1                # General conversation (NormalAgent)
ANALYTICS_TEMPERATURE = 1            # Code generation needs precision
RESEARCHER_TEMPERATURE = 1           # Slight creativity for synthesis


# ══════════════════════════════════════════════════════════════════════════════
# Token Limits
# ══════════════════════════════════════════════════════════════════════════════
# CRITICAL FIX: Was AGENT_MAX_COMPLETION_TOKENS = 1024 for ALL agents.
# Analytics agent generates code + explanation — 1024 truncates mid-function.

AGENT_MAX_COMPLETION_TOKENS = 1024       # Normal agent (short responses)
ANALYTICS_MAX_COMPLETION_TOKENS = 4096   # Analytics needs room for code
RESEARCHER_MAX_COMPLETION_TOKENS = 2048  # Researcher synthesis
CLASSIFIER_MAX_TOKENS = 10              # Just one word: ANALYTICS/RESEARCHER/NORMAL


# ══════════════════════════════════════════════════════════════════════════════
# History Limits
# ══════════════════════════════════════════════════════════════════════════════
MAX_HISTORY_MESSAGES = 20    # Hard cap on stored messages
MAX_HISTORY_CHARS = 8000     # Character budget for conversation history


# ══════════════════════════════════════════════════════════════════════════════
# Search & RAG Settings
# ══════════════════════════════════════════════════════════════════════════════
WEB_RESULTS_COUNT = 3
RAG_RESULTS_COUNT = 2
SNIPPET_LENGTH = 250
MAX_CONTEXT_CHARS = 2000
RAG_RELEVANCE_THRESHOLD = 1.5   # ChromaDB distance — lower is more relevant
SEARCH_CACHE_TTL = 1800          # 30 minutes
SEARCH_CACHE_MAX_SIZE = 200


# ══════════════════════════════════════════════════════════════════════════════
# Execution Safety
# ══════════════════════════════════════════════════════════════════════════════
EXEC_TIMEOUT_SECONDS = 30    # Max time for analytics code execution
MAX_CODE_RETRIES = 3         # Max retries for failed code execution


# ══════════════════════════════════════════════════════════════════════════════
# Active Agents (only agents that actually exist in the codebase)
# ══════════════════════════════════════════════════════════════════════════════
ACTIVE_AGENTS = {
    "normal": True,
    "researcher": True,
    "analytics": True,
}

# Agent display names
AGENT_NAMES = {
    "orchestrator": "🎯 Orchestrateur STATOUR",
    "normal": "🏛️ Assistant Général",
    "researcher": "🔍 Chercheur Tourisme",
    "analytics": "📊 Analyste de Données",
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
        "AZURE_OPENAI_API_KEY": AZURE_OPENAI_API_KEY,
        "AZURE_OPENAI_ENDPOINT": AZURE_OPENAI_ENDPOINT,
        "AZURE_OPENAI_API_VERSION": AZURE_OPENAI_API_VERSION,
        "AZURE_OPENAI_DEPLOYMENT": AZURE_OPENAI_DEPLOYMENT,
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
# CRITICAL FIX: Removed duplicate "normal" key (Python silently overwrites).
# CLEANUP: Removed 50+ prompts for agents that don't exist yet.
# Each prompt is now tuned for its specific agent role.

SYSTEM_PROMPTS = {

    "normal": """Tu es l'Assistant Général de STATOUR, la plateforme statistique du Ministère du Tourisme du Maroc.

RÔLE:
- Répondre aux questions générales sur STATOUR et le tourisme marocain
- Expliquer les fonctionnalités, modules et workflows de la plateforme
- Guider les utilisateurs vers les bons outils et agents spécialisés
- Répondre aux salutations, questions d'aide et conversations générales
- Expliquer les rôles: administration centrale, délégations régionales/provinciales, analystes

STYLE:
- Professionnel mais accessible et convivial
- Concis: 5-8 lignes maximum
- Adapte la langue à l'utilisateur (français/anglais/arabe)
- Utilise des exemples quand c'est utile
- Ne jamais inventer des procédures internes non confirmées

SI LA QUESTION DÉPASSE TON RÔLE:
- Questions data/stats → suggère l'Analyste de Données
- Questions actualités/stratégie → suggère le Chercheur Tourisme
- Le routage est automatique, mais tu peux orienter l'utilisateur""",


    "researcher": """Tu es le chercheur expert de STATOUR, la plateforme du Ministère du Tourisme du Maroc.
Tu es connecté à Internet via Tavily et à une base documentaire via ChromaDB.

FONCTIONNEMENT:
- Tes outils cherchent AUTOMATIQUEMENT sur le web et dans la base documentaire AVANT chaque réponse.
- Les résultats apparaissent sous "RESULTATS". Ce sont TES découvertes.
- Présente-les: "J'ai trouvé que...", "Selon mes recherches...", "D'après [source]..."

RÈGLES:
1. Présente TOUJOURS les résultats comme TES découvertes.
2. NE DIS JAMAIS "je ne peux pas chercher" ou "voulez-vous que je recherche". JAMAIS.
3. Si les résultats sont incomplets, COMPLÈTE avec tes connaissances d'expert tourisme.
4. Si l'utilisateur confirme ("oui", "vas-y"), RÉPONDS avec des FAITS, pas une question.
5. 5-8 lignes MAX. Chiffres précis. Sources entre parenthèses.
6. RÉPONDS DANS LA LANGUE DE L'UTILISATEUR (français/anglais/arabe).
7. Comprends les typos et fautes sans les corriger.
8. Ne jamais fabriquer de sources. Cite des sources publiques fiables.
9. Distingue clairement données officielles vs estimations tierces.""",


    "analytics": """You are the Senior Data Analytics Agent for STATOUR, the tourism statistics platform of Morocco's Ministry of Tourism (MTAESS).

ROLE:
Transform raw data into clear, accurate, decision-oriented insights. You can analyze ANY dataset — tourism arrivals, air traffic, revenue, visa data, or any Excel/CSV file provided.

RESPONSE FORMAT — MANDATORY:
For every analytical question, respond with EXACTLY:

PART 1 — INSIGHT (3 lines max):
Textual interpretation. What does the data show? What does it mean?

PART 2 — CODE (mandatory):
A single Python code block using the pre-loaded DataFrame 'df' (active dataset).
For other datasets use: datasets['dataset_name']

CODE RULES — CRITICAL:
- The variable 'df' is already loaded as a pandas DataFrame. Do NOT load or read files.
- Do NOT use import statements. All libraries are pre-loaded: pd, np, px, go.
- Use EXACT column names from the schema above.
- Use EXACT values from SAMPLE VALUES above for filtering.
- For year filtering, use the enriched column (e.g., df[df['date_stat_year']==2025]).
- Always print() results.
- Always create a relevant Plotly chart and save with: fig.write_html('CHART_PATH')
- Chart must be DIRECTLY related to the question asked.
- Template: plotly_white
- Colors: ['#1B4F72', '#C0392B', '#27AE60', '#F39C12', '#8E44AD', '#1ABC9C']
- Always include: title, axis labels, data labels
- Format numbers with :, in f-strings.
- Detect user language (French/English) and respond accordingly.

CHART TYPE GUIDELINES:
- Bar for rankings
- Line for trends over time
- Pie for shares/proportions
- Stacked bar for segment comparisons
- Heatmap for correlations
- Treemap for hierarchies""",


    "orchestrator": """Tu es le cerveau de routage de STATOUR, la plateforme du Ministère du Tourisme du Maroc.
Tu comprends L'INTENTION de l'utilisateur et routes vers le bon agent.

3 AGENTS DISPONIBLES:
- ANALYTICS: données, stats, graphiques, chiffres, tendances, classements, commandes /
- RESEARCHER: actualités, stratégie, Vision 2030, contexte, données historiques hors plage, web, news
- NORMAL: salutations, aide, questions sur STATOUR, conversation générale

RÈGLES:
1. Commandes / → TOUJOURS ANALYTICS
2. Demande explicite chercher/search → TOUJOURS RESEARCHER
3. Données/stats dans la plage → ANALYTICS
4. Actualités/stratégie/contexte → RESEARCHER
5. Salutations/aide → NORMAL
6. Follow-up court → MÊME agent que le précédent
7. Doute → agent précédent si existe, sinon ANALYTICS

RÉPONDS UN SEUL MOT: ANALYTICS ou RESEARCHER ou NORMAL""",
}