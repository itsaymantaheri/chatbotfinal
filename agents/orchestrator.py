"""
STATOUR Multi-Agent Orchestrator — Fixed
==========================================
3-layer classification: Instant Rules → LLM Understanding → Fallback
Maintains full conversation context for follow-ups.
Auto-reroutes Analytics → Researcher when data unavailable.
Handles typos, mixed languages, frustration, short follow-ups.

Fixes from original:
- Uses shared AzureOpenAI client (singleton)
- Classifier temperature = 0.0 (was 1.0 — caused random routing)
- Thread-safe via lock on all mutable state
- Classification caching (identical messages don't re-call LLM)
- Better conversation context (300 chars, was 120)
- Configuration validation at startup
- Structured logging throughout
- General exception handler in CLI
- Python 3.8+ compatible type hints (Optional instead of str | None)

Usage:
    from agents.orchestrator_agent import Orchestrator

    orch = Orchestrator()
    result = orch.route("Combien de touristes en 2024?")
    print(result["response"])
"""

import os
import sys
import time
import re
import threading
from typing import Optional, List, Dict, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.settings import (
    validate_config,
    AZURE_OPENAI_DEPLOYMENT,
    CLASSIFIER_TEMPERATURE,
    CLASSIFIER_MAX_TOKENS,
    AGENT_NAMES,
    ACTIVE_AGENTS,
)
from utils.base_agent import get_shared_client
from utils.logger import get_logger
from utils.cache import SearchCache

logger = get_logger("statour.orchestrator")


# ══════════════════════════════════════════════════════════════════════════════
# LLM Classifier Prompt Template
# ══════════════════════════════════════════════════════════════════════════════
# {min_year}, {max_year}, {last_agent}, {conversation_context} are replaced
# at runtime with actual values.

CLASSIFIER_SYSTEM_PROMPT = """Tu es le cerveau de routage de STATOUR, la plateforme du Ministère du Tourisme du Maroc. Tu dois comprendre L'INTENTION de l'utilisateur — même si le message contient des fautes, de l'argot, du mélange de langues (français/anglais/arabe/darija), ou est très court.

Tu as 3 agents:

ANALYTICS — Analyse les données du dataset interne (arrivées touristes, MRE, TES, postes frontières, nationalités, régions, continents, voies d'entrée). Le dataset couvre {min_year}–{max_year} UNIQUEMENT. Questions sur des chiffres, statistiques, graphiques, tendances, classements, top N, comparaisons dans cette période → ANALYTICS. Commandes / → ANALYTICS.

RESEARCHER — Recherche sur internet (Tavily) + base documentaire (RAG). Actualités, stratégie, Vision 2030, contexte externe, données historiques HORS {min_year}–{max_year}, explications politiques/économiques, benchmarks internationaux, news, recommandations → RESEARCHER. Aussi quand l'utilisateur demande EXPLICITEMENT de chercher/search/googler → RESEARCHER.

NORMAL — Salutations, aide, questions sur la plateforme STATOUR elle-même, conversation générale, météo, heure, qui es-tu → NORMAL.

CONTEXTE DE CONVERSATION:
{conversation_context}

REGLES STRICTES:
1. Commandes / → TOUJOURS ANALYTICS
2. Demande EXPLICITE de chercher/search/google/internet/tavily → TOUJOURS RESEARCHER
3. Années HORS {min_year}–{max_year} → RESEARCHER
4. Données/chiffres/graphiques/stats pour {min_year}–{max_year} → ANALYTICS
5. Actualités/stratégie/contexte/pourquoi/news → RESEARCHER
6. Salutations/aide/conversation → NORMAL
7. FOLLOW-UP (réponse courte): → MEME agent que le précédent: {last_agent}
8. Doute → {last_agent} si existe, sinon ANALYTICS

UN SEUL MOT: ANALYTICS ou RESEARCHER ou NORMAL"""


# ══════════════════════════════════════════════════════════════════════════════
# No-Data Indicators (triggers auto-reroute Analytics → Researcher)
# ══════════════════════════════════════════════════════════════════════════════

NO_DATA_INDICATORS = [
    "n'apparaît pas", "n'apparait pas", "n'existe pas",
    "pas de données", "aucune donnée", "aucun résultat",
    "not in the dataset", "no data", "not available",
    "en dehors", "hors de la plage", "outside the range",
    "pas dans le dataset", "non disponible", "ne contient pas",
    "does not contain", "no results", "0 rows", "0 lignes",
    "failed after", "données indisponibles",
    "column not found", "colonne introuvable",
    "keyerror", "key error",
]


# ══════════════════════════════════════════════════════════════════════════════
# Instant Classification Constants
# ══════════════════════════════════════════════════════════════════════════════

# Pure greetings (exact match only)
_PURE_GREETINGS = frozenset({
    "bonjour", "bonsoir", "salut", "salam", "hello", "hi", "hey",
    "coucou", "bjr", "bsr", "merci", "thanks", "thank you",
    "shukran", "au revoir", "bye", "bslama", "a bientot",
    "à bientôt", "good morning", "good evening",
    "مرحبا", "السلام عليكم", "سلام", "شكرا",
})

# Explicit search request phrases
_SEARCH_PHRASES = [
    "search", "cherche", "recherche", "tavily", "google",
    "googler", "internet", "look up", "look for", "find online",
    "web search", "en ligne", "sur le web", "sur internet",
    "go search", "can you search", "can u search",
    "could you search", "could u search",
    "peux tu chercher", "peux-tu chercher",
    "fais une recherche", "va chercher", "lance une recherche",
    "cherche sur", "recherche sur", "look it up",
    "search for", "find me", "trouve moi", "trouve-moi",
    "find out", "look online", "check online",
    "check the internet", "go online", "use the internet",
    "use tavily", "use google", "utilise tavily",
    "utilise google", "cherche moi", "cherche-moi",
    "search about", "search on", "look into",
]

# Exact-match follow-up words
_FOLLOWUP_EXACT = frozenset({
    "oui", "non", "yes", "no", "ok", "okay", "d'accord",
    "go", "go ahead", "vas-y", "vas y", "allez",
    "exactement", "exactly", "bien sur", "bien sûr",
    "of course", "sure", "please", "svp", "stp",
    "do it", "just do it", "fais-le", "fais le",
    "continue", "encore", "next", "suivant", "suite",
    "نعم", "لا", "أجل", "طبعا",
})

# Follow-up phrases (substring match)
_FOLLOWUP_PHRASES = [
    "donne moi", "donne-moi", "give me", "show me",
    "montre moi", "montre-moi", "just give", "juste donne",
    "le nombre", "le total", "la liste", "les chiffres",
    "plus de details", "plus de détails", "more details",
    "et pour", "et si", "what about", "how about",
    "même chose", "meme chose", "same for", "pareil pour",
    "aussi pour", "aussi", "also", "and for",
    "i don't care", "i dont care", "je m'en fiche",
    "just tell me", "dis moi juste", "dis-moi juste",
    "arrête de demander", "arrete de demander",
    "stop asking", "just answer", "réponds juste",
    "reponds juste", "what i want", "ce que je veux",
]

# Analytics keywords (fallback layer)
_ANALYTICS_KEYWORDS = [
    "donnée", "données", "data", "dataset", "statistique",
    "chiffre", "chiffres", "nombre", "combien", "total", "somme",
    "graphe", "graphique", "chart", "courbe", "diagramme", "plot",
    "tableau", "table", "excel", "csv", "colonne",
    "arrivée", "arrivées", "touriste", "touristes", "nuitée",
    "mre", "tes", "frontière", "aéroport", "nationalité",
    "région", "top ", "classement", "ranking",
    "tendance", "évolution", "croissance", "baisse", "hausse",
    "compare", "comparaison", "versus", "vs",
    "moyenne", "médiane", "pourcentage",
    "mensuel", "annuel", "trimestriel", "par mois", "par an",
    "analyse", "analyser", "calculer",
    "aérien", "maritime", "terrestre", "voie",
    "continent", "visited", "visitors", "how many",
    "tourists", "arrivals",
]

# Researcher keywords (fallback layer)
_RESEARCHER_KEYWORDS = [
    "actualité", "actualités", "news", "nouvelle",
    "stratégie", "vision 2030", "plan", "politique",
    "pourquoi", "expliquer", "explication", "cause",
    "contexte", "recommandation", "conseil",
    "onmt", "onda", "benchmark", "mondial",
    "événement", "cop", "salon", "forum",
    "marché", "concurrence", "prévision", "forecast",
    "article", "investissement", "impact",
]


# ══════════════════════════════════════════════════════════════════════════════
# Orchestrator
# ══════════════════════════════════════════════════════════════════════════════

class Orchestrator:
    """
    Multi-agent orchestrator for STATOUR.

    Features:
        - 3-layer classification: Instant Rules → LLM → Keyword Fallback
        - Auto-reroute Analytics → Researcher when data not found
        - Full conversation context for follow-up resolution
        - Classification caching
        - Thread-safe
        - Structured logging

    Agents:
        - NormalAgent: Greetings, help, general conversation
        - ResearcherAgent: Web search, RAG, external context
        - DataAnalyticsAgent: Data analysis, charts, statistics
    """

    def __init__(self):
        """Initialize the orchestrator and all sub-agents."""

        # ── Validate configuration ──
        try:
            validate_config(require_tavily=True)
        except Exception as e:
            logger.error("Configuration validation failed: %s", e)
            raise

        print("=" * 60)
        print(f"  {AGENT_NAMES['orchestrator']}")
        print("  Ministère du Tourisme du Maroc")
        print("=" * 60)
        print()

        # ── Shared client ──
        self.client = get_shared_client()
        self.deployment = AZURE_OPENAI_DEPLOYMENT

        # ── Thread safety ──
        self._lock = threading.Lock()

        # ── Classification cache ──
        self._classify_cache = SearchCache(max_size=100, ttl_seconds=300)

        # ── Initialize agents ──
        print("🔧 Initialisation des agents...\n")

        print("  [1/3] 🏛️  Assistant Général...")
        from agents.normal_agent import NormalAgent
        self.normal_agent = NormalAgent()
        print("  ✅ Assistant Général prêt\n")

        print("  [2/3] 🔍 Chercheur Tourisme...")
        from agents.researcher_agent import ResearcherAgent
        self.researcher_agent = ResearcherAgent()
        print("  ✅ Chercheur Tourisme prêt\n")

        print("  [3/3] 📊 Analyste de Données...")
        from agents.data_analytics_agent import DataAnalyticsAgent
        self.analytics_agent = DataAnalyticsAgent()
        print("  ✅ Analyste de Données prêt\n")

        # ── State ──
        self.last_agent: Optional[str] = None
        self.message_count: int = 0
        self.routing_history: List[Tuple[str, str, bool]] = []
        self.conversation_log: List[Tuple[str, str]] = []

        # ── Dataset year range ──
        self.min_year, self.max_year = self._get_dataset_year_range()

        # ── Ready ──
        print("-" * 60)
        print("✅ Tous les agents sont opérationnels.")
        print(f"   📊 Datasets: {len(self.analytics_agent.datasets)}")
        if self.min_year and self.max_year:
            print(f"   📅 Plage données: {self.min_year} → {self.max_year}")
        print("   📚 RAG + 🌐 Web: prêts")
        print("-" * 60)
        print()

        logger.info(
            "Orchestrator ready — %d datasets, year range: %s–%s",
            len(self.analytics_agent.datasets),
            self.min_year or "?",
            self.max_year or "?",
        )

    # ══════════════════════════════════════════════════════════════════════
    # HELPERS
    # ══════════════════════════════════════════════════════════════════════

    def _get_dataset_year_range(self) -> Tuple[Optional[int], Optional[int]]:
        """Extract min/max year from the active dataset."""
        try:
            name = self.analytics_agent.active_dataset_name
            if not name:
                return None, None
            df = self.analytics_agent.datasets[name]["df"]
            for col in df.columns:
                if "year" in col.lower():
                    return int(df[col].min()), int(df[col].max())
        except Exception as e:
            logger.debug("Could not determine year range: %s", e)
        return None, None

    def _years_in_message(self, message: str) -> List[int]:
        """Extract 4-digit years (1900-2099) from the message."""
        return [int(y) for y in re.findall(r"\b(19\d{2}|20\d{2})\b", message)]

    def _all_years_outside_range(self, years: List[int]) -> bool:
        """Check if ALL mentioned years are outside the dataset range."""
        if not years or not self.min_year or not self.max_year:
            return False
        return all(y < self.min_year or y > self.max_year for y in years)

    def _build_conversation_context(self) -> str:
        """Build conversation context string for the LLM classifier."""
        if not self.conversation_log:
            return "Aucune conversation précédente. Premier message."

        lines = []
        # Use last 8 entries, with up to 300 chars each (was 120 — too short)
        for role, text in self.conversation_log[-8:]:
            short = text[:300] + "..." if len(text) > 300 else text
            if role == "user":
                lines.append(f"  USER: {short}")
            else:
                lines.append(f"  AGENT ({role}): {short}")

        return "Derniers échanges:\n" + "\n".join(lines)

    # ══════════════════════════════════════════════════════════════════════
    # LAYER 1 — INSTANT RULES (zero latency, 100% reliable)
    # ══════════════════════════════════════════════════════════════════════

    def _classify_instant(self, user_message: str) -> Optional[str]:
        """
        Catch obvious cases instantly without calling the LLM.

        Returns:
            Agent key ('normal', 'researcher', 'analytics') or None.
        """
        msg = user_message.lower().strip()

        # ── Slash commands → ALWAYS analytics ──
        if msg.startswith("/"):
            return "analytics"

        # ── Pure greetings (exact match) → normal ──
        if msg in _PURE_GREETINGS:
            return "normal"

        # ── Explicit search/internet requests → ALWAYS researcher ──
        for phrase in _SEARCH_PHRASES:
            if phrase in msg:
                return "researcher"

        # ── Years outside dataset range → researcher ──
        years = self._years_in_message(user_message)
        if years and self._all_years_outside_range(years):
            return "researcher"

        # ── Follow-up / short conversational replies → same agent ──
        if self.last_agent:
            # Exact match follow-ups
            if msg in _FOLLOWUP_EXACT:
                return self.last_agent

            # Phrase-based follow-ups
            for phrase in _FOLLOWUP_PHRASES:
                if phrase in msg:
                    return self.last_agent

            # Very short message (1-4 words) after active conversation
            if len(msg.split()) <= 4 and self.message_count > 0:
                return self.last_agent

        # ── Not obvious — needs LLM ──
        return None

    # ══════════════════════════════════════════════════════════════════════
    # LAYER 2 — LLM CLASSIFICATION (understands intent, nuance, typos)
    # ══════════════════════════════════════════════════════════════════════

    def _classify_llm(self, user_message: str) -> Optional[str]:
        """
        LLM-based intent classification.
        Handles reasoning models that don't support custom temperature.
        """
        from config.settings import MODEL_IS_REASONING

        # ── Check cache ──
        cache_key = f"{self.last_agent or 'none'}:{user_message}"
        cached = self._classify_cache.get(cache_key, source="classify")
        if cached is not None:
            logger.debug(
                "Classification cache hit: '%s' → %s",
                user_message[:40], cached,
            )
            return cached

        # ── Build classifier prompt ──
        min_y = self.min_year or "?"
        max_y = self.max_year or "?"
        last = self.last_agent or "AUCUN (premier message)"
        context = self._build_conversation_context()

        prompt = (
            CLASSIFIER_SYSTEM_PROMPT
            .replace("{min_year}", str(min_y))
            .replace("{max_year}", str(max_y))
            .replace("{last_agent}", str(last).upper())
            .replace("{conversation_context}", context)
        )

        # ── Build kwargs ──
        kwargs = {
            "model": self.deployment,
            "messages": [
                {"role": "system", "content": prompt},
                {"role": "user", "content": user_message},
            ],
            "max_completion_tokens": CLASSIFIER_MAX_TOKENS,
        }

        # Only pass temperature for non-reasoning models
        if not MODEL_IS_REASONING and CLASSIFIER_TEMPERATURE != 1:
            kwargs["temperature"] = CLASSIFIER_TEMPERATURE

        # ── Call LLM ──
        try:
            response = self.client.chat.completions.create(**kwargs)

            if not response.choices:
                logger.warning("LLM classifier returned no choices")
                return None

            raw = response.choices[0].message.content
            if not raw:
                logger.warning("LLM classifier returned empty content")
                return None

            raw = raw.strip().upper()

            result = None
            if "ANALYTICS" in raw:
                result = "analytics"
            elif "RESEARCHER" in raw:
                result = "researcher"
            elif "NORMAL" in raw:
                result = "normal"

            if result:
                self._classify_cache.set(cache_key, result, source="classify")
                logger.debug(
                    "LLM classified '%s' → %s (raw: '%s')",
                    user_message[:40], result, raw[:20],
                )

            return result

        except Exception as e:
            error_str = str(e).lower()

            # Auto-recover from temperature/system-role errors
            if "temperature" in error_str or "system" in error_str:
                logger.warning(
                    "Classifier: model compatibility issue — retrying clean"
                )
                try:
                    # Retry with no temperature, convert system to developer
                    retry_msgs = [
                        {"role": "developer", "content": prompt},
                        {"role": "user", "content": user_message},
                    ]
                    response = self.client.chat.completions.create(
                        model=self.deployment,
                        messages=retry_msgs,
                        max_completion_tokens=CLASSIFIER_MAX_TOKENS,
                    )

                    if not response.choices:
                        return None

                    raw = response.choices[0].message.content
                    if not raw:
                        return None

                    raw = raw.strip().upper()
                    result = None
                    if "ANALYTICS" in raw:
                        result = "analytics"
                    elif "RESEARCHER" in raw:
                        result = "researcher"
                    elif "NORMAL" in raw:
                        result = "normal"

                    if result:
                        self._classify_cache.set(
                            cache_key, result, source="classify"
                        )
                    return result

                except Exception as retry_err:
                    logger.error(
                        "Classifier retry also failed: %s", retry_err
                    )
                    return None

            logger.error("LLM classification failed: %s", e)
            return None
    # ══════════════════════════════════════════════════════════════════════
    # LAYER 3 — KEYWORD FALLBACK (only if LLM fails completely)
    # ══════════════════════════════════════════════════════════════════════

    def _classify_fallback(self, user_message: str) -> str:
        """
        Last resort keyword matching. Only runs if LLM returns None.

        Returns:
            Agent key (always returns a value — never None).
        """
        msg = user_message.lower().strip()

        # Analytics keywords
        for kw in _ANALYTICS_KEYWORDS:
            if kw in msg:
                return "analytics"

        # Researcher keywords
        for kw in _RESEARCHER_KEYWORDS:
            if kw in msg:
                return "researcher"

        # Last resort: reuse last agent or default to analytics
        fallback = self.last_agent or "analytics"
        logger.debug(
            "Keyword fallback for '%s' → %s (last_agent=%s)",
            user_message[:40], fallback, self.last_agent,
        )
        return fallback

    # ══════════════════════════════════════════════════════════════════════
    # MAIN CLASSIFY — 3 LAYERS
    # ══════════════════════════════════════════════════════════════════════

    def classify(self, user_message: str) -> str:
        """
        Classify user intent through 3 layers:
            Layer 1: Instant rules (0ms, 100% reliable for obvious cases)
            Layer 2: LLM understanding (1-2s, handles nuance/typos/ambiguity)
            Layer 3: Keyword fallback (0ms, last resort if LLM fails)

        Args:
            user_message: The user's input text.

        Returns:
            Agent key: 'normal', 'researcher', or 'analytics'.
        """
        # ── LAYER 1: Instant ──
        instant = self._classify_instant(user_message)
        if instant:
            logger.debug(
                "Layer 1 (instant): '%s' → %s",
                user_message[:40], instant,
            )
            return instant

        # ── LAYER 2: LLM ──
        llm_result = self._classify_llm(user_message)
        if llm_result:
            # Safety: double-check years even if LLM says analytics
            years = self._years_in_message(user_message)
            if (
                llm_result == "analytics"
                and years
                and self._all_years_outside_range(years)
            ):
                logger.info(
                    "LLM said analytics but years %s are outside range — "
                    "overriding to researcher",
                    years,
                )
                return "researcher"

            logger.debug(
                "Layer 2 (LLM): '%s' → %s",
                user_message[:40], llm_result,
            )
            return llm_result

        # ── LAYER 3: Fallback ──
        fallback = self._classify_fallback(user_message)
        logger.debug(
            "Layer 3 (fallback): '%s' → %s",
            user_message[:40], fallback,
        )
        return fallback

    # ══════════════════════════════════════════════════════════════════════
    # AUTO-REROUTE (Analytics → Researcher when data unavailable)
    # ══════════════════════════════════════════════════════════════════════

    def _should_reroute_to_researcher(self, response: str) -> bool:
        """Check if analytics response indicates missing data."""
        resp_lower = response.lower()
        return any(ind in resp_lower for ind in NO_DATA_INDICATORS)

    # ══════════════════════════════════════════════════════════════════════
    # ROUTE & EXECUTE — Thread-safe
    # ══════════════════════════════════════════════════════════════════════

    def route(self, user_message: str) -> Dict:
        """
        Classify, route, and execute a user message. Thread-safe.

        Args:
            user_message: The user's input text.

        Returns:
            Dict with keys:
                - agent (str): Agent key
                - agent_icon (str): Emoji icon
                - agent_name (str): Display name
                - response (str): Agent response
                - rerouted (bool): Whether auto-reroute occurred
                - classification_time_ms (float): Time for classification
                - total_time_ms (float): Total processing time
        """
        with self._lock:
            return self._route_internal(user_message)

    def _route_internal(self, user_message: str) -> Dict:
        """Internal routing logic (called with self._lock held)."""

        self.message_count += 1
        start = time.time()

        # ── Classify ──
        agent_key = self.classify(user_message)
        classification_time = (time.time() - start) * 1000

        icons = {"normal": "🏛️", "researcher": "🔍", "analytics": "📊"}
        agent_icon = icons.get(agent_key, "🤖")
        agent_name = AGENT_NAMES.get(agent_key, "Agent")

        response = ""
        rerouted = False

        # ── Execute ──
        try:
            if agent_key == "analytics":
                response = self.analytics_agent.chat(user_message)

                # Auto-reroute if analytics can't answer
                if self._should_reroute_to_researcher(response):
                    logger.info(
                        "Auto-rerouting to researcher (data not found)"
                    )
                    web_response = self.researcher_agent.chat(user_message)
                    response = (
                        f"📊 {response}\n\n"
                        f"🔍 **Recherche web complémentaire:**\n"
                        f"{web_response}"
                    )
                    rerouted = True
                    agent_icon = "📊🔍"
                    agent_name = "Analyste + Chercheur"

            elif agent_key == "researcher":
                response = self.researcher_agent.chat(user_message)

            else:
                response = self.normal_agent.chat(user_message)

        except Exception as e:
            response = f"❌ Erreur: {str(e)}"
            logger.error(
                "Agent %s failed for '%s': %s",
                agent_key, user_message[:50], e,
                exc_info=True,
            )

        total_time = (time.time() - start) * 1000

        # ── Update state ──
        self.last_agent = agent_key

        self.conversation_log.append(("user", user_message))
        # Store more context than before (500 chars, was 200)
        self.conversation_log.append((agent_key, response[:500]))

        # Keep conversation log bounded (30 entries, was 20)
        if len(self.conversation_log) > 30:
            self.conversation_log = self.conversation_log[-30:]

        self.routing_history.append((user_message, agent_key, rerouted))

        # Keep routing history bounded
        if len(self.routing_history) > 100:
            self.routing_history = self.routing_history[-100:]

        logger.info(
            "Routed '%s' → %s%s [classify=%.0fms, total=%.0fms]",
            user_message[:50],
            agent_key,
            " (rerouted)" if rerouted else "",
            classification_time,
            total_time,
        )

        return {
            "agent": agent_key,
            "agent_icon": agent_icon,
            "agent_name": agent_name,
            "response": response,
            "rerouted": rerouted,
            "classification_time_ms": round(classification_time, 1),
            "total_time_ms": round(total_time, 1),
        }

    def chat(self, user_message: str) -> str:
        """Simple chat interface — returns just the response text."""
        result = self.route(user_message)
        return result["response"]

    # ══════════════════════════════════════════════════════════════════════
    # ORCHESTRATOR COMMANDS
    # ══════════════════════════════════════════════════════════════════════

    def handle_orchestrator_commands(self, user_message: str) -> Optional[str]:
        """
        Handle orchestrator-level commands.

        Returns:
            Command output string, or None if not a recognized command.
        """
        msg = user_message.strip().lower()

        if msg == "/help":
            return self._help_text()
        elif msg == "/agents":
            return self._agents_status()
        elif msg == "/history":
            return self._routing_history_text()
        elif msg == "/resetall":
            return self._reset_all()
        elif msg == "/cache":
            return self._cache_stats()

        return None

    def _help_text(self) -> str:
        """Generate help text."""
        yr = ""
        if self.min_year and self.max_year:
            yr = (
                f"\n📅 Données: {self.min_year}–{self.max_year} "
                f"(hors plage → web auto)"
            )

        return f"""📋 **Commandes Orchestrateur:**
  `/help`      — Cette aide
  `/agents`    — Statut des agents
  `/history`   — Historique de routage
  `/cache`     — Statistiques cache
  `/resetall`  — Réinitialiser tout

📋 **Commandes Données:**
  `/datasets`  — Datasets chargés
  `/stats`     — Stats du dataset actif
  `/schema`    — Schéma du dataset
  `/columns`   — Colonnes
  `/sample`    — Échantillon
  `/switch X`  — Changer de dataset
  `/load X`    — Charger un fichier
  `/reset`     — Reset conversation
{yr}

💡 Posez votre question naturellement. Le routage est automatique."""

    def _agents_status(self) -> str:
        """Generate agent status report."""
        lines = ["📊 **Agents STATOUR:**\n"]

        agents_info = [
            ("🏛️", "Assistant Général", "normal", self.normal_agent),
            ("🔍", "Chercheur Tourisme", "researcher", self.researcher_agent),
            ("📊", "Analyste de Données", "analytics", self.analytics_agent),
        ]

        for icon, name, key, agent in agents_info:
            active = "✅" if ACTIVE_AGENTS.get(key) else "❌"
            msgs = agent.get_conversation_length()
            lines.append(f"  {icon} {name} — {active} — {msgs} msgs")

        lines.append(f"\n  📁 Datasets: {len(self.analytics_agent.datasets)}")
        if self.min_year and self.max_year:
            lines.append(f"  📅 Plage: {self.min_year}–{self.max_year}")
        lines.append(f"  💬 Messages: {self.message_count}")
        lines.append(f"  🎯 Dernier agent: {self.last_agent or '-'}")

        return "\n".join(lines)

    def _routing_history_text(self) -> str:
        """Generate routing history report."""
        if not self.routing_history:
            return "📭 Aucun historique de routage."

        lines = ["📜 **Historique de routage (10 derniers):**\n"]
        icons = {"normal": "🏛️", "researcher": "🔍", "analytics": "📊"}

        for msg, agent, rr in self.routing_history[-10:]:
            short = msg[:60] + "..." if len(msg) > 60 else msg
            suffix = " → 🔍 (rerouted)" if rr else ""
            icon = icons.get(agent, "🤖")
            lines.append(f"  {icon} `{short}`{suffix}")

        return "\n".join(lines)

    def _cache_stats(self) -> str:
        """Generate cache statistics report."""
        stats = self._classify_cache.stats()
        lines = [
            "🗄️  **Cache Classification:**",
            f"  Size: {stats['size']}/{stats['max_size']}",
            f"  Hits: {stats['hits']}",
            f"  Misses: {stats['misses']}",
            f"  Hit rate: {stats['hit_rate_pct']}%",
            f"  TTL: {stats['ttl_seconds']}s",
        ]

        from utils.cache import shared_cache
        shared_stats = shared_cache.stats()
        lines.extend([
            "",
            "🗄️  **Cache Partagé (search/RAG):**",
            f"  Size: {shared_stats['size']}/{shared_stats['max_size']}",
            f"  Hits: {shared_stats['hits']}",
            f"  Misses: {shared_stats['misses']}",
            f"  Hit rate: {shared_stats['hit_rate_pct']}%",
            f"  By source: {shared_stats['by_source']}",
        ])

        return "\n".join(lines)

    def _reset_all(self) -> str:
        """Reset all agents and orchestrator state."""
        self.normal_agent.reset_conversation()
        self.researcher_agent.reset_conversation()
        self.analytics_agent.reset_conversation()

        self.last_agent = None
        self.conversation_log.clear()
        self.routing_history.clear()
        self.message_count = 0
        self._classify_cache.clear()

        from utils.cache import shared_cache
        shared_cache.clear()

        logger.info("Full system reset")
        return "🔄 Tout réinitialisé (agents + caches)."


# ══════════════════════════════════════════════════════════════════════════════
# CLI Entry Point
# ══════════════════════════════════════════════════════════════════════════════

def main():
    """Interactive CLI for the STATOUR Orchestrator."""

    try:
        orch = Orchestrator()
    except Exception as e:
        print(f"\n❌ Failed to start orchestrator: {e}")
        return

    print("\n💡 Posez votre question naturellement. Routage automatique.")
    print("   /help pour les commandes, /quit pour quitter.\n")

    while True:
        try:
            user_input = input("👤 Vous: ").strip()
            if not user_input:
                continue

            if user_input.lower() == "/quit":
                print("\n👋 Au revoir!")
                break

            # ── Handle orchestrator commands ──
            cmd_result = orch.handle_orchestrator_commands(user_input)
            if cmd_result:
                print(f"\n🎯 Orchestrateur:\n{cmd_result}\n")
                continue

            # ── Route to agent ──
            result = orch.route(user_input)

            header = f"{result['agent_icon']} {result['agent_name']}"
            timing = (
                f"[classify={result['classification_time_ms']}ms | "
                f"total={result['total_time_ms']}ms]"
            )

            if result["rerouted"]:
                header += " (auto-reroute)"

            print(f"\n{header}  {timing}")
            print(f"{result['response']}\n")

        except KeyboardInterrupt:
            print("\n\n👋 Au revoir!")
            break
        except Exception as e:
            print(f"\n❌ Erreur inattendue: {e}\n")
            logger.error("CLI error: %s", e, exc_info=True)


if __name__ == "__main__":
    main()