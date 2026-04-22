"""
STATOUR Multi-Agent Orchestrator
==================================
3-layer classification: Instant Rules → LLM Understanding → Keyword Fallback
Maintains full conversation context for follow-ups.
Auto-reroutes Analytics → Researcher when data unavailable.
Handles typos, mixed languages, frustration, short follow-ups.

Architecture:
    - Layer 1 : Instant rules   (0ms  — slash commands, greetings, year ranges)
    - Layer 2 : LLM classifier  (1-2s — intent, nuance, typos, mixed languages)
    - Layer 3 : Keyword fallback(0ms  — last resort if LLM fails)

    Auto-pipelines:
        Analytics → Researcher  : when dataset has no matching data
        Researcher → Analytics  : when chart is requested with external data

Author : STATOUR Engineering
"""

from __future__ import annotations

import os
import re
import sys
import threading
import time
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.settings import (
    ACTIVE_AGENTS,
    AGENT_NAMES,
    AZURE_OPENAI_DEPLOYMENT,
    CLASSIFIER_MAX_TOKENS,
    CLASSIFIER_TEMPERATURE,
    EMBEDDING_DEPLOYMENT,
    validate_config,
)
from utils.base_agent import get_shared_client
from utils.cache import SearchCache
from utils.context_memory import ConversationMemory
from utils.logger import get_logger

logger = get_logger("statour.orchestrator")


# ══════════════════════════════════════════════════════════════════════════════
# LLM Classifier System Prompt
# ══════════════════════════════════════════════════════════════════════════════
# Placeholders replaced at runtime:
#   {min_year}              — earliest year in the dataset
#   {max_year}              — latest year in the dataset
#   {last_agent}            — agent that handled the previous message
#   {conversation_context}  — semantic memory context block

_CLASSIFIER_SYSTEM_PROMPT: str = """Tu es le cerveau de routage de STATOUR, la plateforme du Ministère du Tourisme du Maroc.
Tu dois comprendre L'INTENTION de l'utilisateur — même si le message contient des fautes,
de l'argot, un mélange de langues (français/anglais/arabe/darija), ou est très court.

═══ LES 3 AGENTS DISPONIBLES ═══

ANALYTICS
  Analyse le dataset interne: arrivées touristes, MRE, TES, postes frontières,
  pays de résidence, régions, continents, voies d'entrée.
  Dataset: {min_year}–{max_year} UNIQUEMENT.
  → Chiffres, stats, graphiques, tendances, classements, top-N,
    comparaisons dans cette période, commandes slash (/...).

RESEARCHER
  Recherche web (Azure web_search) + base documentaire (RAG).
  → Actualités, stratégie, Vision 2030, contexte externe,
    données HORS {min_year}–{max_year}, explications politiques/économiques,
    benchmarks internationaux, news, recommandations.
  → Aussi quand l'utilisateur demande EXPLICITEMENT de chercher/search/googler.

NORMAL
  → Salutations, aide, questions sur STATOUR, conversation générale.

═══ CONTEXTE DE CONVERSATION ═══
{conversation_context}

═══ RÈGLES DE ROUTAGE (priorité décroissante) ═══
1.  Commandes /...                                    → ANALYTICS
2.  Demande explicite chercher/search/google/internet → RESEARCHER
3.  Années mentionnées HORS {min_year}–{max_year}     → RESEARCHER
4.  Données/chiffres/stats {min_year}–{max_year}
    (arrivées, MRE, TES, pays, régions, frontières)   → ANALYTICS
5.  Actualités/stratégie/contexte/pourquoi/news       → RESEARCHER
6.  Salutations/aide/conversation générale            → NORMAL
7.  Graphique/chart/visualisation:
      • Données internes ({min_year}–{max_year})       → ANALYTICS
      • Données externes / autres pays / monde         → RESEARCHER (pipeline auto)
      • Follow-up chart sur ANALYTICS précédent        → ANALYTICS
      • Follow-up chart sur RESEARCHER précédent       → RESEARCHER (pipeline auto)
8.  Follow-up court (même sujet)                      → {last_agent}
9.  Doute                                             → {last_agent} si connu, sinon ANALYTICS

Réponds avec UN SEUL MOT: ANALYTICS  ou  RESEARCHER  ou  NORMAL"""


# ══════════════════════════════════════════════════════════════════════════════
# Reroute Detection
# ══════════════════════════════════════════════════════════════════════════════

_NO_DATA_INDICATORS: Tuple[str, ...] = (
    "aucun enregistrement", "aucune ligne", "aucune donnée", "aucun résultat",
    "aucun résultat trouvé", "pas de données",
    "n'apparaît pas", "n'apparait pas", "n'existe pas",
    "non disponible", "données non disponibles", "données indisponibles",
    "ne contient pas", "pas dans le dataset", "hors de la plage",
    "en dehors", "0 ligne", "0 lignes", "empty dataframe",
    "no data", "no records", "no rows", "no results", "not available",
    "not in the dataset", "does not contain", "0 rows", "outside the range",
)

_CODE_FAILURE_INDICATORS: Tuple[str, ...] = (
    "failed after", "code execution failed",
    "keyerror", "key error", "column not found", "colonne introuvable",
    "nameerror", "name error", "syntaxerror", "syntax error",
    "attributeerror", "typeerror", "indexerror",
)

_CHART_KEYWORDS: Tuple[str, ...] = (
    "chart", "graphe", "graphique", "visualis", "courbe",
    "diagramme", "histogram", "heatmap", "plot", "trace", "affiche",
)


# ══════════════════════════════════════════════════════════════════════════════
# Instant Classification Vocabulary
# ══════════════════════════════════════════════════════════════════════════════

_PURE_GREETINGS: frozenset[str] = frozenset({
    "bonjour", "bonsoir", "salut", "salam", "hello", "hi", "hey",
    "coucou", "bjr", "bsr", "merci", "thanks", "thank you",
    "shukran", "au revoir", "bye", "bslama", "a bientot", "à bientôt",
    "good morning", "good evening", "good afternoon",
    "مرحبا", "السلام عليكم", "سلام", "شكرا",
})

_SEARCH_PHRASES: Tuple[str, ...] = (
    "search", "cherche", "recherche", "tavily", "google", "googler",
    "internet", "look up", "look for", "find online", "web search",
    "en ligne", "sur le web", "sur internet",
    "go search", "can you search", "can u search",
    "could you search", "could u search",
    "peux tu chercher", "peux-tu chercher",
    "fais une recherche", "va chercher", "lance une recherche",
    "cherche sur", "recherche sur", "look it up",
    "search for", "find me", "trouve moi", "trouve-moi",
    "find out", "look online", "check online",
    "check the internet", "go online", "use the internet",
    "use tavily", "use google", "utilise tavily", "utilise google",
    "cherche moi", "cherche-moi", "search about", "search on", "look into",
)

_FOLLOWUP_EXACT: frozenset[str] = frozenset({
    "oui", "non", "yes", "no", "ok", "okay", "d'accord",
    "go", "go ahead", "vas-y", "vas y", "allez",
    "exactement", "exactly", "bien sur", "bien sûr",
    "of course", "sure", "please", "svp", "stp",
    "do it", "just do it", "fais-le", "fais le",
    "continue", "encore", "next", "suivant", "suite",
    "نعم", "لا", "أجل", "طبعا",
})

_FOLLOWUP_PHRASES: Tuple[str, ...] = (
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
    "stop asking", "just answer", "réponds juste", "reponds juste",
    "what i want", "ce que je veux",
    "fait moi tout", "fais moi tout", "fais tout", "fait tout",
    "fait le tout", "fais le tout", "fait moi les", "fais moi les",
    "fait moi ça", "fais moi ça", "fait ça", "fais ça",
    "ok fait", "ok fais", "okay fait", "okay fais",
    "oui fait", "oui fais", "vas-y fait", "allez fait",
)

_ANALYTICS_KEYWORDS: Tuple[str, ...] = (
    "donnée", "données", "data", "dataset", "statistique",
    "chiffre", "chiffres", "nombre", "combien", "total", "somme",
    "graphe", "graphique", "chart", "courbe", "diagramme", "plot",
    "tableau", "table", "excel", "csv", "colonne",
    "arrivée", "arrivées", "touriste", "touristes", "nuitée",
    "mre", "tes", "frontière", "aéroport", "pays de résidence",
    "région", "top ", "classement", "ranking",
    "tendance", "évolution", "croissance", "baisse", "hausse",
    "compare", "comparaison", "versus", "vs",
    "moyenne", "médiane", "pourcentage",
    "mensuel", "annuel", "trimestriel", "par mois", "par an",
    "analyse", "analyser", "calculer",
    "aérien", "maritime", "terrestre", "voie",
    "continent", "visited", "visitors", "how many",
    "tourists", "arrivals",
)

_RESEARCHER_KEYWORDS: Tuple[str, ...] = (
    "actualité", "actualités", "news", "nouvelle",
    "stratégie", "vision 2030", "plan", "politique",
    "pourquoi", "expliquer", "explication", "cause",
    "contexte", "recommandation", "conseil",
    "onmt", "onda", "benchmark", "mondial",
    "événement", "cop", "salon", "forum",
    "marché", "concurrence", "prévision", "forecast",
    "article", "investissement", "impact",
)


# ══════════════════════════════════════════════════════════════════════════════
# Orchestrator
# ══════════════════════════════════════════════════════════════════════════════

class Orchestrator:
    """
    Multi-agent orchestrator for STATOUR.

    Classification pipeline (3 layers)
    ------------------------------------
    Layer 1 — Instant rules   : slash commands, pure greetings, explicit search
                                requests, out-of-range years, short follow-ups.
                                Zero latency, deterministic.
    Layer 2 — LLM classifier  : handles nuance, typos, mixed languages, intent.
                                ~1-2 s latency, cached for identical inputs.
    Layer 3 — Keyword fallback: pure string matching, last resort when LLM fails.

    Execution pipelines
    -------------------
    Normal          : message → classified agent → response
    Auto-reroute    : Analytics returns "no data" → retry with Researcher
    Two-phase chart : Researcher gathers external data → Analytics renders chart

    Conversation memory
    -------------------
    ConversationMemory (semantic):
        - Every turn embedded via Azure OpenAI embeddings (async)
        - Retrieval by cosine similarity — no keyword matching
        - RECENT_WINDOW turns always included
        - Top-K semantically similar older turns pulled on demand
        - LLM cold-summary compression every 12 user turns (background)

    Thread safety
    -------------
    All mutable state is protected by self._lock.
    record_streamed_response() acquires the lock independently
    (called from the streaming server after token emission).
    """

    def __init__(self) -> None:
        """Initialise the orchestrator and all sub-agents."""

        # ── Configuration validation ───────────────────────────────────────
        try:
            validate_config(require_tavily=False)
        except Exception as exc:
            logger.error("Configuration validation failed: %s", exc)
            raise

        print("=" * 62)
        print(f"  {AGENT_NAMES.get('orchestrator', 'STATOUR Orchestrateur')}")
        print("  Ministère du Tourisme du Maroc")
        print("=" * 62)
        print()

        # ── Shared Azure OpenAI client (singleton) ─────────────────────────
        self.client     = get_shared_client()
        self.deployment: str = AZURE_OPENAI_DEPLOYMENT

        # ── Thread safety ──────────────────────────────────────────────────
        self._lock = threading.Lock()

        # ── Classification cache ───────────────────────────────────────────
        self._classify_cache = SearchCache(max_size=100, ttl_seconds=300)

        # ── Agent initialisation ───────────────────────────────────────────
        print("🔧 Initialisation des agents…\n")

        print("  [1/3] 🏛️  Assistant Général…")
        from agents.normal_agent import NormalAgent          # type: ignore
        self.normal_agent = NormalAgent()
        print("  ✅ Assistant Général prêt\n")

        print("  [2/3] 🔍 Chercheur Tourisme…")
        from agents.researcher_agent import ResearcherAgent  # type: ignore
        self.researcher_agent = ResearcherAgent()
        print("  ✅ Chercheur Tourisme prêt\n")

        print("  [3/3] 📊 Analyste de Données…")
        from agents.data_analytics_agent import DataAnalyticsAgent  # type: ignore
        self.analytics_agent = DataAnalyticsAgent()
        print("  ✅ Analyste de Données prêt\n")

        # ── Semantic memory — callable factories ───────────────────────────
        # embed_fn: batch of strings → batch of float vectors
        def _embed_fn(texts: List[str]) -> List[List[float]]:
            response = self.client.embeddings.create(
                model=EMBEDDING_DEPLOYMENT,
                input=texts,
            )
            return [item.embedding for item in response.data]

        # llm_fn: OpenAI-style messages → response string
        # Used only for background cold-summary compression
        def _llm_fn(messages: List[Dict]) -> str:
            response = self.client.chat.completions.create(
                model=self.deployment,
                messages=messages,
                max_completion_tokens=250,
            )
            return response.choices[0].message.content or ""

        # ── ConversationMemory (replaces conversation_log + _session_summary)
        self.memory = ConversationMemory(
            embed_fn=_embed_fn,
            llm_fn=_llm_fn,
        )

        # ── Orchestrator counters ──────────────────────────────────────────
        self.message_count:   int                         = 0
        self.routing_history: List[Tuple[str, str, bool]] = []

        # ── Dataset year range ─────────────────────────────────────────────
        self.min_year, self.max_year = self._get_dataset_year_range()

        # ── Ready banner ───────────────────────────────────────────────────
        print("-" * 62)
        print("✅ Tous les agents sont opérationnels.")
        print(f"   📊 Datasets chargés : {len(self.analytics_agent.datasets)}")
        if self.min_year and self.max_year:
            print(f"   📅 Plage de données : {self.min_year} → {self.max_year}")
        print("   📚 RAG + 🌐 Web     : prêts")
        print(f"   🧠 Mémoire          : sémantique (embeddings)")
        print("-" * 62)
        print()

        logger.info(
            "Orchestrator ready — %d datasets, year range: %s–%s",
            len(self.analytics_agent.datasets),
            self.min_year or "?",
            self.max_year or "?",
        )

    # ──────────────────────────────────────────────────────────────────────
    # Property shim — keeps all existing code using self.last_agent working
    # ──────────────────────────────────────────────────────────────────────

    @property
    def last_agent(self) -> Optional[str]:
        """Most recent agent key — delegates to ConversationMemory."""
        return self.memory.last_agent

    # ──────────────────────────────────────────────────────────────────────
    # Internal Helpers
    # ──────────────────────────────────────────────────────────────────────

    def _get_dataset_year_range(self) -> Tuple[Optional[int], Optional[int]]:
        """Extract min/max year from the currently active dataset."""
        try:
            name = self.analytics_agent.active_dataset_name
            if not name:
                return None, None
            df = self.analytics_agent.datasets[name]["df"]
            for col in df.columns:
                if "year" in col.lower():
                    return int(df[col].min()), int(df[col].max())
        except Exception as exc:
            logger.debug("Could not determine year range: %s", exc)
        return None, None

    def _years_in_message(self, message: str) -> List[int]:
        """Extract all 4-digit years (1900–2099) mentioned in *message*."""
        return [int(y) for y in re.findall(r"\b(19\d{2}|20\d{2})\b", message)]

    def _all_years_outside_range(self, years: List[int]) -> bool:
        """
        Return True only when ALL mentioned years fall outside the dataset range.
        Returns False when no year range is known.
        """
        if not years or not self.min_year or not self.max_year:
            return False
        return all(y < self.min_year or y > self.max_year for y in years)

    def _is_chart_request(self, message: str) -> bool:
        """Return True when the message contains a chart/visualisation keyword."""
        msg_lower = message.lower()
        return any(kw in msg_lower for kw in _CHART_KEYWORDS)

    # ──────────────────────────────────────────────────────────────────────
    # Layer 1 — Instant Rules
    # ──────────────────────────────────────────────────────────────────────

    def _classify_instant(self, user_message: str) -> Optional[str]:
        """
        Catch unambiguous cases without calling the LLM.

        Rules (evaluated in priority order)
        -----
        1. Slash command            → analytics
        2. Pure greeting            → normal
        3. Explicit search phrase   → researcher
        4. All years outside range  → researcher
        5. Exact follow-up word     → last_agent
        6. Short message starting
           with a follow-up word    → last_agent
        7. Follow-up phrase (no
           analytics keywords)      → last_agent
        8. Very short (≤4 words),
           no analytics keywords    → last_agent

        Returns None when the case is not obvious (hand off to LLM).
        """
        msg = user_message.lower().strip()

        # Rule 1: slash commands
        if msg.startswith("/"):
            return "analytics"

        # Rule 2: pure greetings
        if msg in _PURE_GREETINGS:
            return "normal"

        # Rule 3: explicit search/web requests
        for phrase in _SEARCH_PHRASES:
            if phrase in msg:
                return "researcher"

        # Rule 4: year(s) mentioned — all outside dataset range
        years = self._years_in_message(user_message)
        if years and self._all_years_outside_range(years):
            return "researcher"

        # Rules 5-8 require a known previous agent
        if not self.last_agent:
            return None

        # Rule 5: exact single-word / short follow-up
        if msg in _FOLLOWUP_EXACT:
            return self.last_agent

        # Rule 6: short message starting with a follow-up word
        words = msg.split()
        if words and words[0] in _FOLLOWUP_EXACT and len(words) <= 6:
            return self.last_agent

        # Rules 7-8 skip when analytics keywords are present
        has_analytics_kw = any(kw in msg for kw in _ANALYTICS_KEYWORDS)

        # Rule 7: follow-up phrase (substring)
        if not has_analytics_kw:
            for phrase in _FOLLOWUP_PHRASES:
                if phrase in msg:
                    return self.last_agent

        # Rule 8: very short message with no analytics intent
        if len(words) <= 4 and self.message_count > 0 and not has_analytics_kw:
            return self.last_agent

        return None  # not obvious — pass to LLM

    # ──────────────────────────────────────────────────────────────────────
    # Layer 2 — LLM Classification
    # ──────────────────────────────────────────────────────────────────────

    def _classify_llm(self, user_message: str) -> Optional[str]:
        """
        LLM-based intent classification.

        - Uses ConversationMemory.build_classifier_context() for semantic context.
        - Cached per (last_agent, user_message) pair — TTL 5 minutes.
        - Handles reasoning models that reject custom temperature.
        - Auto-retries with 'developer' role on system/temperature errors.

        Returns agent key or None on complete failure.
        """
        from config.settings import MODEL_IS_REASONING  # type: ignore

        # ── Cache check ───────────────────────────────────────────────────
        cache_key = f"{self.last_agent or 'none'}:{user_message}"
        cached = self._classify_cache.get(cache_key, source="classify")
        if cached is not None:
            logger.debug(
                "Classification cache hit: '%s' → %s",
                user_message[:40], cached,
            )
            return cached

        # ── Build classifier prompt with semantic context ──────────────────
        prompt = (
            _CLASSIFIER_SYSTEM_PROMPT
            .replace("{min_year}",             str(self.min_year or "?"))
            .replace("{max_year}",             str(self.max_year or "?"))
            .replace("{last_agent}",           (self.last_agent or "AUCUN").upper())
            .replace(
                "{conversation_context}",
                # Semantic retrieval: embeds the query, finds relevant past turns
                self.memory.build_classifier_context(user_message),
            )
        )

        def _parse_raw(raw: str) -> Optional[str]:
            raw = raw.strip().upper()
            if "ANALYTICS"  in raw: return "analytics"
            if "RESEARCHER" in raw: return "researcher"
            if "NORMAL"     in raw: return "normal"
            return None

        # ── Primary attempt ───────────────────────────────────────────────
        kwargs: Dict = {
            "model":   self.deployment,
            "messages": [
                {"role": "system", "content": prompt},
                {"role": "user",   "content": user_message},
            ],
            "max_completion_tokens": CLASSIFIER_MAX_TOKENS,
        }
        if not MODEL_IS_REASONING and CLASSIFIER_TEMPERATURE != 1:
            kwargs["temperature"] = CLASSIFIER_TEMPERATURE

        try:
            response = self.client.chat.completions.create(**kwargs)
            raw_content = (
                response.choices[0].message.content
                if response.choices else None
            )
            if raw_content:
                result = _parse_raw(raw_content)
                if result:
                    self._classify_cache.set(cache_key, result, source="classify")
                    logger.debug(
                        "LLM classified '%s' → %s (raw: '%s')",
                        user_message[:40], result, raw_content.strip()[:20],
                    )
                    return result
                logger.warning(
                    "LLM classifier returned unrecognised output: '%s'",
                    raw_content.strip()[:40],
                )
            else:
                logger.warning("LLM classifier returned empty content.")
            return None

        except Exception as exc:
            err = str(exc).lower()

            # ── Auto-retry for model compatibility issues ──────────────────
            if "temperature" in err or "system" in err:
                logger.warning(
                    "Classifier: model compatibility issue (%s) — retrying "
                    "with developer role and no temperature.",
                    err[:60],
                )
                try:
                    response = self.client.chat.completions.create(
                        model=self.deployment,
                        messages=[
                            {"role": "developer", "content": prompt},
                            {"role": "user",      "content": user_message},
                        ],
                        max_completion_tokens=CLASSIFIER_MAX_TOKENS,
                    )
                    raw_content = (
                        response.choices[0].message.content
                        if response.choices else None
                    )
                    if raw_content:
                        result = _parse_raw(raw_content)
                        if result:
                            self._classify_cache.set(
                                cache_key, result, source="classify"
                            )
                        return result
                except Exception as retry_exc:
                    logger.error("Classifier retry failed: %s", retry_exc)
                return None

            logger.error("LLM classification failed: %s", exc)
            return None

    # ──────────────────────────────────────────────────────────────────────
    # Layer 3 — Keyword Fallback
    # ──────────────────────────────────────────────────────────────────────

    def _classify_fallback(self, user_message: str) -> str:
        """
        Last-resort keyword matching. Only reached when the LLM returns None.
        Always returns a valid agent key — never None.
        """
        msg = user_message.lower().strip()

        for kw in _ANALYTICS_KEYWORDS:
            if kw in msg:
                logger.debug("Fallback: analytics keyword '%s' matched.", kw)
                return "analytics"

        for kw in _RESEARCHER_KEYWORDS:
            if kw in msg:
                logger.debug("Fallback: researcher keyword '%s' matched.", kw)
                return "researcher"

        fallback = self.last_agent or "analytics"
        logger.debug(
            "Keyword fallback for '%s' → %s (last_agent=%s)",
            user_message[:40], fallback, self.last_agent,
        )
        return fallback

    # ──────────────────────────────────────────────────────────────────────
    # Main Classify — 3 Layers
    # ──────────────────────────────────────────────────────────────────────

    def classify(self, user_message: str) -> str:
        """
        Classify user intent through 3 layers.

        Returns
        -------
        str — Agent key: 'normal', 'researcher', or 'analytics'.
        """
        # Layer 1: instant
        instant = self._classify_instant(user_message)
        if instant:
            logger.debug(
                "Layer 1 (instant): '%s' → %s", user_message[:40], instant
            )
            return instant

        # Layer 2: LLM
        llm_result = self._classify_llm(user_message)
        if llm_result:
            # Safety override: LLM said analytics but year(s) are outside range
            years = self._years_in_message(user_message)
            if (
                llm_result == "analytics"
                and years
                and self._all_years_outside_range(years)
            ):
                logger.info(
                    "LLM → analytics but years %s outside range — overriding "
                    "to researcher.",
                    years,
                )
                return "researcher"

            logger.debug(
                "Layer 2 (LLM): '%s' → %s", user_message[:40], llm_result
            )
            return llm_result

        # Layer 3: keyword fallback
        fallback = self._classify_fallback(user_message)
        logger.debug(
            "Layer 3 (fallback): '%s' → %s", user_message[:40], fallback
        )
        return fallback

    # ──────────────────────────────────────────────────────────────────────
    # Reroute Detection
    # ──────────────────────────────────────────────────────────────────────

    def _should_reroute_to_researcher(self, response: str) -> bool:
        """
        Return True when an analytics response indicates that the requested
        data is genuinely absent from the dataset.

        Explicitly returns False for code execution failures so that bugs
        in generated code do not trigger an unnecessary researcher call.
        """
        resp_lower = response.lower()

        # Code crash — do NOT reroute
        if any(ind in resp_lower for ind in _CODE_FAILURE_INDICATORS):
            return False

        return any(ind in resp_lower for ind in _NO_DATA_INDICATORS)

    # ──────────────────────────────────────────────────────────────────────
    # Route & Execute
    # ──────────────────────────────────────────────────────────────────────

    def route(self, user_message: str) -> Dict:
        """
        Classify, route, and execute a user message. Thread-safe.

        Returns
        -------
        Dict with keys:
            agent                  (str)   — final agent key used
            agent_icon             (str)   — emoji icon
            agent_name             (str)   — display name
            response               (str)   — agent response text
            rerouted               (bool)  — whether auto-reroute occurred
            classification_time_ms (float) — classification duration
            total_time_ms          (float) — end-to-end duration
        """
        with self._lock:
            return self._route_internal(user_message)

    def _route_internal(self, user_message: str) -> Dict:
        """Internal routing logic. Must be called with self._lock held."""

        self.message_count += 1
        start = time.time()

        # ── Classify ──────────────────────────────────────────────────────
        agent_key = self.classify(user_message)
        classification_time = (time.time() - start) * 1000

        _ICONS     = {"normal": "🏛️", "researcher": "🔍", "analytics": "📊"}
        agent_icon = _ICONS.get(agent_key, "🤖")
        agent_name = AGENT_NAMES.get(agent_key, "Agent")
        response   = ""
        rerouted   = False
        is_chart   = self._is_chart_request(user_message)

        # ── Execute ───────────────────────────────────────────────────────
        try:

            # ════ ANALYTICS ══════════════════════════════════════════════
            if agent_key == "analytics":

                actual_message = user_message

                # Inject semantically relevant researcher context when
                # switching from researcher → analytics.
                # Uses cosine similarity — not just "last response".
                if self.memory.prev_agent == "researcher":
                    ctx = self.memory.build_cross_agent_context(
                        target_agent="analytics",
                        query=user_message,
                        max_entries=3,
                    )
                    if ctx:
                        actual_message = (
                            f"{user_message}\n\n"
                            f"[Contexte pertinent des recherches précédentes"
                            f" du Chercheur STATOUR:\n{ctx}]"
                        )

                response = self.analytics_agent.chat(actual_message)

                # Auto-reroute when data is genuinely absent from the dataset.
                # Exception: chart requests are never rerouted — Researcher
                # cannot render charts.
                if self._should_reroute_to_researcher(response) and not is_chart:
                    logger.info(
                        "Auto-rerouting '%s' to researcher (no data in dataset).",
                        user_message[:50],
                    )
                    response   = self.researcher_agent.chat(user_message)
                    rerouted   = True
                    agent_key  = "researcher"
                    agent_icon = "🔍"
                    agent_name = AGENT_NAMES.get("researcher", "Chercheur Tourisme")

            # ════ RESEARCHER ═════════════════════════════════════════════
            elif agent_key == "researcher":

                actual_message = user_message

                # Inject semantically relevant analytics context when
                # switching from analytics → researcher.
                if self.memory.prev_agent == "analytics":
                    ctx = self.memory.build_cross_agent_context(
                        target_agent="researcher",
                        query=user_message,
                        max_entries=2,
                    )
                    if ctx:
                        actual_message = (
                            f"{user_message}\n\n"
                            f"[Contexte pertinent des analyses précédentes"
                            f" de l'Analyste STATOUR:\n{ctx}]"
                        )

                response = self.researcher_agent.chat(actual_message)

                # Two-phase chart pipeline:
                # Researcher gathers external data → Analytics renders chart.
                if is_chart and response and "⚠️" not in response:
                    logger.info(
                        "Chart + external data — handing off to analytics for rendering."
                    )
                    chart_msg = (
                        f"{user_message}\n\n"
                        f"[Données collectées par le Chercheur STATOUR pour ce graphique:\n"
                        f"{response[:1200]}\n\n"
                        f"Génère le graphique en Python à partir de ces données. "
                        f"Si les données sont sous forme de texte, crée un DataFrame Python "
                        f"avec des listes — ex: pd.DataFrame({{'col': [...], 'val': [...]}}) "
                        f"— n'essaie pas de charger des fichiers externes.]"
                    )
                    chart_response = self.analytics_agent.chat(chart_msg)
                    if chart_response and "⚠️ No response" not in chart_response:
                        response   = chart_response
                        agent_key  = "analytics"
                        agent_icon = "📊"
                        agent_name = AGENT_NAMES.get("analytics", "Analyste de Données")
                        rerouted   = True
                        logger.info(
                            "Two-phase chart pipeline complete (researcher → analytics)."
                        )

            # ════ NORMAL ═════════════════════════════════════════════════
            else:
                response = self.normal_agent.chat(user_message)

        except Exception as exc:
            response = f"❌ Erreur agent {agent_key}: {exc}"
            logger.error(
                "Agent '%s' failed for '%s': %s",
                agent_key, user_message[:50], exc,
                exc_info=True,
            )

        total_time = (time.time() - start) * 1000
        self._record_interaction(user_message, agent_key, response, rerouted)

        logger.info(
            "Routed '%s' → %s%s  [classify=%.0fms | total=%.0fms]",
            user_message[:50],
            agent_key,
            " (rerouted)" if rerouted else "",
            classification_time,
            total_time,
        )

        return {
            "agent":                  agent_key,
            "agent_icon":             agent_icon,
            "agent_name":             agent_name,
            "response":               response,
            "rerouted":               rerouted,
            "classification_time_ms": round(classification_time, 1),
            "total_time_ms":          round(total_time, 1),
        }

    def _record_interaction(
        self,
        user_message: str,
        agent_key:    str,
        response:     str,
        rerouted:     bool,
    ) -> None:
        """
        Persist a completed interaction into ConversationMemory.
        Must be called with self._lock held.

        Both turns are embedded asynchronously in background threads —
        this method never blocks on embedding.
        """
        # Store both turns — embeddings computed async in background
        self.memory.add("user",    user_message)
        self.memory.add(agent_key, response,    agent=agent_key)

        # Routing history (lightweight — no embeddings needed)
        self.routing_history.append((user_message, agent_key, rerouted))
        if len(self.routing_history) > 100:
            self.routing_history = self.routing_history[-100:]

    # ──────────────────────────────────────────────────────────────────────
    # Public Convenience Methods
    # ──────────────────────────────────────────────────────────────────────

    def chat(self, user_message: str) -> str:
        """Simple interface — classify, route, and return the response text."""
        return self.route(user_message)["response"]

    def record_streamed_response(
        self,
        user_message: str,
        agent_key:    str,
        response:     str,
        rerouted:     bool = False,
    ) -> None:
        """
        Record a response that was streamed by the server layer.
        Called after token emission is complete.
        """
        with self._lock:
            self.message_count += 1
            self._record_interaction(user_message, agent_key, response, rerouted)

    # ──────────────────────────────────────────────────────────────────────
    # Orchestrator-Level Commands
    # ──────────────────────────────────────────────────────────────────────

    def handle_orchestrator_commands(self, user_message: str) -> Optional[str]:
        """
        Handle orchestrator meta-commands.

        Returns the command output string, or None if the message is not
        a recognised orchestrator command.
        """
        msg = user_message.strip().lower()

        handlers = {
            "/help":     self._help_text,
            "/agents":   self._agents_status,
            "/history":  self._routing_history_text,
            "/resetall": self._reset_all,
            "/cache":    self._cache_stats,
        }

        handler = handlers.get(msg)
        return handler() if handler else None

    def _help_text(self) -> str:
        yr_note = ""
        if self.min_year and self.max_year:
            yr_note = (
                f"\n📅 Données internes : {self.min_year}–{self.max_year} "
                f"(hors plage → web automatiquement)"
            )
        return (
            "📋 **Commandes Orchestrateur:**\n"
            "  `/help`      — Cette aide\n"
            "  `/agents`    — Statut des agents\n"
            "  `/history`   — Historique de routage\n"
            "  `/cache`     — Statistiques cache\n"
            "  `/resetall`  — Réinitialiser tout\n"
            "\n"
            "📋 **Commandes Données (→ Analytics):**\n"
            "  `/datasets`  — Datasets chargés\n"
            "  `/stats`     — Stats du dataset actif\n"
            "  `/schema`    — Schéma du dataset\n"
            "  `/columns`   — Colonnes disponibles\n"
            "  `/sample`    — Échantillon de données\n"
            "  `/switch X`  — Changer de dataset\n"
            "  `/load X`    — Charger un fichier\n"
            "  `/reset`     — Reset conversation agent\n"
            f"{yr_note}\n"
            "\n"
            "💡 Posez votre question naturellement — le routage est automatique."
        )

    def _agents_status(self) -> str:
        lines = ["📊 **Agents STATOUR:**\n"]
        for icon, name, key, agent in [
            ("🏛️", "Assistant Général",   "normal",     self.normal_agent),
            ("🔍", "Chercheur Tourisme",  "researcher", self.researcher_agent),
            ("📊", "Analyste de Données", "analytics",  self.analytics_agent),
        ]:
            active = "✅" if ACTIVE_AGENTS.get(key) else "❌"
            msgs   = agent.get_conversation_length()
            lines.append(f"  {icon} {name:<22} — {active} — {msgs} msgs")

        lines.append(f"\n  📁 Datasets      : {len(self.analytics_agent.datasets)}")
        if self.min_year and self.max_year:
            lines.append(f"  📅 Plage dataset : {self.min_year}–{self.max_year}")
        lines.append(f"  💬 Messages      : {self.message_count}")
        lines.append(f"  🎯 Dernier agent : {self.last_agent or '—'}")
        lines.append(f"  🔁 Flux agents   : {self.memory.agent_flow}")

        # Semantic memory stats
        mem = self.memory.stats()
        lines.append(f"\n  🧠 **Mémoire Sémantique:**")
        lines.append(f"     Tours stockés   : {mem['total_entries']}")
        lines.append(
            f"     Vecteurs prêts  : {mem['embedded']} "
            f"({mem['embedding_coverage']})"
        )
        lines.append(f"     En attente      : {mem['awaiting_embedding']}")
        lines.append(f"     Résumé cold     : {mem['cold_summary_words']} mots")

        return "\n".join(lines)

    def _routing_history_text(self) -> str:
        if not self.routing_history:
            return "📭 Aucun historique de routage."

        lines = ["📜 **Historique de routage (10 derniers) :**\n"]
        icons = {"normal": "🏛️", "researcher": "🔍", "analytics": "📊"}
        for msg, agent, rr in self.routing_history[-10:]:
            short  = (msg[:60] + "…") if len(msg) > 60 else msg
            suffix = " → 🔍 (rerouted)" if rr else ""
            lines.append(f"  {icons.get(agent, '🤖')} `{short}`{suffix}")
        return "\n".join(lines)

    def _cache_stats(self) -> str:
        cs = self._classify_cache.stats()
        lines = [
            "🗄️  **Cache Classification:**",
            f"  Taille    : {cs['size']}/{cs['max_size']}",
            f"  Hits      : {cs['hits']}",
            f"  Misses    : {cs['misses']}",
            f"  Hit rate  : {cs['hit_rate_pct']}%",
            f"  TTL       : {cs['ttl_seconds']}s",
        ]
        try:
            from utils.cache import shared_cache  # type: ignore
            ss = shared_cache.stats()
            lines += [
                "",
                "🗄️  **Cache Partagé (search / RAG):**",
                f"  Taille    : {ss['size']}/{ss['max_size']}",
                f"  Hits      : {ss['hits']}",
                f"  Misses    : {ss['misses']}",
                f"  Hit rate  : {ss['hit_rate_pct']}%",
                f"  Par source: {ss['by_source']}",
            ]
        except Exception:
            pass
        return "\n".join(lines)

    def _reset_all(self) -> str:
        """Reset all agents, orchestrator state, and caches."""
        self.normal_agent.reset_conversation()
        self.researcher_agent.reset_conversation()
        self.analytics_agent.reset_conversation()

        # One call replaces: last_agent, conversation_log,
        # _session_summary, _last_summarized_at
        self.memory.clear()

        self.message_count = 0
        self.routing_history.clear()
        self._classify_cache.clear()

        try:
            from utils.cache import shared_cache  # type: ignore
            shared_cache.clear()
        except Exception:
            pass

        logger.info("Full system reset.")
        return "🔄 Tout réinitialisé — agents, historique et caches."


# ══════════════════════════════════════════════════════════════════════════════
# CLI Entry Point
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    """Interactive CLI for smoke-testing the STATOUR Orchestrator."""
    try:
        orch = Orchestrator()
    except Exception as exc:
        print(f"\n❌ Impossible de démarrer l'orchestrateur: {exc}")
        return

    print("\n💡 Posez votre question naturellement. Routage automatique.")
    print("   /help pour les commandes disponibles, /quit pour quitter.\n")

    while True:
        try:
            user_input = input("👤 Vous: ").strip()
            if not user_input:
                continue

            if user_input.lower() == "/quit":
                print("\n👋 Au revoir !")
                break

            # ── Orchestrator meta-commands ─────────────────────────────────
            cmd_result = orch.handle_orchestrator_commands(user_input)
            if cmd_result:
                print(f"\n🎯 Orchestrateur:\n{cmd_result}\n")
                continue

            # ── Route to agent ─────────────────────────────────────────────
            result = orch.route(user_input)

            header = f"{result['agent_icon']} {result['agent_name']}"
            if result["rerouted"]:
                header += " (auto-reroute)"
            timing = (
                f"[classify={result['classification_time_ms']}ms | "
                f"total={result['total_time_ms']}ms]"
            )

            print(f"\n{header}  {timing}")
            print(f"{result['response']}\n")

        except KeyboardInterrupt:
            print("\n\n👋 Au revoir !")
            break
        except Exception as exc:
            print(f"\n❌ Erreur inattendue : {exc}\n")
            logger.error("CLI error: %s", exc, exc_info=True)


if __name__ == "__main__":
    main()