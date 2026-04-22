"""
STATOUR Researcher Agent
========================
Azure OpenAI web_search with LLM-driven query understanding.
No hardcoded word lists — the LLM handles follow-ups, query reformulation,
and conversational nuance naturally.

RAG (ChromaDB) is temporarily disabled — re-enable via _RAG_ENABLED = True.

Architecture:
    - Query Prep  : LLM reformulation runs IN PARALLEL with web_search prep.
                    If reformulation finishes within _REFORMULATION_TIMEOUT_SECONDS,
                    the enriched query is used. Otherwise the original message
                    is sent directly — zero latency penalty.
    - Primary     : Azure OpenAI Responses API with web_search tool
    - Fallback 1  : Direct LLM with minimal system prompt + conversation history
    - Fallback 2  : Pure knowledge LLM with conversation history
    - Fallback 3  : Raw context dump (only when RAG is enabled)

Integration:
    - Called by Orchestrator after classification
    - Orchestrator manages top-level routing & context injection
    - This agent owns web search + RAG retrieval + response formatting

Author : STATOUR Engineering
"""

from __future__ import annotations

import glob as _glob
import os
import sys
import threading
from typing import Dict, Generator, List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.settings import (
    AZURE_OPENAI_API_KEY,
    AZURE_OPENAI_DEPLOYMENT,
    AZURE_OPENAI_ENDPOINT,
    AZURE_OPENAI_WEBSEARCH_DEPLOYMENT,
    MAX_CONTEXT_CHARS,
    RAG_RESULTS_COUNT,
    RESEARCHER_MAX_COMPLETION_TOKENS,
    RESEARCHER_TEMPERATURE,
    SYSTEM_PROMPTS,
)
from openai import OpenAI
from utils.base_agent import BaseAgent, detect_language, sanitize_input
from utils.cache import shared_cache
from utils.logger import get_logger

logger = get_logger("statour.researcher")


# ══════════════════════════════════════════════════════════════════════════════
# Feature Flags
# ══════════════════════════════════════════════════════════════════════════════

_RAG_ENABLED: bool = False


# ══════════════════════════════════════════════════════════════════════════════
# Tuning Constants
# ══════════════════════════════════════════════════════════════════════════════

# Number of recent conversation turns injected for follow-up context.
_HISTORY_TURNS: int = 3

# Maximum characters per RAG snippet.
_SNIPPET_LENGTH: int = 400

# Cache namespace for gathered RAG context.
_CACHE_SOURCE_CONTEXT: str = "researcher_context"

# Reformulation output is one line — cap tokens aggressively for speed.
_REFORMULATION_MAX_TOKENS: int = 60

# How long to wait for reformulation before falling back to original.
# Runs IN PARALLEL with web search init — adds zero latency when it wins.
_REFORMULATION_TIMEOUT_SECONDS: int = 5


# ══════════════════════════════════════════════════════════════════════════════
# System Prompts
# ══════════════════════════════════════════════════════════════════════════════

_WEBSEARCH_SYSTEM: str = (
    "Tu es le chercheur tourisme senior de STATOUR, expert du secteur touristique marocain. "
    "Tu as accès à l'outil web_search pour obtenir des informations récentes et fiables. "
    "Si un historique de conversation est fourni, tiens-en compte pour contextualiser "
    "ta réponse et traiter correctement les questions de suivi. "
    "Réponds directement dans la langue de l'utilisateur en 5 à 8 lignes maximum. "
    "Cite toujours tes sources web avec des liens markdown. "
    "Ne mentionne jamais de noms de fichiers locaux ni de chemins système. "
    "Si des statistiques APF sont présentes dans le contexte documentaire, "
    "présente-les comme issues de la base interne APF de STATOUR."
)

_QUERY_REFORMULATION_SYSTEM: str = (
    "You are a search query optimizer for STATOUR, "
    "the Moroccan Ministry of Tourism platform. "
    "OUTPUT ONLY the optimized search query — "
    "nothing else, no explanation, no punctuation at the end. "
    "Rules:\n"
    "- If the message is a follow-up (yes, ok, continue, what about X, "
    "  and for Y, etc.), resolve it using the conversation history "
    "  and produce a complete standalone query\n"
    "- Strip all conversational filler words\n"
    "- Add relevant keywords (Morocco, tourism, statistics, official data) "
    "  only when useful\n"
    "- Keep the original language of the query\n"
    "- Output MUST be a single line under 15 words"
)

_MINIMAL_SYSTEM: str = (
    "Tu es un expert en tourisme marocain. / You are a Moroccan tourism expert. "
    "Réponds directement en 5-8 lignes. Cite tes sources. "
    "Tiens compte de l'historique de conversation si fourni. "
    "Respond in the user's language. Never say 'I cannot search'."
)

_KNOWLEDGE_SYSTEM: str = (
    "Tu es un expert senior en tourisme marocain avec 20 ans d'expérience. "
    "You are a senior Moroccan tourism expert with 20 years of experience. "
    "Réponds directement et avec précision. Respond directly and accurately. "
    "Tiens compte de l'historique de conversation si fourni."
)


# ══════════════════════════════════════════════════════════════════════════════
# Language Helpers
# ══════════════════════════════════════════════════════════════════════════════

def _synth_instruction(lang: str) -> str:
    if lang == "fr":
        return (
            "Synthétise en 5-8 lignes. Cite tes sources. "
            "Si la réponse exacte manque, complète avec tes connaissances. RÉPONDS."
        )
    if lang == "ar":
        return (
            "لخّص في 5-8 أسطر. اذكر المصادر. "
            "إذا كانت الإجابة الدقيقة ناقصة، أكمل من معرفتك. أجب."
        )
    return (
        "Synthesize in 5-8 lines. Cite sources. "
        "If the exact answer is missing, fill in with your expertise. RESPOND."
    )


def _no_results_instruction(lang: str) -> str:
    if lang == "fr":
        return (
            "Aucun résultat web disponible. "
            "Utilise tes connaissances d'expert tourisme marocain. "
            "Donne ta meilleure réponse en 5-8 lignes avec des sources de référence."
        )
    if lang == "ar":
        return (
            "لا توجد نتائج ويب متاحة. "
            "استخدم معرفتك كخبير سياحة مغربي. "
            "قدّم أفضل إجابة في 5-8 أسطر مع ذكر المصادر."
        )
    return (
        "No web results available. "
        "Use your Moroccan tourism expertise. "
        "Give your best answer in 5-8 lines with reference sources."
    )


def _error_message(lang: str) -> str:
    if lang == "fr":
        return "⚠️ Impossible d'obtenir une réponse. Veuillez reformuler votre question."
    if lang == "ar":
        return "⚠️ تعذر الحصول على إجابة. يرجى إعادة صياغة سؤالك."
    return "⚠️ Could not generate a response. Please rephrase your question."


# ══════════════════════════════════════════════════════════════════════════════
# Researcher Agent
# ══════════════════════════════════════════════════════════════════════════════

class ResearcherAgent(BaseAgent):
    """
    Tourism research agent backed by Azure OpenAI web_search.

    Design Philosophy
    -----------------
    No hardcoded word lists. The LLM handles all NLU:
        - Follow-up resolution  → LLM sees conversation history
        - Query reformulation   → LLM strips filler, enriches intelligently
        - Language nuance       → handles typos, mixed languages, darija

    Key performance design: reformulation runs IN PARALLEL with web search
    client initialisation. If reformulation finishes within the timeout
    window, the enriched query is used. If it doesn't, the original message
    is used — zero latency penalty either way.

    Fallback Chain
    --------------
    1. Azure web_search  (primary)
    2. Direct LLM        (minimal prompt + history)
    3. Knowledge-only    (LLM expertise + history)
    4. Raw context dump  (only when RAG is enabled)

    Inherits from BaseAgent
    -----------------------
    - self.client          : shared AzureOpenAI client
    - self._lock           : thread-safe lock
    - self.conversation_history
    - _call_llm() / _append_exchange() / _trim_history()
    - reset_conversation() / get_conversation_length()
    """

    def __init__(self) -> None:
        super().__init__(
            system_prompt=SYSTEM_PROMPTS["researcher"],
            agent_name="Chercheur Tourisme STATOUR",
            temperature=RESEARCHER_TEMPERATURE,
            max_tokens=RESEARCHER_MAX_COMPLETION_TOKENS,
        )

        # ── RAG (disabled by default) ──────────────────────────────────────
        self.rag: Optional[object] = None
        self._rag_available:  bool = False
        self._rag_initialized: bool = not _RAG_ENABLED  # skip lazy-init when disabled

        # ── Azure web_search client ────────────────────────────────────────
        self.web_client: Optional[OpenAI] = None
        self._search_available:   bool = False
        self._search_initialized: bool = False

        self._init_lock = threading.Lock()

        logger.info(
            "%s initialised — RAG=%s | Web=lazy",
            self.agent_name,
            "enabled" if _RAG_ENABLED else "DISABLED",
        )

    # ──────────────────────────────────────────────────────────────────────
    # Lazy Initialisation
    # ──────────────────────────────────────────────────────────────────────

    def _ensure_rag_ready(self) -> bool:
        """Lazily initialise the RAG stack. Returns False when disabled."""
        if not _RAG_ENABLED:
            return False

        if self._rag_initialized:
            return self._rag_available

        with self._init_lock:
            if self._rag_initialized:
                return self._rag_available

            logger.info("Initialising RAG knowledge base…")
            try:
                from tools.rag_tools import RAGManager  # type: ignore
                self.rag = RAGManager()
                self._ensure_vectorstore()
                self._rag_available = True
                logger.info("RAG knowledge base ready.")
            except Exception as exc:
                logger.error("RAG initialisation failed: %s", exc)
                self.rag = None
                self._rag_available = False
            finally:
                self._rag_initialized = True

        return self._rag_available

    def _ensure_search_ready(self) -> bool:
        """Lazily initialise the Azure OpenAI web_search client."""
        if self._search_initialized:
            return self._search_available

        with self._init_lock:
            if self._search_initialized:
                return self._search_available

            logger.info("Initialising Azure OpenAI web_search client…")
            try:
                if not all([
                    AZURE_OPENAI_API_KEY,
                    AZURE_OPENAI_ENDPOINT,
                    AZURE_OPENAI_WEBSEARCH_DEPLOYMENT,
                ]):
                    raise ValueError(
                        "AZURE_OPENAI_API_KEY, AZURE_OPENAI_ENDPOINT, and "
                        "AZURE_OPENAI_WEBSEARCH_DEPLOYMENT must all be set."
                    )
                base_url = f"{AZURE_OPENAI_ENDPOINT.rstrip('/')}/openai/v1/"
                self.web_client = OpenAI(
                    api_key=AZURE_OPENAI_API_KEY,
                    base_url=base_url,
                )
                self._search_available = True
                logger.info("Azure web_search client ready.")
            except Exception as exc:
                logger.error("Web search initialisation failed: %s", exc)
                self.web_client = None
                self._search_available = False
            finally:
                self._search_initialized = True

        return self._search_available

    # ──────────────────────────────────────────────────────────────────────
    # Vectorstore Bootstrap  (RAG-enabled path only)
    # ──────────────────────────────────────────────────────────────────────

    def _ensure_vectorstore(self) -> None:
        """Build or rebuild the ChromaDB vectorstore when needed."""
        if not _RAG_ENABLED or not self.rag:
            return

        try:
            stats         = self.rag.get_stats()  # type: ignore[union-attr]
            needs_rebuild = stats["total_chunks"] == 0

            if not needs_rebuild:
                vs_db = os.path.join(
                    stats.get("vectorstore_path", ""), "chroma.sqlite3"
                )
                if os.path.exists(vs_db):
                    vs_mtime = os.path.getmtime(vs_db)
                    doc_dir  = os.path.join(
                        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "knowledge_base", "documents",
                    )
                    md_files = _glob.glob(os.path.join(doc_dir, "*.md"))
                    if any(os.path.getmtime(f) > vs_mtime for f in md_files):
                        logger.info("Documents updated — rebuilding vectorstore.")
                        needs_rebuild = True

            if needs_rebuild:
                logger.info("Building vectorstore…")
                result = self.rag.build_vectorstore(force_rebuild=True)  # type: ignore[union-attr]
                logger.info("Vectorstore build complete: %s", result.get("message", "done"))
            else:
                logger.info("Vectorstore loaded: %d chunks.", stats["total_chunks"])

        except Exception as exc:
            logger.error("Vectorstore bootstrap failed: %s", exc)

    # ──────────────────────────────────────────────────────────────────────
    # Fast LLM Call  (reformulation only)
    # ──────────────────────────────────────────────────────────────────────

    def _call_llm_fast(
        self,
        messages: List[Dict[str, str]],
        max_tokens: int = _REFORMULATION_MAX_TOKENS,
    ) -> Optional[str]:
        """
        Low-latency LLM call for single-line outputs.

        - temperature=0  → deterministic, no sampling overhead
        - max_tokens=60  → stops after ~10 words
        - raises on error so the calling thread captures it cleanly

        Used exclusively by _reformulate_query_async().
        """
        try:
            from config.settings import MODEL_IS_REASONING  # type: ignore

            kwargs: Dict = {
                "model":                 AZURE_OPENAI_DEPLOYMENT,
                "messages":              messages,
                "max_completion_tokens": max_tokens,
            }
            if not MODEL_IS_REASONING:
                kwargs["temperature"] = 0.0

            response = self.client.chat.completions.create(**kwargs)  # type: ignore[union-attr]
            if response.choices and response.choices[0].message.content:
                return response.choices[0].message.content.strip()
            return None
        except Exception:
            raise

    # ──────────────────────────────────────────────────────────────────────
    # Parallel Query Reformulation
    # ──────────────────────────────────────────────────────────────────────

    def _start_reformulation_async(
        self,
        user_message: str,
        conv_context: str,
    ) -> threading.Thread:
        """
        Start the LLM reformulation in a background daemon thread.

        Returns the thread object. The caller uses result_holder[0] to
        read the output after joining with a timeout.

        This method intentionally does NOT join the thread — it just
        starts it. The caller decides how long to wait.

        Args:
            user_message: Sanitised user input.
            conv_context: Pre-built conversation context string.

        Returns:
            (thread, result_holder, error_holder) tuple.
        """
        result_holder: List[Optional[str]]       = [None]
        error_holder:  List[Optional[Exception]] = [None]

        prompt = (
            f"Conversation history:\n{conv_context}\n\n"
            f"Current message: {user_message}\n\n"
            "Optimized search query:"
            if conv_context else
            f"Message: {user_message}\n\nOptimized search query:"
        )

        def _run() -> None:
            try:
                result_holder[0] = self._call_llm_fast(
                    messages=[
                        {"role": "system", "content": _QUERY_REFORMULATION_SYSTEM},
                        {"role": "user",   "content": prompt},
                    ],
                    max_tokens=_REFORMULATION_MAX_TOKENS,
                )
            except Exception as exc:
                error_holder[0] = exc

        thread = threading.Thread(target=_run, daemon=True, name="reformulation")
        thread.start()
        return thread, result_holder, error_holder

    def _resolve_reformulation(
        self,
        thread: threading.Thread,
        result_holder: List[Optional[str]],
        error_holder: List[Optional[Exception]],
        user_message: str,
        elapsed_ms: float = 0.0,
    ) -> str:
        """
        Wait for the reformulation thread (respecting remaining timeout budget)
        and return the best available query.

        If the thread already finished (it ran in parallel while the web
        search client was being initialised), this returns instantly.

        Args:
            thread:        The reformulation daemon thread.
            result_holder: Mutable list holding the LLM result.
            error_holder:  Mutable list holding any exception.
            user_message:  Original sanitised message (fallback).
            elapsed_ms:    Milliseconds already spent on parallel work.

        Returns:
            Reformulated query or original message.
        """
        # Calculate remaining budget
        remaining = max(
            0.1,
            _REFORMULATION_TIMEOUT_SECONDS - (elapsed_ms / 1000.0),
        )

        if thread.is_alive():
            thread.join(timeout=remaining)

        if thread.is_alive():
            logger.warning(
                "Reformulation timed out (budget=%.1fs) — using original: '%s'",
                _REFORMULATION_TIMEOUT_SECONDS,
                user_message[:50],
            )
            return user_message

        if error_holder[0]:
            logger.warning(
                "Reformulation error (%s) — using original: '%s'",
                error_holder[0],
                user_message[:50],
            )
            return user_message

        raw = result_holder[0]
        if raw:
            first_line = raw.strip().split("\n")[0].strip()
            if first_line and len(first_line) > 2:
                logger.debug(
                    "Query reformulated: '%s' → '%s'",
                    user_message[:50],
                    first_line[:80],
                )
                return first_line

        logger.debug(
            "Reformulation empty — using original: '%s'", user_message[:50]
        )
        return user_message

    # ──────────────────────────────────────────────────────────────────────
    # Conversation Context Extraction
    # ──────────────────────────────────────────────────────────────────────

    def _get_conversation_context(self, max_turns: int = _HISTORY_TURNS) -> str:
        """
        Return the last *max_turns* conversation turns as a readable block.

        Args:
            max_turns: Number of user/assistant pairs to include.

        Returns:
            Formatted history string, or "" when history is too short.
        """
        if not self.conversation_history:
            return ""

        recent = self.conversation_history[-(max_turns * 2):]
        if len(recent) < 2:
            return ""

        lines: List[str] = []
        for entry in recent:
            role    = "Utilisateur" if entry["role"] == "user" else "Assistant"
            content = entry["content"][:300].strip()
            if len(entry["content"]) > 300:
                content += "…"
            lines.append(f"{role}: {content}")

        return "\n".join(lines)

    # ──────────────────────────────────────────────────────────────────────
    # RAG Context Gathering  (silent no-op when disabled)
    # ──────────────────────────────────────────────────────────────────────

    def _gather_context(self, search_query: str) -> str:
        """
        Retrieve relevant chunks from ChromaDB.
        Returns "" immediately when _RAG_ENABLED is False.
        """
        if not _RAG_ENABLED:
            return ""

        cached = shared_cache.get(search_query, source=_CACHE_SOURCE_CONTEXT)
        if cached is not None:
            logger.debug("Context cache hit for: '%s'", search_query[:50])
            return cached

        context_parts: List[str] = []

        if self._ensure_rag_ready() and self.rag:
            try:
                rag_results = self.rag.search(  # type: ignore[union-attr]
                    search_query, n_results=RAG_RESULTS_COUNT
                )
                if rag_results:
                    rag_text = "\n".join(
                        f"- [APF — base interne STATOUR]: "
                        f"{r.get('content', '')[:_SNIPPET_LENGTH]}"
                        for r in rag_results
                    )
                    context_parts.append(
                        "DOCS (base interne — table APF, "
                        f"statistiques d'arrivées Maroc):\n{rag_text}"
                    )
                    logger.debug(
                        "RAG: %d result(s) for '%s'.",
                        len(rag_results), search_query[:50],
                    )
            except Exception as exc:
                logger.warning("RAG search error: %s", exc)

        if context_parts:
            combined = "\n\n".join(context_parts)[:MAX_CONTEXT_CHARS]
            shared_cache.set(search_query, combined, source=_CACHE_SOURCE_CONTEXT)
            return combined

        logger.info("No RAG results for: '%s'.", search_query[:50])
        return ""

    # ──────────────────────────────────────────────────────────────────────
    # Prompt Construction
    # ──────────────────────────────────────────────────────────────────────

    def _build_user_prompt(
        self,
        user_message: str,
        context: str,
        lang: str,
    ) -> str:
        """
        Construct the prompt for web_search / LLM call.

        Strategy
        --------
        RAG disabled + history  → question + conversation history block
        RAG disabled, no history→ clean question only
        RAG enabled  + context  → question + APF docs + synthesis hint
        RAG enabled, no context → question + fallback instruction
        """
        if not _RAG_ENABLED:
            conv_context = self._get_conversation_context()
            if conv_context:
                return (
                    f"HISTORIQUE DE CONVERSATION:\n{conv_context}\n\n"
                    f"NOUVELLE QUESTION: {user_message}\n\n"
                    "Réponds à la nouvelle question en tenant compte du contexte "
                    "de la conversation ci-dessus. "
                    "Utilise web_search pour obtenir des données récentes si nécessaire. "
                    "Réponds dans la langue de l'utilisateur."
                )
            return f"QUESTION: {user_message}"

        if context:
            return (
                f"QUESTION: {user_message}\n\n"
                f"CONTEXTE INTERNE APF:\n{context}\n\n"
                f"{_synth_instruction(lang)}"
            )
        return (
            f"QUESTION: {user_message}\n\n"
            f"{_no_results_instruction(lang)}"
        )

    # ──────────────────────────────────────────────────────────────────────
    # Azure web_search Execution
    # ──────────────────────────────────────────────────────────────────────

    def _format_response_text(self, response: object) -> str:
        """Extract text and up to 5 de-duplicated web citations."""
        text    = (getattr(response, "output_text", "") or "").strip()
        sources: List[tuple] = []

        try:
            payload = response.model_dump()  # type: ignore[union-attr]
            for item in payload.get("output", []):
                if item.get("type") != "message":
                    continue
                for block in item.get("content", []):
                    for ann in block.get("annotations", []):
                        if ann.get("type") != "url_citation":
                            continue
                        url   = ann.get("url", "")
                        title = ann.get("title") or url
                        if url:
                            sources.append((title, url))
        except Exception as exc:
            logger.debug("Could not extract web citations: %s", exc)

        seen:   set         = set()
        unique: List[tuple] = []
        for title, url in sources:
            if url not in seen:
                seen.add(url)
                unique.append((title, url))

        if unique:
            text += "\n\nSources:\n" + "\n".join(
                f"- [{title}]({url})" for title, url in unique[:5]
            )
        return text.strip()

    def _call_azure_web_search(self, prompt: str) -> Optional[str]:
        """Call Azure OpenAI Responses API with web_search tool."""
        if not self._ensure_search_ready() or not self.web_client:
            return None
        try:
            response = self.web_client.responses.create(
                model=AZURE_OPENAI_WEBSEARCH_DEPLOYMENT,
                tools=[{"type": "web_search"}],
                instructions=_WEBSEARCH_SYSTEM,
                input=prompt,
            )
            result = self._format_response_text(response)
            return result if result else None
        except Exception as exc:
            logger.warning("Azure web_search call failed: %s", exc)
            return None

    # ──────────────────────────────────────────────────────────────────────
    # History-Aware LLM Message Builder
    # ──────────────────────────────────────────────────────────────────────

    def _build_llm_messages(
        self,
        system_content: str,
        user_content: str,
        include_history: bool = True,
    ) -> List[Dict[str, str]]:
        """Build messages list for fallback LLM calls with history injection."""
        messages: List[Dict[str, str]] = [
            {"role": "system", "content": system_content}
        ]
        if include_history and self.conversation_history:
            recent = self.conversation_history[-(_HISTORY_TURNS * 2):]
            messages.extend(recent)
        messages.append({"role": "user", "content": user_content})
        return messages

    # ──────────────────────────────────────────────────────────────────────
    # Core Chat Logic
    # ──────────────────────────────────────────────────────────────────────

    def chat(self, user_message: str) -> str:
        """
        Process a user message and return a response. Thread-safe.

        Never raises — always returns something.
        """
        with self._lock:
            return self._chat_internal(user_message)

    def _chat_internal(self, user_message: str) -> str:
        """
        Internal chat logic. Must be called with self._lock held.

        Parallel pipeline
        -----------------
        t=0ms  : sanitise + detect language
        t=0ms  : START reformulation thread (async, daemon)
        t=0ms  : START web search client init (if not already ready)
                 ↑ these two run at the same time
        t=~Xms : reformulation finishes (typically 500ms-2s)
        t=~Xms : web search call starts with enriched query
                 (or original message if reformulation timed out)

        Net cost of reformulation = max(0, reformulation_time - init_time)
        In practice: near zero when client is already initialised.
        """
        import time
        self._trim_history()

        # ── Sanitise ──────────────────────────────────────────────────────
        sanitized = sanitize_input(user_message)
        if not sanitized:
            return "⚠️ Message invalide. Veuillez reformuler votre question."

        lang         = detect_language(sanitized)
        conv_context = self._get_conversation_context()

        # ── START reformulation thread immediately (parallel) ──────────────
        t_start    = time.monotonic()
        ref_thread, result_holder, error_holder = self._start_reformulation_async(
            sanitized, conv_context
        )

        # ── While reformulation runs: prepare web search client ────────────
        # _ensure_search_ready() acquires _init_lock internally — safe to call
        # here because it does NOT need self._lock.
        self._ensure_search_ready()

        # ── Also gather RAG context in parallel window ─────────────────────
        # For now RAG is disabled so this is instant; when re-enabled it will
        # also overlap with reformulation.
        context = self._gather_context(sanitized) if _RAG_ENABLED else ""

        # ── Resolve reformulation (use remaining timeout budget) ───────────
        elapsed_ms  = (time.monotonic() - t_start) * 1000
        search_query = self._resolve_reformulation(
            ref_thread, result_holder, error_holder,
            sanitized, elapsed_ms,
        )

        logger.debug(
            "Query ready in %.0fms: '%s' → '%s'",
            elapsed_ms, sanitized[:40], search_query[:60],
        )

        # ── Build prompt ───────────────────────────────────────────────────
        user_prompt = self._build_user_prompt(sanitized, context, lang)

        # ── Attempt 1: Azure web_search ───────────────────────────────────
        result = self._call_azure_web_search(user_prompt)
        if result:
            self._append_exchange(sanitized, result)
            logger.debug("Attempt 1 (web_search) succeeded — %d chars.", len(result))
            return result

        logger.warning("Attempt 1 (web_search) empty → Attempt 2 (minimal LLM)…")

        # ── Attempt 2: Minimal LLM + history ─────────────────────────────
        result = self._call_llm(
            messages=self._build_llm_messages(
                system_content=_MINIMAL_SYSTEM,
                user_content=user_prompt,
            )
        )
        if result:
            self._append_exchange(sanitized, result)
            logger.debug("Attempt 2 (minimal LLM) succeeded — %d chars.", len(result))
            return result

        logger.warning("Attempt 2 (minimal LLM) empty → Attempt 3 (knowledge-only)…")

        # ── Attempt 3: Knowledge-only LLM + history ───────────────────────
        knowledge_prompt = f"{sanitized}\n{_synth_instruction(lang)}"
        result = self._call_llm(
            messages=self._build_llm_messages(
                system_content=_KNOWLEDGE_SYSTEM,
                user_content=knowledge_prompt,
            )
        )
        if result:
            self._append_exchange(sanitized, result)
            logger.debug("Attempt 3 (knowledge-only) succeeded — %d chars.", len(result))
            return result

        logger.warning("Attempt 3 (knowledge-only) empty → last resort…")

        # ── Last resort: raw RAG context dump ─────────────────────────────
        if context:
            fallback = (
                f"📋 Résultats de recherche pour : {sanitized}\n\n"
                f"{context[:1500]}"
            )
            self._append_exchange(sanitized, fallback)
            logger.info("Returning raw RAG context as last-resort fallback.")
            return fallback

        logger.error("All response attempts failed for: '%s'", sanitized[:80])
        return _error_message(lang)

    # ──────────────────────────────────────────────────────────────────────
    # Streaming Chat
    # ──────────────────────────────────────────────────────────────────────

    def stream_chat(
        self, user_message: str
    ) -> Generator[Dict[str, str], None, None]:
        """
        Stream researcher responses as event dicts.

        Yields
        ------
        {"type": "token", "text": <str>}  — full response payload
        {"type": "done"}                  — signals completion
        {"type": "error", "text": <str>}  — signals failure
        """
        import time

        with self._lock:
            self._trim_history()

            sanitized = sanitize_input(user_message)
            if not sanitized:
                yield {
                    "type": "error",
                    "text": "⚠️ Message invalide. Veuillez reformuler votre question.",
                }
                return

            lang         = detect_language(sanitized)
            conv_context = self._get_conversation_context()

            # Start reformulation in parallel
            t_start = time.monotonic()
            ref_thread, result_holder, error_holder = self._start_reformulation_async(
                sanitized, conv_context
            )

            # Prepare client + RAG while reformulation runs
            self._ensure_search_ready()
            context = self._gather_context(sanitized) if _RAG_ENABLED else ""

            # Resolve with remaining budget
            elapsed_ms   = (time.monotonic() - t_start) * 1000
            search_query = self._resolve_reformulation(
                ref_thread, result_holder, error_holder,
                sanitized, elapsed_ms,
            )

            user_prompt = self._build_user_prompt(sanitized, context, lang)

            # Attempt 1: Azure web_search
            result = self._call_azure_web_search(user_prompt)
            if result:
                self._append_exchange(sanitized, result)
                yield {"type": "token", "text": result}
                yield {"type": "done"}
                return

            # Attempt 2: Minimal LLM + history
            result = self._call_llm(
                messages=self._build_llm_messages(
                    system_content=_MINIMAL_SYSTEM,
                    user_content=user_prompt,
                )
            )
            if result:
                self._append_exchange(sanitized, result)
                yield {"type": "token", "text": result}
                yield {"type": "done"}
                return

            # Attempt 3: Knowledge-only + history
            knowledge_prompt = f"{sanitized}\n{_synth_instruction(lang)}"
            result = self._call_llm(
                messages=self._build_llm_messages(
                    system_content=_KNOWLEDGE_SYSTEM,
                    user_content=knowledge_prompt,
                )
            )
            if result:
                self._append_exchange(sanitized, result)
                yield {"type": "token", "text": result}
                yield {"type": "done"}
                return

            # Last resort
            if context:
                fallback = (
                    f"📋 Résultats de recherche pour : {sanitized}\n\n"
                    f"{context[:1500]}"
                )
                self._append_exchange(sanitized, fallback)
                yield {"type": "token", "text": fallback}
                yield {"type": "done"}
                return

            logger.error("All streaming attempts failed for: '%s'", sanitized[:80])
            yield {"type": "error", "text": _error_message(lang)}

    # ──────────────────────────────────────────────────────────────────────
    # Direct Search Methods  (CLI / orchestrator utilities)
    # ──────────────────────────────────────────────────────────────────────

    def search_knowledge(self, query: str) -> str:
        """Query the RAG knowledge base directly."""
        if not _RAG_ENABLED:
            return (
                "⚠️ La base de connaissances RAG est désactivée. "
                "Définir _RAG_ENABLED = True pour la réactiver."
            )
        if not self._ensure_rag_ready() or not self.rag:
            return "❌ Base de connaissances non disponible."
        return self.rag.search_formatted(query, n_results=5)  # type: ignore[union-attr]

    def search_web(self, query: str) -> str:
        """Perform a direct web search outside the normal chat pipeline."""
        if not self._ensure_search_ready() or not self.web_client:
            return "❌ Recherche web non disponible."
        prompt = (
            f"QUESTION: {query}\n\n"
            "Réponds brièvement et cite toutes les sources web utilisées."
        )
        return self._call_azure_web_search(prompt) or "❌ Recherche web non disponible."

    # ──────────────────────────────────────────────────────────────────────
    # Status
    # ──────────────────────────────────────────────────────────────────────

    def get_status(self) -> Dict[str, object]:
        """Return a status snapshot of the agent and its sub-systems."""
        rag_stats: Dict = {}
        if _RAG_ENABLED and self._rag_initialized and self._rag_available and self.rag:
            try:
                rag_stats = self.rag.get_stats()  # type: ignore[union-attr]
            except Exception:
                pass

        return {
            "agent":               self.agent_name,
            "rag_enabled":         _RAG_ENABLED,
            "rag_available":       self._rag_available,
            "search_available":    self._search_available,
            "rag_initialized":     self._rag_initialized,
            "search_initialized":  self._search_initialized,
            "rag_chunks":          rag_stats.get("total_chunks", 0),
            "conversation_length": self.get_conversation_length(),
        }


# ══════════════════════════════════════════════════════════════════════════════
# CLI Entry Point
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    """Interactive CLI for smoke-testing the Researcher Agent standalone."""
    try:
        from config.settings import validate_config  # type: ignore
        validate_config(require_tavily=False)
    except Exception as exc:
        print(f"❌ Configuration error: {exc}")
        return

    print("=" * 62)
    print("🔍  STATOUR — Chercheur Tourisme")
    print("    Ministère du Tourisme du Maroc")
    if not _RAG_ENABLED:
        print("    ⚠️  RAG disabled — web search + conversation history mode")
    print("=" * 62)
    print()
    print("Commands:")
    print("  /reset          — clear conversation history")
    print("  /rag  <query>   — search knowledge base directly")
    print("  /web  <query>   — web search directly")
    print("  /stats          — cache & history stats")
    print("  /status         — agent status")
    print("  /quit           — exit")
    print("=" * 62)
    print()

    agent = ResearcherAgent()

    while True:
        try:
            user_input = input("👤 Vous: ").strip()
            if not user_input:
                continue

            cmd = user_input.lower()

            if cmd == "/quit":
                print("\n👋 Au revoir !")
                break

            if cmd == "/reset":
                print(f"\n{agent.reset_conversation()}\n")
                continue

            if cmd == "/stats":
                if _RAG_ENABLED and agent._rag_available and agent.rag:
                    print(f"\n📚 RAG    : {agent.rag.get_stats()}")
                else:
                    print("\n📚 RAG    : désactivé")
                print(f"📊 History: {agent.get_history_stats()}")
                print(f"🗄️  Cache  : {shared_cache.stats()}\n")
                continue

            if cmd == "/status":
                status = agent.get_status()
                print("\n📋 Status :")
                for key, value in status.items():
                    print(f"   {key:<22}: {value}")
                print()
                continue

            if cmd.startswith("/rag "):
                query = user_input[5:].strip()
                print(
                    f"\n{agent.search_knowledge(query) if query else '⚠️  Usage: /rag <query>'}\n"
                )
                continue

            if cmd.startswith("/web "):
                query = user_input[5:].strip()
                print(
                    f"\n{agent.search_web(query) if query else '⚠️  Usage: /web <query>'}\n"
                )
                continue

            print("\n⏳ Recherche en cours…")
            response = agent.chat(user_input)
            print(f"\n🔍 {agent.agent_name}:\n{response}\n")

        except KeyboardInterrupt:
            print("\n\n👋 Au revoir !")
            break
        except Exception as exc:
            print(f"\n❌ Erreur inattendue : {exc}\n")
            logger.error("CLI error: %s", exc, exc_info=True)


if __name__ == "__main__":
    main()