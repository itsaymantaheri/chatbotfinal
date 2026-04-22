"""
utils/context_memory.py
========================
Semantic conversation memory for the STATOUR Orchestrator.

Every conversation turn (user message + agent response) is stored as a
ContextEntry and embedded into a float vector via Azure OpenAI embeddings.

When the classifier needs context for a new message, the query itself is
also embedded, and past turns are retrieved by cosine similarity — not by
matching keywords.

This means the system truly remembers:
  "combien de touristes?" matches a past turn about "arrivées visiteurs" ✅
  "compare with what we said earlier" finds the relevant turn            ✅
  "et pour la france?" finds turns mentioning France                     ✅
  "same chart but for 2022" finds the previous chart turn                ✅

Memory layout
-------------
  _entries (list, max 200)
      All turns, newest last. Full text + embedding vector.

  cold (str)
      LLM-generated summary of oldest turns, updated in the background
      every SUMMARIZE_EVERY user turns. Never blocks routing.

Retrieval strategy
------------------
  RECENT   : last RECENT_WINDOW entries — always included (recent = relevant)
  SEMANTIC : top SEMANTIC_TOP_K from older history — cosine similarity
  MERGED   : deduplicated, sorted chronologically

Embedding strategy
------------------
  ADD   : embedding computed async (fire-and-forget daemon thread)
          → storing a turn never blocks the caller
  QUERY : embedding computed sync at retrieval time (~50 ms)
          → one API call per classify() call
  FALLBACK: if embedding service is unavailable or not yet computed,
            falls back to most-recent entries gracefully

Thread safety
-------------
  self._lock         — protects self._entries, self._agent_stack
  self._summary_lock — protects cold summary writes (summary thread only)
  entry.embedding    — written by embed thread, read by retrieval;
                       CPython GIL makes single-field writes safe here.
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple


# ══════════════════════════════════════════════════════════════════════════════
# Configuration
# ══════════════════════════════════════════════════════════════════════════════

MAX_ENTRIES       = 200   # hard cap — oldest entries dropped when exceeded
RECENT_WINDOW     =  10   # last N entries always included in classifier context
SEMANTIC_TOP_K    =   5   # older entries retrieved by cosine similarity
SUMMARIZE_EVERY   =  12   # trigger cold-compression every N user turns
COLD_MAX_WORDS    = 220   # word budget for LLM cold summary
AGENT_STACK_DEPTH =   6   # depth of agent history stack


# ══════════════════════════════════════════════════════════════════════════════
# Cosine Similarity — Pure Python, No Dependencies
# ══════════════════════════════════════════════════════════════════════════════

def _cosine_sim(a: List[float], b: List[float]) -> float:
    """
    Cosine similarity between two equal-length float vectors.
    Returns 0.0 when either vector is zero-length.
    No numpy required.
    """
    dot = sum(x * y for x, y in zip(a, b))
    na  = math.sqrt(sum(x * x for x in a))
    nb  = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


# ══════════════════════════════════════════════════════════════════════════════
# ContextEntry — One Conversation Turn
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class ContextEntry:
    """
    A single conversation turn with its embedding vector.

    Fields
    ------
    role       : 'user' or agent key ('analytics' / 'researcher' / 'normal')
    text       : full original text (never truncated in storage)
    agent      : agent key when role != 'user', else None
    msg_id     : global monotonic counter — used for chronological ordering
    timestamp  : unix epoch — for time-based diagnostics
    embedding  : float vector, set asynchronously after insertion.
                 None until the background embed thread finishes.
    is_chart   : True if this turn involved a chart request or generation
    is_error   : True if the response contained an error marker
    """
    role:      str
    text:      str
    agent:     Optional[str]
    msg_id:    int
    timestamp: float                  = field(default_factory=time.time)
    embedding: Optional[List[float]]  = None
    is_chart:  bool                   = False
    is_error:  bool                   = False

    # ── Text truncations for context blocks ───────────────────────────────

    @property
    def short(self) -> str:
        """200-char version — used in classifier context prompt."""
        return (self.text[:200] + "…") if len(self.text) > 200 else self.text

    @property
    def medium(self) -> str:
        """650-char version — used in cross-agent injection."""
        return (self.text[:650] + "…") if len(self.text) > 650 else self.text

    @property
    def label(self) -> str:
        """Display label: USER / ANALYTICS / RESEARCHER / NORMAL."""
        if self.role == "user":
            return "USER"
        return (self.agent or self.role).upper()


# ══════════════════════════════════════════════════════════════════════════════
# ConversationMemory
# ══════════════════════════════════════════════════════════════════════════════

class ConversationMemory:
    """
    Semantic conversation memory for the STATOUR Orchestrator.

    Usage (inside Orchestrator.__init__)
    -------------------------------------
        def _embed_fn(texts):
            r = client.embeddings.create(
                model=EMBEDDING_DEPLOYMENT, input=texts
            )
            return [item.embedding for item in r.data]

        def _llm_fn(messages):
            r = client.chat.completions.create(
                model=AZURE_OPENAI_DEPLOYMENT,
                messages=messages,
                max_completion_tokens=250,
            )
            return r.choices[0].message.content or ""

        self.memory = ConversationMemory(
            embed_fn=_embed_fn,
            llm_fn=_llm_fn,
        )

    Typical call flow per user message
    ------------------------------------
        # 1. Build context BEFORE classify (embeds query synchronously)
        ctx = self.memory.build_classifier_context(user_message)

        # 2. After agent responds — store both turns (embeds responses async)
        self.memory.add("user",    user_message)
        self.memory.add(agent_key, response,    agent=agent_key)

        # 3. Cross-agent injection — finds relevant past turns semantically
        ctx = self.memory.build_cross_agent_context("analytics", user_message)
    """

    def __init__(
        self,
        embed_fn: Callable[[List[str]], List[List[float]]],
        llm_fn:   Callable[[List[Dict]], str],
    ) -> None:
        """
        Parameters
        ----------
        embed_fn
            Callable(texts: List[str]) -> List[List[float]]
            Takes a batch of strings, returns one embedding vector per string.
            Should use Azure OpenAI embeddings (text-embedding-3-small or similar).

        llm_fn
            Callable(messages: List[Dict]) -> str
            OpenAI-style messages list -> response string.
            Used only for background cold-summary compression.
        """
        self._embed_fn = embed_fn
        self._llm_fn   = llm_fn

        # ── Primary storage ────────────────────────────────────────────────
        self._entries: List[ContextEntry] = []
        self._lock    = threading.Lock()

        # ── Cold summary (LLM-compressed old turns) ────────────────────────
        self.cold             = ""
        self._summary_lock    = threading.Lock()
        self._summary_thread: Optional[threading.Thread] = None

        # ── Agent history stack ────────────────────────────────────────────
        # Full stack — richer than a single last_agent value
        self._agent_stack: deque[str] = deque(maxlen=AGENT_STACK_DEPTH)

        # ── Counters ───────────────────────────────────────────────────────
        self._msg_id:          int = 0
        self._user_turn_count: int = 0
        self._last_summarized: int = 0

    # ──────────────────────────────────────────────────────────────────────
    # Properties — drop-in replacements for orchestrator.last_agent
    # ──────────────────────────────────────────────────────────────────────

    @property
    def last_agent(self) -> Optional[str]:
        """Most recent agent key. Replaces orchestrator.last_agent."""
        return self._agent_stack[-1] if self._agent_stack else None

    @property
    def prev_agent(self) -> Optional[str]:
        """Second-to-last agent — useful for detecting agent switches."""
        return self._agent_stack[-2] if len(self._agent_stack) >= 2 else None

    @property
    def agent_flow(self) -> str:
        """
        Human-readable agent chain.
        Example: 'analytics -> researcher -> analytics'
        """
        return " -> ".join(self._agent_stack) if self._agent_stack else "—"

    @property
    def total_entries(self) -> int:
        """Total number of stored entries."""
        with self._lock:
            return len(self._entries)

    # ──────────────────────────────────────────────────────────────────────
    # Core API
    # ──────────────────────────────────────────────────────────────────────

    def add(
        self,
        role:  str,
        text:  str,
        agent: Optional[str] = None,
    ) -> ContextEntry:
        """
        Store one conversation turn.

        Steps
        -----
        1. Build ContextEntry with metadata
        2. Append to _entries (thread-safe)
        3. Trim to MAX_ENTRIES if needed
        4. Launch background embedding thread (non-blocking)
        5. Maybe trigger background cold-compression (non-blocking)

        Parameters
        ----------
        role  : 'user' or the agent key
        text  : full message or response text
        agent : agent key (same as role for agent turns, None for user turns)

        Returns
        -------
        The ContextEntry that was stored.
        """
        self._msg_id += 1
        if role == "user":
            self._user_turn_count += 1

        entry = self._build_entry(role, text, agent)

        with self._lock:
            self._entries.append(entry)
            # Hard cap — silently drop oldest entries
            if len(self._entries) > MAX_ENTRIES:
                self._entries = self._entries[-MAX_ENTRIES:]
            if agent:
                self._agent_stack.append(agent)

        # Non-blocking: embed in background daemon thread
        self._embed_async(entry)

        # Maybe compress old entries into cold summary (also background)
        if (
            role == "user"
            and self._user_turn_count - self._last_summarized >= SUMMARIZE_EVERY
        ):
            self._last_summarized = self._user_turn_count
            self._trigger_async_summary()

        return entry

    def build_classifier_context(self, current_query: str) -> str:
        """
        Assemble the context block injected into the LLM classifier prompt.

        Output structure
        ----------------
        Résumé session: <cold summary of oldest turns>

        Flux agents: analytics -> researcher -> analytics

        Contexte pertinent (N tours sémantiquement liés):
          [ANALYTICS]: En 2023, la France est le premier pays…
          [USER]: Qu'est-ce que la Vision 2030?

        Échanges récents:
          USER: montre moi le top 5 des nationalités
          ANALYTICS: Voici le top 5… [chart généré]
          USER: et pour 2022?
          ANALYTICS: Pour 2022…

        Parameters
        ----------
        current_query
            The user's new message. Embedded synchronously here (~50ms)
            to find semantically relevant older turns.

        Returns
        -------
        Formatted string ready to replace {conversation_context} in the
        classifier system prompt.
        """
        with self._lock:
            all_entries = list(self._entries)

        if not all_entries:
            return "Premier message — pas d'historique."

        # Split: recent window (always shown) vs older (semantically filtered)
        recent_entries = all_entries[-RECENT_WINDOW:]
        older_entries  = all_entries[:-RECENT_WINDOW]
        recent_ids     = {e.msg_id for e in recent_entries}

        # Semantic retrieval from older history
        relevant = self._semantic_top_k(
            query=current_query,
            entries=older_entries,
            k=SEMANTIC_TOP_K,
        )
        # Remove any overlap with the recent window
        relevant = [e for e in relevant if e.msg_id not in recent_ids]

        # Assemble context block
        parts: List[str] = []

        if self.cold:
            parts.append(f"Résumé session: {self.cold}")

        if len(self._agent_stack) > 1:
            parts.append(f"Flux agents: {self.agent_flow}")

        if relevant:
            lines = [f"  [{e.label}]: {e.short}" for e in relevant]
            parts.append(
                f"Contexte pertinent ({len(relevant)} tours sémantiquement liés):\n"
                + "\n".join(lines)
            )

        if recent_entries:
            lines = [f"  {e.label}: {e.short}" for e in recent_entries]
            parts.append("Échanges récents:\n" + "\n".join(lines))

        return "\n\n".join(parts)

    def build_cross_agent_context(
        self,
        target_agent: str,
        query:        str,
        max_entries:  int = 3,
    ) -> Optional[str]:
        """
        Find the most semantically relevant past responses from the
        complementary agent, for injection when switching agents.

        Example
        -------
        User was talking to researcher, now asks analytics something:
          - Finds past researcher responses most similar to current query
          - Injects them so analytics has the external context it needs

        Parameters
        ----------
        target_agent : agent that WILL receive the injected context
        query        : current user message (used as similarity query)
        max_entries  : max number of past responses to include

        Returns
        -------
        Formatted string of relevant past responses joined by separators,
        or None if no relevant context found.
        """
        # We want past responses from the OTHER agent
        source_agent = "researcher" if target_agent == "analytics" else "analytics"

        with self._lock:
            candidates = [e for e in self._entries if e.agent == source_agent]

        if not candidates:
            return None

        # Semantic retrieval among source_agent's past responses only
        relevant = self._semantic_top_k(
            query=query,
            entries=candidates,
            k=max_entries,
        )

        # Graceful fallback: if embeddings not ready, use most recent response
        if not relevant:
            relevant = [candidates[-1]]

        return "\n\n---\n\n".join(e.medium for e in relevant)

    def get_recent_responses(self, agent: str, n: int = 1) -> List[str]:
        """
        Get the N most recent full-text responses from a specific agent.
        Used when full (non-truncated) text is needed.
        """
        with self._lock:
            results = [
                e.text
                for e in reversed(self._entries)
                if e.agent == agent
            ]
        return results[:n]

    def clear(self) -> None:
        """
        Full reset — clears all entries, agent stack, cold summary,
        and all counters. Call with orchestrator lock held.
        """
        with self._lock:
            self._entries.clear()
            self._agent_stack.clear()

        self.cold              = ""
        self._msg_id           = 0
        self._user_turn_count  = 0
        self._last_summarized  = 0

    def stats(self) -> Dict:
        """
        Return a snapshot of memory statistics.
        Used by the orchestrator /agents command.
        """
        with self._lock:
            total      = len(self._entries)
            embedded   = sum(1 for e in self._entries if e.embedding is not None)
            unembedded = total - embedded

        return {
            "total_entries":      total,
            "embedded":           embedded,
            "awaiting_embedding": unembedded,
            "embedding_coverage": f"{(embedded / total * 100):.0f}%" if total else "0%",
            "cold_summary_words": len(self.cold.split()) if self.cold else 0,
            "agent_flow":         self.agent_flow,
            "user_turns":         self._user_turn_count,
        }

    # ──────────────────────────────────────────────────────────────────────
    # Internal — Entry Building
    # ──────────────────────────────────────────────────────────────────────

    def _build_entry(
        self,
        role:  str,
        text:  str,
        agent: Optional[str],
    ) -> ContextEntry:
        """
        Build a ContextEntry with lightweight metadata detection.
        No keyword vocabulary — just simple marker detection for
        is_chart and is_error flags used in diagnostics.
        """
        t_lower = text.lower()

        is_chart = any(
            k in t_lower for k in (
                "chart", "graphe", "graphique", "courbe", "plot",
                "visualis", "histogram", "heatmap", "diagramme",
            )
        )
        is_error = (
            "❌" in text
            or any(
                m in t_lower for m in (
                    "erreur", "error", "failed", "échec",
                    "exception", "keyerror", "nameerror",
                    "syntaxerror", "traceback",
                )
            )
        )

        return ContextEntry(
            role=role,
            text=text,
            agent=agent,
            msg_id=self._msg_id,
            is_chart=is_chart,
            is_error=is_error,
        )

    # ──────────────────────────────────────────────────────────────────────
    # Internal — Semantic Retrieval
    # ──────────────────────────────────────────────────────────────────────

    def _semantic_top_k(
        self,
        query:   str,
        entries: List[ContextEntry],
        k:       int,
    ) -> List[ContextEntry]:
        """
        Return up to K entries most similar to query by cosine similarity.

        Algorithm
        ---------
        1. Embed the query synchronously (~50ms — one API call).
        2. Score every entry that already has an embedding vector.
        3. Sort by score descending, take top K.
        4. Fill remaining slots with the most recent un-embedded entries
           (they are new and very likely relevant).
        5. Return results sorted chronologically (by msg_id) for
           natural readability in the context block.

        Graceful degradation
        --------------------
        - Embedding service down  → return most recent K entries.
        - Entry not yet embedded  → fills remaining slot by recency.
        - k=0 or empty list       → return [].
        """
        if not entries or k <= 0:
            return []

        # Embed query synchronously — one API call, ~50ms
        query_emb = self._embed_sync(query)

        # Embedding service unavailable — fall back to recency
        if query_emb is None:
            return entries[-k:]

        embedded:   List[Tuple[float, ContextEntry]] = []
        unembedded: List[ContextEntry]               = []

        for e in entries:
            if e.embedding is not None:
                sim = _cosine_sim(query_emb, e.embedding)
                embedded.append((sim, e))
            else:
                unembedded.append(e)

        # Sort by similarity descending, take top K
        embedded.sort(key=lambda x: x[0], reverse=True)
        top = [e for _, e in embedded[:k]]

        # Fill remaining slots with recent un-embedded entries
        remaining = k - len(top)
        if remaining > 0 and unembedded:
            top.extend(unembedded[-remaining:])

        # Return in chronological order — more natural to read
        return sorted(top, key=lambda e: e.msg_id)

    # ──────────────────────────────────────────────────────────────────────
    # Internal — Embedding
    # ──────────────────────────────────────────────────────────────────────

    def _embed_sync(self, text: str) -> Optional[List[float]]:
        """
        Synchronous single-text embedding.
        Used only at retrieval time for the current query.

        Truncates input to 2000 chars to stay within token limits.
        Returns None on any failure — callers handle gracefully.
        """
        try:
            vectors = self._embed_fn([text[:2000]])
            if vectors:
                return vectors[0]
        except Exception:
            pass
        return None

    def _embed_async(self, entry: ContextEntry) -> None:
        """
        Embed a single entry in a fire-and-forget daemon thread.
        Writes the result to entry.embedding when done.

        Never raises — failures are silently swallowed.
        The entry stays with embedding=None and falls back to
        recency-based retrieval at next query time.
        """
        def _run() -> None:
            try:
                vectors = self._embed_fn([entry.text[:2000]])
                if vectors:
                    entry.embedding = vectors[0]
            except Exception:
                pass  # entry stays with embedding=None — safe

        thread = threading.Thread(target=_run, daemon=True)
        thread.start()

    # ──────────────────────────────────────────────────────────────────────
    # Internal — Background Cold Summary
    # ──────────────────────────────────────────────────────────────────────

    def _trigger_async_summary(self) -> None:
        """
        Launch a background thread to compress old entries into self.cold.

        What it does
        ------------
        1. Takes all entries EXCEPT the last RECENT_WINDOW.
        2. Formats them into a compact text block.
        3. Calls the LLM to produce a <= COLD_MAX_WORDS summary.
        4. Stores result in self.cold.
        5. Trims _entries to the last RECENT_WINDOW
           (old entries are now captured in self.cold).

        Safety
        ------
        - Only one summary thread runs at a time — skips if one is active.
        - All writes to self.cold and self._entries are lock-protected.
        - Never blocks the routing path.
        """
        # Skip if a previous thread is still running
        if self._summary_thread and self._summary_thread.is_alive():
            return

        # Snapshot entries to summarize
        with self._lock:
            if len(self._entries) <= RECENT_WINDOW:
                return  # nothing old enough to compress
            to_summarize = list(self._entries[:-RECENT_WINDOW])

        if not to_summarize:
            return

        cold_snapshot = self.cold  # capture current cold for context

        def _run() -> None:
            with self._summary_lock:
                try:
                    lines: List[str] = []
                    for e in to_summarize:
                        lines.append(f"{e.label}: {e.short}")

                    prior_note = (
                        f"\nRésumé précédent à enrichir: {cold_snapshot}"
                        if cold_snapshot else ""
                    )

                    prompt = (
                        f"Résume ces échanges en max 3 phrases "
                        f"({COLD_MAX_WORDS} mots max). "
                        f"Inclus impérativement: années/périodes consultées, "
                        f"métriques analysées (arrivées, MRE, TES, nuitées…), "
                        f"pays et régions mentionnés, agents utilisés, "
                        f"graphiques générés, questions clés posées."
                        f"{prior_note}\n\n"
                        f"Échanges:\n" + "\n---\n".join(lines) +
                        f"\n\nRésumé concis (max {COLD_MAX_WORDS} mots):"
                    )

                    result = self._llm_fn([{"role": "user", "content": prompt}])

                    if result and result.strip():
                        self.cold = result.strip()
                        # Trim entries — keep only the recent window
                        with self._lock:
                            self._entries = self._entries[-RECENT_WINDOW:]

                except Exception:
                    pass  # cold stays as-is — no crash, no block

        self._summary_thread = threading.Thread(target=_run, daemon=True)
        self._summary_thread.start()