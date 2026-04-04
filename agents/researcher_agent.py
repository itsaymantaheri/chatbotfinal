"""
STATOUR Researcher Agent
==========================
Combines RAG (local knowledge base) + Tavily (web search)
to answer tourism research questions.

Usage:
    python agents/researcher_agent.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from openai import AzureOpenAI
from config.settings import (
    AZURE_OPENAI_API_KEY,
    AZURE_OPENAI_ENDPOINT,
    AZURE_OPENAI_API_VERSION,
    AZURE_OPENAI_DEPLOYMENT,
    SYSTEM_PROMPTS,
    AGENT_TEMPERATURE,
    AGENT_MAX_COMPLETION_TOKENS,
)
from tools.rag_tools import RAGManager
from tools.search_tools import TourismSearchTool


class ResearcherAgent:
    """
    Researcher Agent that answers questions using:
    1. RAG — semantic search over local knowledge documents
    2. Web — Tavily search over trusted Moroccan tourism websites
    3. LLM — Azure OpenAI to synthesize and respond
    """

    def __init__(self):
        # LLM Client
        self.client = AzureOpenAI(
            api_key=AZURE_OPENAI_API_KEY,
            azure_endpoint=AZURE_OPENAI_ENDPOINT,
            api_version=AZURE_OPENAI_API_VERSION,
        )
        self.deployment = AZURE_OPENAI_DEPLOYMENT
        # In researcher_agent.py (line ~43)
        self.system_prompt = SYSTEM_PROMPTS["researcher"] + "\n\nREGLE ABSOLUE: Tes reponses doivent etre courtes et concises. Maximum 5-8 lignes. Pas de listes longues. Va droit au but."
        self.agent_name = "Chercheur Tourisme STATOUR"

        # Tools
        print("🔍 Initializing RAG knowledge base...")
        self.rag = RAGManager()
        self._ensure_vectorstore()

        print("🌐 Initializing web search...")
        self.searcher = TourismSearchTool()

        # Conversation
        self.conversation_history = [
            {"role": "system", "content": self.system_prompt}
        ]

        print(f"✅ {self.agent_name} ready\n")

    def _ensure_vectorstore(self):
        """Build vector store if not already built."""
        stats = self.rag.get_stats()
        if stats["total_chunks"] == 0:
            print("   📚 Building vector store (first time)...")
            result = self.rag.build_vectorstore(force_rebuild=True)
            print(f"   ✅ {result['message']}")
        else:
            print(f"   📚 Vector store loaded: {stats['total_chunks']} chunks")

    # -------------------------------------------------------------------
    # Determine if web search is needed
    # -------------------------------------------------------------------
    def _needs_web_search(self, message: str) -> bool:
        web_keywords = [
            "actualite", "actualites", "nouvelles",
            "recent", "recemment", "dernier", "derniere",
            "aujourd'hui", "en ce moment", "actuellement",
            "tendance", "nouveau", "nouvelle", "mise a jour",
            "presse", "journal", "annonce", "communique",
            "probleme", "crise", "incident",
            "perturbation", "greve", "fermeture",
            "alerte", "avertissement", "avis de voyage",
            "situation", "conjoncture", "evolution",
            "news", "latest", "recent", "recently",
            "current", "currently", "right now", "at the moment",
            "today", "this week", "this month", "this year",
            "update", "whats new",
            "trend", "trending", "happening",
            "problem", "issue", "crisis", "disruption",
            "strike", "closure", "alert", "warning",
            "travel advisory", "situation",
            "2024", "2025", "2026",
        ]
        msg_lower = message.lower()
        return any(kw in msg_lower for kw in web_keywords)

    # -------------------------------------------------------------------
    # Gather context
    # -------------------------------------------------------------------
    def _gather_context(self, user_message: str) -> str:
        context_parts = []

        # Always search web
        web_results = self.searcher.search(user_message, max_results=5)
        if web_results and web_results[0].get("title") != "Erreur":
            web_text = "\n\n".join([
                f"[{r['title']}] ({r['url']})\n{r['content']}"
                for r in web_results
            ])
            context_parts.append(
                f"RESULTATS DE RECHERCHE WEB :\n\n{web_text}"
            )

        if context_parts:
            return "\n\n---\n\n".join(context_parts)
        return ""

        # 2. Web search if needed
        if self._needs_web_search(user_message):
            web_results = self.searcher.search(user_message, max_results=3)
            if web_results and web_results[0].get("title") != "Erreur":
                web_text = "\n\n".join([
                    f"[{r['title']}] ({r['url']})\n{r['content']}"
                    for r in web_results
                ])
                context_parts.append(
                    f"🌐 RÉSULTATS DE RECHERCHE WEB :\n\n{web_text}"
                )

        if context_parts:
            return "\n\n---\n\n".join(context_parts)
        return ""

    # -------------------------------------------------------------------
    # Chat
    # -------------------------------------------------------------------
    def chat(self, user_message: str) -> str:
        """
        Process a user message:
        1. Gather context (RAG + web)
        2. Build augmented prompt
        3. Call LLM
        4. Return response
        """
        # Gather context
        context = self._gather_context(user_message)

        # Build the augmented user message
        if context:
            augmented_message = (
                f"Question de l'utilisateur : {user_message}\n\n"
                f"---\n"
                f"CONTEXTE DISPONIBLE (utilise ces informations pour répondre) :\n\n"
                f"{context}"
            )
        else:
            augmented_message = user_message

        # Add to conversation history
        self.conversation_history.append({
            "role": "user",
            "content": augmented_message
        })

        # Call LLM
        try:
            response = self.client.chat.completions.create(
                model=self.deployment,
                messages=self.conversation_history,
                temperature=AGENT_TEMPERATURE,
                max_completion_tokens=AGENT_MAX_COMPLETION_TOKENS,
            )
            assistant_message = response.choices[0].message.content

            # Store clean version in history (not the augmented one)
            self.conversation_history[-1] = {
                "role": "user",
                "content": user_message
            }
            self.conversation_history.append({
                "role": "assistant",
                "content": assistant_message
            })

            return assistant_message

        except Exception as e:
            error_msg = f"❌ Erreur: {str(e)}"
            self.conversation_history.pop()  # Remove failed message
            return error_msg

    # -------------------------------------------------------------------
    # Utilities
    # -------------------------------------------------------------------
    def search_knowledge(self, query: str) -> str:
        """Direct RAG search (for debugging/testing)."""
        return self.rag.search_formatted(query, n_results=5)

    def search_web(self, query: str) -> str:
        """Direct web search (for debugging/testing)."""
        return self.searcher.search_formatted(query, max_results=5)

    def reset_conversation(self):
        """Reset conversation history."""
        self.conversation_history = [
            {"role": "system", "content": self.system_prompt}
        ]
        return "🔄 Conversation réinitialisée."

    def get_conversation_length(self) -> int:
        return len(self.conversation_history) - 1


# ===========================================================================
# CLI Interface
# ===========================================================================
def main():
    print("=" * 60)
    print("🔍 STATOUR — Chercheur Tourisme")
    print("   Ministère du Tourisme du Maroc")
    print("=" * 60)
    print()
    print("Commands:")
    print("  /reset      — Reset conversation")
    print("  /rag <q>    — Search knowledge base only")
    print("  /web <q>    — Search web only")
    print("  /stats      — Show RAG stats")
    print("  /quit       — Exit")
    print()
    print("=" * 60)
    print()

    agent = ResearcherAgent()

    # Welcome message
    welcome = agent.chat("Présente-toi brièvement. Tu es le chercheur tourisme de STATOUR.")
    print(f"🤖 {agent.agent_name}:\n{welcome}\n")

    while True:
        try:
            user_input = input("👤 Vous: ").strip()
            if not user_input:
                continue

            # Commands
            if user_input.lower() == "/quit":
                print("\n👋 Au revoir!")
                break

            if user_input.lower() == "/reset":
                print(f"\n{agent.reset_conversation()}\n")
                continue

            if user_input.lower() == "/stats":
                stats = agent.rag.get_stats()
                print(f"\n📊 RAG Stats: {stats}\n")
                continue

            if user_input.lower().startswith("/rag "):
                query = user_input[5:].strip()
                if query:
                    result = agent.search_knowledge(query)
                    print(f"\n{result}\n")
                continue

            if user_input.lower().startswith("/web "):
                query = user_input[5:].strip()
                if query:
                    result = agent.search_web(query)
                    print(f"\n{result}\n")
                continue

            # Normal chat
            print(f"\n⏳ Recherche en cours...")
            response = agent.chat(user_input)
            print(f"\n🤖 {agent.agent_name}:\n{response}\n")

        except KeyboardInterrupt:
            print("\n\n👋 Au revoir!")
            break


if __name__ == "__main__":
    main()