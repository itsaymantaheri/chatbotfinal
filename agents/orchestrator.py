"""
STATOUR Multi-Agent Orchestrator
Routes user messages to the correct agent:
  - Normal Agent: greetings, general questions, platform guidance
  - Researcher Agent: web search, news, context, explanations, strategy
  - Data Analytics Agent: data analysis, statistics, charts, datasets
"""

import os
import sys
import time
import re

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from openai import AzureOpenAI
from config.settings import (
    AZURE_OPENAI_API_KEY, AZURE_OPENAI_ENDPOINT,
    AZURE_OPENAI_API_VERSION, AZURE_OPENAI_DEPLOYMENT,
    AGENT_NAMES, ACTIVE_AGENTS,
)
from agents.normal_agent import NormalAgent
from agents.researcher_agent import ResearcherAgent
from agents.data_analytics_agent import DataAnalyticsAgent


CLASSIFIER_SYSTEM_PROMPT = """Tu es un routeur de messages pour STATOUR, la plateforme du Ministère du Tourisme du Maroc.

Tu dois classifier chaque message utilisateur dans EXACTEMENT UNE catégorie. Réponds avec UN SEUL MOT.

CATEGORIES:
- ANALYTICS : questions sur les données, statistiques, chiffres, graphiques, tableaux, tendances chiffrées, arrivées touristes, nuitées, MRE, TES, postes frontières, nationalités, régions, comparaisons de données, top/classement basé sur données, analyse, dataset, Excel, CSV, colonnes, lignes. Aussi toute commande commençant par / comme /datasets /stats /schema /load /switch /columns /sample /reset.
- RESEARCHER : recherche web, actualités, nouvelles, contexte, stratégie touristique, pourquoi un phénomène, politiques, Vision 2030, ONDA, ONMT, recommandations stratégiques, benchmarks internationaux, événements, COP, intelligence économique, questions nécessitant des sources externes. AUSSI quand l'utilisateur demande EXPLICITEMENT de chercher sur internet, utiliser Tavily, faire une recherche web, googler, etc.
- NORMAL : salutations (bonjour, salam, merci, au revoir), questions générales sur la plateforme STATOUR, aide, qui es-tu, que fais-tu, conversation courante, questions sur l'heure, météo, et petite conversation sans rapport avec les données ou la recherche.

REGLES DE PRIORITE:
1. Si le message contient des commandes / (slash), c'est TOUJOURS ANALYTICS.
2. Si l'utilisateur demande EXPLICITEMENT de chercher/search/googler/use tavily/look up → RESEARCHER.
3. Si le message demande des chiffres, données, graphiques, top/classement, statistiques → ANALYTICS.
4. Si le message demande du contexte externe, des explications stratégiques, des actualités → RESEARCHER.
5. Si c'est une salutation ou question générale → NORMAL.
6. En cas de doute entre ANALYTICS et RESEARCHER → ANALYTICS.
7. En cas de doute entre NORMAL et autre → l'autre.

Réponds avec UN SEUL MOT: ANALYTICS ou RESEARCHER ou NORMAL"""


class Orchestrator:
    """
    Routes user messages to Normal, Researcher, or Analytics agent.
    Uses LLM classification with keyword fallback.
    Tracks last active agent for follow-up routing.
    """

    def __init__(self):
        print("=" * 60)
        print(f"  {AGENT_NAMES['orchestrator']}")
        print("  Ministère du Tourisme du Maroc")
        print("=" * 60)
        print()

        self.client = AzureOpenAI(
            api_key=AZURE_OPENAI_API_KEY,
            azure_endpoint=AZURE_OPENAI_ENDPOINT,
            api_version=AZURE_OPENAI_API_VERSION,
        )
        self.deployment = AZURE_OPENAI_DEPLOYMENT

        print("🔧 Initialisation des agents...\n")

        print("  [1/3] 🏛️  Assistant Général...")
        self.normal_agent = NormalAgent()
        print("  ✅ Assistant Général prêt\n")

        print("  [2/3] 🔍 Chercheur Tourisme...")
        self.researcher_agent = ResearcherAgent()
        print("  ✅ Chercheur Tourisme prêt\n")

        print("  [3/3] 📊 Analyste de Données...")
        self.analytics_agent = DataAnalyticsAgent()
        print("  ✅ Analyste de Données prêt\n")

        self.last_agent = None
        self.message_count = 0
        self.routing_history = []

        print("-" * 60)
        print("✅ Tous les agents sont opérationnels.")
        print(f"   📊 Datasets chargés: {len(self.analytics_agent.datasets)}")
        print(f"   📚 Base RAG: prête")
        print(f"   🌐 Recherche web: prête")
        print("-" * 60)
        print()

    # ──────────────────────────────────────────
    # LLM-Based Classification
    # ──────────────────────────────────────────
    def _classify_llm(self, user_message: str) -> str:
        """Use LLM to classify intent. Returns 'normal', 'researcher', or 'analytics'."""
        try:
            response = self.client.chat.completions.create(
                model=self.deployment,
                messages=[
                    {"role": "system", "content": CLASSIFIER_SYSTEM_PROMPT},
                    {"role": "user", "content": user_message},
                ],
                temperature=1,
                max_completion_tokens=10,
            )
            raw = response.choices[0].message.content.strip().upper()

            if "ANALYTICS" in raw:
                return "analytics"
            elif "RESEARCHER" in raw:
                return "researcher"
            elif "NORMAL" in raw:
                return "normal"
            else:
                return None
        except Exception:
            return None

    # ──────────────────────────────────────────
    # Keyword-Based Fallback Classification
    # ──────────────────────────────────────────
    def _classify_keywords(self, user_message: str) -> str:
        """Fast keyword-based fallback classifier."""
        msg = user_message.lower().strip()

        # Slash commands → always analytics
        if msg.startswith("/"):
            return "analytics"

        # Greeting patterns → normal
        greeting_patterns = [
            r"^(bonjour|bonsoir|salut|salam|hello|hi|hey|coucou|bsr|bjr)\b",
            r"^(merci|shukran|thanks|thank you)",
            r"^(au revoir|bye|à bientôt|bslama)",
            r"^(comment vas|ça va|cv\b)",
            r"^(qui es[- ]tu|que fais[- ]tu|c'est quoi statour|aide|help)\b",
        ]
        for pattern in greeting_patterns:
            if re.search(pattern, msg):
                return "normal"

        # Explicit search requests → researcher (BEFORE analytics check)
        search_patterns = [
            r"\b(search|cherche[rz]?|recherche[rz]?|google|googler)\b",
            r"\b(tavily|look\s*up|look\s*for|find\s+online|internet)\b",
            r"\b(search\s+for|can\s+you\s+search|use\s+tavily)\b",
            r"\b(cherche\s+sur|recherche\s+sur|va\s+chercher)\b",
            r"\b(web\s+search|en\s+ligne|sur\s+le\s+web|sur\s+internet)\b",
        ]
        for pattern in search_patterns:
            if re.search(pattern, msg):
                return "researcher"

        # Analytics keywords
        analytics_keywords = [
            "donnée", "données", "data", "dataset", "statistique", "statistiques",
            "chiffre", "chiffres", "nombre", "combien", "total", "somme",
            "graphe", "graphique", "chart", "courbe", "diagramme", "plot",
            "tableau", "table", "excel", "csv", "colonne", "colonnes",
            "arrivée", "arrivées", "touriste", "touristes", "nuitée", "nuitées",
            "mre", "tes", "poste frontière", "frontière", "aéroport",
            "nationalité", "nationalités", "région", "régions",
            "top ", "classement", "rang", "ranking",
            "tendance", "évolution", "croissance", "baisse", "hausse",
            "compare", "comparaison", "versus", "vs",
            "moyenne", "médiane", "max", "min", "pourcentage", "%",
            "mensuel", "annuel", "trimestriel", "par mois", "par an",
            "2023", "2024", "2025", "2026",
            "analyse", "analyser", "calculer", "calculez",
            "aérien", "maritime", "terrestre", "voie",
            "continent", "visited", "visitors", "how many",
            "indians", "french", "spanish", "german", "chinese",
            "morocco", "maroc",
        ]
        for kw in analytics_keywords:
            if kw in msg:
                return "analytics"

        # Researcher keywords
        researcher_keywords = [
            "actualité", "actualités", "news", "nouvelle", "nouvelles",
            "stratégie", "vision 2030", "plan", "politique",
            "pourquoi", "expliquer", "explication", "cause", "raison",
            "contexte", "recommandation", "conseil",
            "onmt", "onda", "anrt", "hcp",
            "international", "benchmark", "mondial",
            "événement", "cop", "salon", "forum",
            "recherche", "marché", "concurrence", "compétiteur",
            "prévision", "projection", "forecast",
            "source", "référence", "article",
            "investissement", "impact", "enjeu",
        ]
        for kw in researcher_keywords:
            if kw in msg:
                return "researcher"

        # Follow-up: short message, reuse last agent
        if self.last_agent and len(msg.split()) <= 5:
            return self.last_agent

        return "normal"

    # ──────────────────────────────────────────
    # Main Classification
    # ──────────────────────────────────────────
    def classify(self, user_message: str) -> str:
        msg = user_message.lower().strip()

        # Instant: slash commands
        if msg.startswith("/"):
            return "analytics"

        # Instant: pure greetings
        quick_greetings = [
            "bonjour", "bonsoir", "salut", "salam", "hello", "hi",
            "hey", "merci", "au revoir", "bye", "coucou",
        ]
        if msg in quick_greetings:
            return "normal"

        # Instant: explicit search requests (no LLM needed)
        search_instant = [
            "search", "cherche", "tavily", "use tavily", "google",
            "look it up", "internet", "web search", "recherche web",
            "cherche sur internet", "search for it", "go search",
            "can you search", "peux tu chercher", "fais une recherche",
        ]
        for phrase in search_instant:
            if phrase in msg:
                return "researcher"

        # Follow-up detection
        follow_up_markers = [
            "montre", "affiche", "détaille", "explique ça", "plus de détails",
            "et pour", "et si", "aussi", "même chose", "pareil pour",
            "encore", "continue", "autre", "suite", "suivant",
            "oui", "non", "ok", "d'accord",
        ]
        is_follow_up = any(marker in msg for marker in follow_up_markers)
        if is_follow_up and self.last_agent and len(msg.split()) <= 8:
            return self.last_agent

        # LLM classification
        llm_result = self._classify_llm(user_message)
        if llm_result:
            return llm_result

        # Keyword fallback
        return self._classify_keywords(user_message)

    # ──────────────────────────────────────────
    # Route & Execute
    # ──────────────────────────────────────────
    def route(self, user_message: str) -> dict:
        self.message_count += 1
        start = time.time()

        agent_key = self.classify(user_message)
        classification_time = (time.time() - start) * 1000

        icons = {"normal": "🏛️", "researcher": "🔍", "analytics": "📊"}
        agent_icon = icons.get(agent_key, "🤖")
        agent_name = AGENT_NAMES.get(agent_key, "Agent")

        try:
            if agent_key == "analytics":
                response = self.analytics_agent.chat(user_message)
            elif agent_key == "researcher":
                response = self.researcher_agent.chat(user_message)
            else:
                response = self.normal_agent.chat(user_message)
        except Exception as e:
            response = f"❌ Erreur de l'agent {agent_name}: {str(e)}"

        total_time = (time.time() - start) * 1000

        self.last_agent = agent_key
        self.routing_history.append((user_message, agent_key))

        return {
            "agent": agent_key,
            "agent_icon": agent_icon,
            "agent_name": agent_name,
            "response": response,
            "classification_time_ms": round(classification_time, 1),
            "total_time_ms": round(total_time, 1),
        }

    def chat(self, user_message: str) -> str:
        result = self.route(user_message)
        return result["response"]

    # ──────────────────────────────────────────
    # Orchestrator commands
    # ──────────────────────────────────────────
    def handle_orchestrator_commands(self, user_message: str) -> str | None:
        msg = user_message.strip().lower()

        if msg == "/help":
            return self._help_text()
        elif msg == "/agents":
            return self._agents_status()
        elif msg == "/history":
            return self._routing_history()
        elif msg == "/resetall":
            return self._reset_all()
        return None

    def _help_text(self) -> str:
        return """📋 **Commandes Orchestrateur:**
  `/help`      — Afficher cette aide
  `/agents`    — Statut des agents
  `/history`   — Historique de routage
  `/resetall`  — Réinitialiser tous les agents

📋 **Commandes Analytics:**
  `/datasets`  — Lister les datasets chargés
  `/stats`     — Statistiques du dataset actif
  `/schema`    — Schéma du dataset actif
  `/columns`   — Colonnes du dataset actif
  `/sample`    — Échantillon du dataset actif
  `/switch X`  — Changer de dataset
  `/load X`    — Charger un nouveau fichier
  `/reset`     — Réinitialiser la conversation

💡 **Posez votre question en français ou anglais, l'orchestrateur route automatiquement.**"""

    def _agents_status(self) -> str:
        lines = ["📊 **Statut des Agents STATOUR:**\n"]
        agents_info = [
            ("🏛️", "Assistant Général", "normal", self.normal_agent),
            ("🔍", "Chercheur Tourisme", "researcher", self.researcher_agent),
            ("📊", "Analyste de Données", "analytics", self.analytics_agent),
        ]
        for icon, name, key, agent in agents_info:
            active = "✅ Actif" if ACTIVE_AGENTS.get(key, False) else "❌ Inactif"
            conv_len = agent.get_conversation_length()
            lines.append(f"  {icon} **{name}** — {active} — {conv_len} messages")

        datasets_count = len(self.analytics_agent.datasets)
        lines.append(f"\n  📁 Datasets chargés: {datasets_count}")
        lines.append(f"  💬 Total messages traités: {self.message_count}")
        lines.append(f"  🎯 Dernier agent utilisé: {self.last_agent or 'aucun'}")
        return "\n".join(lines)

    def _routing_history(self) -> str:
        if not self.routing_history:
            return "📭 Aucun historique de routage."
        lines = ["📜 **Historique de routage (10 derniers):**\n"]
        icons = {"normal": "🏛️", "researcher": "🔍", "analytics": "📊"}
        for msg, agent in self.routing_history[-10:]:
            short_msg = msg[:60] + "..." if len(msg) > 60 else msg
            lines.append(f"  {icons.get(agent, '🤖')} `{short_msg}`")
        return "\n".join(lines)

    def _reset_all(self) -> str:
        self.normal_agent.reset_conversation()
        self.researcher_agent.reset_conversation()
        self.analytics_agent.reset_conversation()
        self.last_agent = None
        self.routing_history.clear()
        self.message_count = 0
        return "🔄 Tous les agents ont été réinitialisés."


# ──────────────────────────────────────────────
# CLI Entry Point
# ──────────────────────────────────────────────
def main():
    orchestrator = Orchestrator()

    print("\n💡 Posez votre question (français/anglais). L'orchestrateur route automatiquement.")
    print("   Tapez /help pour les commandes, /quit pour quitter.\n")

    while True:
        try:
            user_input = input("👤 Vous: ").strip()
            if not user_input:
                continue
            if user_input.lower() == "/quit":
                print("\n👋 Au revoir. À bientôt sur STATOUR!")
                break

            # Check orchestrator commands first
            orch_response = orchestrator.handle_orchestrator_commands(user_input)
            if orch_response:
                print(f"\n🎯 Orchestrateur:\n{orch_response}\n")
                continue

            # Route to agent
            result = orchestrator.route(user_input)

            header = f"{result['agent_icon']} {result['agent_name']}"
            timing = f"[routage: {result['classification_time_ms']}ms | total: {result['total_time_ms']}ms]"
            print(f"\n{header}  {timing}")
            print(f"{result['response']}\n")

        except KeyboardInterrupt:
            print("\n\n👋 Au revoir!")
            break


if __name__ == "__main__":
    main()