"""
STATOUR Web Search Tools
==========================
Tavily-powered web search restricted to trusted Moroccan
and international tourism websites.

Usage:
    from tools.search_tools import TourismSearchTool
    searcher = TourismSearchTool()
    results = searcher.search("tourisme Maroc 2024")
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.settings import TAVILY_API_KEY

from tavily import TavilyClient


# ===========================================================================
# Trusted Domain Lists
# ===========================================================================
MOROCCO_NEWS_DOMAINS = [
    "hespress.com",
    "le360.ma",
    "medias24.com",
    "mapnews.ma",
    "moroccoworldnews.com",
    "telquel.ma",
]

TOURISM_DOMAINS = [
    "visitmorocco.com",
    "tourisme.gov.ma",
    "moroccotravel.blog",
    "lonelyplanet.com",
]

INSTITUTIONAL_DOMAINS = [
    "unwto.org",
    "hcp.ma",
    "oc.gov.ma",          # Office des Changes
    "onda.ma",            # Aéroports
    "observatoiredutourisme.ma",
]

ALL_TRUSTED_DOMAINS = MOROCCO_NEWS_DOMAINS + TOURISM_DOMAINS + INSTITUTIONAL_DOMAINS


# ===========================================================================
# Search Tool
# ===========================================================================
class TourismSearchTool:
    """
    Web search tool for Moroccan tourism news and data.
    Uses Tavily API with domain restrictions.
    """

    def __init__(self):
        if not TAVILY_API_KEY:
            raise ValueError("TAVILY_API_KEY not configured in .env")
        self.client = TavilyClient(api_key=TAVILY_API_KEY)

    # -------------------------------------------------------------------
    # Core search
    # -------------------------------------------------------------------
    def search(
        self,
        query: str,
        max_results: int = 5,
        search_depth: str = "advanced",
        use_trusted_only: bool = True,
        topic: str = "general"
    ) -> list[dict]:
        """
        Search the web for tourism-related information.

        Args:
            query: Search query (French, English, or Arabic)
            max_results: Number of results (1-10)
            search_depth: "basic" (fast) or "advanced" (thorough)
            use_trusted_only: If True, restrict to whitelisted domains
            topic: "general" or "news"

        Returns:
            List of dicts with 'title', 'url', 'content', 'score'
        """
        try:
            kwargs = {
                "query": query,
                "max_results": min(max_results, 10),
                "search_depth": search_depth,
                "topic": topic,
            }

            if use_trusted_only:
                kwargs["include_domains"] = ALL_TRUSTED_DOMAINS

            response = self.client.search(**kwargs)

            results = []
            for item in response.get("results", []):
                results.append({
                    "title": item.get("title", ""),
                    "url": item.get("url", ""),
                    "content": item.get("content", ""),
                    "score": round(item.get("score", 0), 4),
                })

            return results

        except Exception as e:
            return [{"title": "Erreur", "url": "", "content": f"Erreur de recherche: {str(e)}", "score": 0}]

    # -------------------------------------------------------------------
    # Convenience methods
    # -------------------------------------------------------------------
    def search_news(self, query: str, max_results: int = 5) -> list[dict]:
        """Search recent news only."""
        return self.search(
            query=query,
            max_results=max_results,
            search_depth="advanced",
            use_trusted_only=True,
            topic="news"
        )

    def search_broad(self, query: str, max_results: int = 5) -> list[dict]:
        """Search without domain restriction (broader results)."""
        return self.search(
            query=query,
            max_results=max_results,
            search_depth="advanced",
            use_trusted_only=False,
            topic="general"
        )

    # -------------------------------------------------------------------
    # Formatted output for LLM
    # -------------------------------------------------------------------
    def search_formatted(self, query: str, max_results: int = 5) -> str:
        """Search and format results as text for LLM context."""
        results = self.search(query, max_results)

        if not results or (len(results) == 1 and results[0]["title"] == "Erreur"):
            return f"❌ Aucun résultat web trouvé pour : {query}"

        parts = [f"🌐 **{len(results)} résultats web trouvés pour** : _{query}_\n"]

        for i, r in enumerate(results, 1):
            parts.append(
                f"---\n"
                f"**{i}. {r['title']}**\n"
                f"🔗 {r['url']}\n"
                f"📊 Score: {r['score']}\n\n"
                f"{r['content']}\n"
            )

        return "\n".join(parts)

    # -------------------------------------------------------------------
    # Quick context for agent
    # -------------------------------------------------------------------
    def get_quick_context(self, query: str) -> str:
        """Get a condensed context string (max 3 results, key info only)."""
        results = self.search(query, max_results=3)

        if not results:
            return ""

        parts = []
        for r in results:
            if r["content"]:
                parts.append(f"[{r['title']}] {r['content'][:300]}")

        return "\n\n".join(parts)


# ===========================================================================
# CLI Entry Point
# ===========================================================================
def main():
    print("=" * 60)
    print("🌐 STATOUR — Web Search Tool Test")
    print("=" * 60 + "\n")

    searcher = TourismSearchTool()

    test_queries = [
        "tourisme Maroc 2024 statistiques arrivées",
        "Morocco tourism news 2024",
        "Opération Marhaba 2024",
    ]

    for q in test_queries:
        print(f"🔍 Query: {q}")
        print("-" * 40)
        results = searcher.search(q, max_results=3)
        for r in results:
            print(f"  📰 {r['title']}")
            print(f"     {r['url']}")
            print(f"     Score: {r['score']}")
            print(f"     {r['content'][:150]}...")
            print()
        print()


if __name__ == "__main__":
    main()