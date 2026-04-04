"""
STATOUR RAG Tools
==================
Loads markdown knowledge documents into ChromaDB vector store
and provides semantic search retrieval.

Usage:
    from tools.rag_tools import RAGManager
    rag = RAGManager()
    rag.build_vectorstore()           # Run once to index documents
    results = rag.search("tourisme")  # Search anytime
"""

import os
import sys
import glob
import hashlib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.settings import DOCUMENTS_DIR, VECTORSTORE_DIR

import chromadb
from chromadb.config import Settings as ChromaSettings


# ===========================================================================
# Text Splitter (simple, no extra dependency needed)
# ===========================================================================
class MarkdownSplitter:
    """
    Splits markdown text into chunks by headers and size.
    Each chunk preserves its section header for context.
    """

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 150):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split(self, text: str, source: str = "") -> list[dict]:
        """Split markdown text into chunks with metadata."""
        chunks = []
        sections = self._split_by_headers(text)

        for section_title, section_text in sections:
            if len(section_text) <= self.chunk_size:
                chunks.append({
                    "text": f"## {section_title}\n\n{section_text}" if section_title else section_text,
                    "metadata": {
                        "source": source,
                        "section": section_title or "Introduction"
                    }
                })
            else:
                sub_chunks = self._split_by_size(section_text)
                for i, sub in enumerate(sub_chunks):
                    chunks.append({
                        "text": f"## {section_title} (partie {i+1})\n\n{sub}" if section_title else sub,
                        "metadata": {
                            "source": source,
                            "section": f"{section_title or 'Introduction'} (partie {i+1})"
                        }
                    })

        return chunks

    def _split_by_headers(self, text: str) -> list[tuple[str, str]]:
        """Split text at ## headers."""
        lines = text.split("\n")
        sections = []
        current_title = ""
        current_lines = []

        for line in lines:
            if line.startswith("## "):
                if current_lines:
                    sections.append((current_title, "\n".join(current_lines).strip()))
                current_title = line.lstrip("# ").strip()
                current_lines = []
            elif line.startswith("# ") and not line.startswith("##"):
                if current_lines:
                    sections.append((current_title, "\n".join(current_lines).strip()))
                current_title = line.lstrip("# ").strip()
                current_lines = []
            else:
                current_lines.append(line)

        if current_lines:
            sections.append((current_title, "\n".join(current_lines).strip()))

        return sections

    def _split_by_size(self, text: str) -> list[str]:
        """Split long text into sized chunks with overlap."""
        words = text.split()
        chunks = []
        start = 0
        approx_words = self.chunk_size // 5  # rough estimate: 5 chars per word
        overlap_words = self.chunk_overlap // 5

        while start < len(words):
            end = start + approx_words
            chunk = " ".join(words[start:end])
            chunks.append(chunk)
            start = end - overlap_words
            if start >= len(words):
                break

        return chunks


# ===========================================================================
# RAG Manager
# ===========================================================================
class RAGManager:
    """
    Manages the ChromaDB vector store for STATOUR knowledge documents.
    Uses ChromaDB's built-in embedding (default: all-MiniLM-L6-v2).
    """

    COLLECTION_NAME = "statour_knowledge"

    def __init__(self):
        os.makedirs(VECTORSTORE_DIR, exist_ok=True)

        self.client = chromadb.PersistentClient(
            path=VECTORSTORE_DIR,
            settings=ChromaSettings(anonymized_telemetry=False)
        )
        self.splitter = MarkdownSplitter(chunk_size=1000, chunk_overlap=150)
        self._collection = None

    @property
    def collection(self):
        """Lazy-load the collection."""
        if self._collection is None:
            self._collection = self.client.get_or_create_collection(
                name=self.COLLECTION_NAME,
                metadata={"description": "STATOUR tourism knowledge base"}
            )
        return self._collection

    # -------------------------------------------------------------------
    # Build / Rebuild
    # -------------------------------------------------------------------
    def build_vectorstore(self, force_rebuild: bool = False) -> dict:
        """
        Load all .md files from DOCUMENTS_DIR, split, embed, and store.
        Returns stats about the operation.
        """
        md_files = sorted(glob.glob(os.path.join(DOCUMENTS_DIR, "*.md")))

        if not md_files:
            return {"status": "error", "message": f"No .md files found in {DOCUMENTS_DIR}"}

        # Check if already built
        existing_count = self.collection.count()
        if existing_count > 0 and not force_rebuild:
            return {
                "status": "skipped",
                "message": f"Vector store already has {existing_count} chunks. Use force_rebuild=True to rebuild.",
                "chunks": existing_count
            }

        # Clear existing if rebuilding
        if existing_count > 0 and force_rebuild:
            self.client.delete_collection(self.COLLECTION_NAME)
            self._collection = None  # Reset lazy reference

        print(f"📄 Found {len(md_files)} markdown files")

        all_ids = []
        all_texts = []
        all_metadatas = []
        total_chunks = 0

        for fpath in md_files:
            fname = os.path.basename(fpath)
            with open(fpath, "r", encoding="utf-8") as f:
                content = f.read()

            chunks = self.splitter.split(content, source=fname)

            for i, chunk in enumerate(chunks):
                # Unique deterministic ID
                chunk_id = hashlib.md5(
                    f"{fname}_{i}_{chunk['text'][:50]}".encode()
                ).hexdigest()

                all_ids.append(chunk_id)
                all_texts.append(chunk["text"])
                all_metadatas.append(chunk["metadata"])

            total_chunks += len(chunks)
            print(f"  📝 {fname}: {len(chunks)} chunks")

        # Add in batches (ChromaDB limit is ~5000 per batch)
        batch_size = 500
        for i in range(0, len(all_ids), batch_size):
            end = min(i + batch_size, len(all_ids))
            self.collection.add(
                ids=all_ids[i:end],
                documents=all_texts[i:end],
                metadatas=all_metadatas[i:end]
            )

        return {
            "status": "success",
            "files_processed": len(md_files),
            "total_chunks": total_chunks,
            "message": f"Indexed {total_chunks} chunks from {len(md_files)} files"
        }

    # -------------------------------------------------------------------
    # Search
    # -------------------------------------------------------------------
    def search(self, query: str, n_results: int = 5) -> list[dict]:
        """
        Semantic search across the knowledge base.

        Args:
            query: Search query in any language
            n_results: Number of results to return

        Returns:
            List of dicts with 'text', 'source', 'section', 'distance'
        """
        if self.collection.count() == 0:
            return []

        results = self.collection.query(
            query_texts=[query],
            n_results=min(n_results, self.collection.count())
        )

        output = []
        if results and results["documents"]:
            for i, doc in enumerate(results["documents"][0]):
                meta = results["metadatas"][0][i] if results["metadatas"] else {}
                dist = results["distances"][0][i] if results["distances"] else None
                output.append({
                    "text": doc,
                    "source": meta.get("source", "unknown"),
                    "section": meta.get("section", "unknown"),
                    "distance": round(dist, 4) if dist is not None else None
                })

        return output

    def search_formatted(self, query: str, n_results: int = 5) -> str:
        """Search and return results as formatted text for LLM context."""
        results = self.search(query, n_results)

        if not results:
            return "Aucun résultat trouvé dans la base de connaissances."

        parts = [f"📚 **{len(results)} résultats trouvés dans la base de connaissances STATOUR :**\n"]

        for i, r in enumerate(results, 1):
            parts.append(
                f"---\n"
                f"**Résultat {i}** (source: `{r['source']}` | section: {r['section']} | pertinence: {r['distance']})\n\n"
                f"{r['text']}\n"
            )

        return "\n".join(parts)

    # -------------------------------------------------------------------
    # Info
    # -------------------------------------------------------------------
    def get_stats(self) -> dict:
        """Return stats about the current vector store."""
        count = self.collection.count()
        return {
            "collection": self.COLLECTION_NAME,
            "total_chunks": count,
            "vectorstore_path": VECTORSTORE_DIR,
            "documents_path": DOCUMENTS_DIR,
        }


# ===========================================================================
# CLI Entry Point
# ===========================================================================
def main():
    print("=" * 60)
    print("📚 STATOUR — RAG Vector Store Builder")
    print("=" * 60 + "\n")

    rag = RAGManager()

    # Build
    print("🔨 Building vector store...\n")
    result = rag.build_vectorstore(force_rebuild=True)
    print(f"\n✅ Result: {result['message']}\n")

    # Stats
    stats = rag.get_stats()
    print(f"📊 Stats: {stats}\n")

    # Test search
    test_queries = [
        "Combien de touristes français visitent le Maroc ?",
        "Quels sont les principaux aéroports du Maroc ?",
        "Qu'est-ce que l'Opération Marhaba ?",
        "Définition KPI tourisme",
        "STATOUR plateforme architecture",
    ]

    print("=" * 60)
    print("🔍 Test Searches")
    print("=" * 60 + "\n")

    for q in test_queries:
        results = rag.search(q, n_results=2)
        print(f"❓ {q}")
        for r in results:
            print(f"   → [{r['source']}] {r['section']} (distance: {r['distance']})")
        print()


if __name__ == "__main__":
    main()