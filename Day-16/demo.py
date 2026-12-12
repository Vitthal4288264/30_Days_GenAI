"""Embedding store, offline. Usage: python demo.py ["your question" ...]

Chunks two small documents, indexes them, saves the store, loads it back and searches it.
The offline embedder only matches shared words, so the last built-in question shows what it misses.
"""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))  # run from this folder without installing

from genai30.rag import Document, VectorStore, chunk_document, hash_embedder

DOCS = {
    "setup.md": "# Setup\n\n## Install\n\nInstall the tool with pip inside a virtual environment.\n\n"
                "## Update\n\nRun pip with the upgrade flag to get a new version.",
    "billing.md": "# Billing\n\n## Refunds\n\nA refund takes five working days to reach your card.\n\n"
                  "## Invoices\n\nAn invoice is sent by email on the first day of each month.",
}
QUESTIONS = ["how do I install with pip", "when does my refund reach my card", "can I get my money back"]


def main(argv=None) -> int:
    embedder = hash_embedder()
    store = VectorStore(embedder)
    for source, text in DOCS.items():
        store.index(chunk_document(Document(text, source), "heading", size=300, overlap=0))
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "store.json"
        store.save(path)
        print(f"saved {len(store)} chunks ({path.stat().st_size} bytes, embedder {embedder.name})")
        store = VectorStore.load(path, embedder)

    for question in argv or QUESTIONS:
        print(f"\n? {question}")
        for hit in store.search(question, k=2):
            print(f"  {hit.score:.3f}  {hit.chunk.id}  [{hit.chunk.heading}]")

    shorter = Document("# Billing\n\nAsk support about payments.", "billing.md")
    store.index(chunk_document(shorter, "heading", size=300, overlap=0))
    print(f"\nindexed a shorter billing.md: its old chunks are gone, {len(store)} chunks left")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
