"""Score retrieval on a golden set. Usage: python demo.py [--k 3] [--docs folder --golden file.jsonl] [--provider ollama]

Without --provider nothing is sent anywhere: two word-hashing embedders are compared on a small sample.
Neither understands meaning, so read the numbers as a demonstration of the metrics, not as a benchmark.
"""

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))  # run from this folder without installing

from genai30.llm.client import PROVIDERS, LLMError
from genai30.rag import (Case, Document, Embedder, LoaderError, Passage, VectorStore, api_embedder, chunk_document,
                         chunk_documents, evaluate, format_report, format_sweep, hash_embedder, load_directory,
                         load_golden, sweep_cutoffs)

DOCS = {
    "billing.md": "# Billing\n\n## Refunds\n\nA refund takes five working days to reach your card.\n\n"
                  "## Invoices\n\nAn invoice is sent by email on the first day of each month.\n\n"
                  "## Plans\n\nYou can change your plan at any time from the account page.",
    "setup.md": "# Setup\n\n## Install\n\nInstall the tool with pip inside a virtual environment.\n\n"
                "## Update\n\nRun pip with the upgrade flag to get a new version.",
    "account.md": "# Account\n\n## Password\n\nUse the reset link on the sign-in page if you forget your password."
                  "\n\n## Delete\n\nDeleting an account removes your files after thirty days.",
}
GOLDEN = [("how long does a refund take", "billing.md", "five working days"),
          ("can I get my money back", "billing.md", "A refund takes"),
          ("when will I get the invoice", "billing.md", "first day of each month"),
          ("can I switch to another plan", "billing.md", "change your plan"),
          ("how do I install the tool", "setup.md", "with pip inside a virtual environment"),
          ("how do I get the latest version", "setup.md", "upgrade flag"),
          ("I forgot my password", "account.md", "reset link")]
OFF_TOPIC = ["what is the weather in Oslo", "who won the football match", "how do I cook rice"]
CUTOFFS = [0.0, 0.1, 0.2, 0.3, 0.4]
STOP_WORDS = frozenset("a an and are at be by can do does for from get how i in is it my of on or that the to "
                       "what when which will with you your".split())


def content_word_embedder() -> Embedder:
    """``hash_embedder`` without common words, so a shared "the" does not make two texts look related."""
    base = hash_embedder()

    def embed(texts):
        return base.embed([" ".join(w for w in re.findall(r"\w+", t.casefold()) if w not in STOP_WORDS) for t in texts])

    return Embedder("hash-content-words", embed)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--k", type=int, default=3, help="how many hits are scored (default 3)")
    parser.add_argument("--docs", help="a folder of your own documents (needs --golden)")
    parser.add_argument("--golden", help="your own golden set, one JSON case per line (needs --docs)")
    parser.add_argument("--provider", choices=sorted(PROVIDERS), help="use real embeddings (<PROVIDER>_EMBED_MODEL)")
    args = parser.parse_args(argv)
    if bool(args.docs) != bool(args.golden):
        parser.error("--docs and --golden go together")
    try:
        if args.docs:
            chunks = chunk_documents(load_directory(args.docs), "heading", size=800)
            cases = load_golden(args.golden)
        else:
            chunks = [c for source, text in DOCS.items()
                      for c in chunk_document(Document(text, source), "heading", size=300, overlap=0)]
            cases = [Case(q, (Passage(source, text),)) for q, source, text in GOLDEN] + [Case(q) for q in OFF_TOPIC]
        for embedder in [api_embedder(args.provider)] if args.provider else [hash_embedder(), content_word_embedder()]:
            store = VectorStore(embedder)
            store.index(chunks)

            def search(question):
                # a store returns k hits even when all score 0, and then the file names decide what is "found"
                return [hit for hit in store.search(question, args.k) if hit.score > 0]

            print(f"\n=== {embedder.name}: {len(chunks)} chunks, k={args.k} ===")
            print(format_report(evaluate(search, chunks, cases, args.k)))
            print(f"\nby cutoff\n{format_sweep(sweep_cutoffs(search, chunks, cases, CUTOFFS, args.k))}")
    except (LLMError, LoaderError, ValueError, OSError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
