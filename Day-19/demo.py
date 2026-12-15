"""Compare plain retrieval with query expansion, fusion and re-ranking.
Usage: python demo.py [--k 3] [--docs folder --golden file.jsonl] [--provider ollama]

Without --provider nothing is sent anywhere. The "model" is then a scripted stand-in that knows a few
synonyms, and the embedder only matches shared words. So the numbers show what each step does; they are not a benchmark.
"""

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))  # run from this folder without installing

from genai30.llm.client import PROVIDERS, ChatClient, LLMError
from genai30.rag import (AdvancedRetriever, Case, Document, Embedder, LoaderError, Passage, VectorStore, api_embedder,
                         chunk_document, chunk_documents, evaluate, hash_embedder, llm_scorer, load_directory,
                         load_golden, overlap_scorer, rewrite_query)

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
STOP_WORDS = frozenset("a an and are at be by can do does for from get how i in is it my of on or that the to "
                       "what when which will with you your".split())
# what the scripted model "knows": words people use -> words these documents use
THESAURUS = {"money back": "refund", "switch to another": "change your", "latest version": "new version upgrade",
             "forgot": "forget reset"}


def content_word_embedder() -> Embedder:
    """``hash_embedder`` without common words, so a shared "the" does not make two texts look related."""
    base = hash_embedder()

    def embed(texts):
        return base.embed([" ".join(w for w in re.findall(r"\w+", t.casefold()) if w not in STOP_WORDS) for t in texts])

    return Embedder("hash-content-words", embed)


def scripted_model(url, headers, payload):
    """Stands in for a chat model: rewrites a follow-up by hand and answers an expansion with the thesaurus."""
    system, last = payload["messages"][0]["content"], payload["messages"][-1]["content"]
    if system.startswith("Rewrite"):
        reply = "how long does a refund take" if "how long does it take" in last else last.rsplit(": ", 1)[-1]
    else:
        question = last.split("Question: ", 1)[-1]
        phrased = next((question.replace(old, new) for old, new in THESAURUS.items() if old in question), None)
        reply = json.dumps([phrased] if phrased else [])
    return {"choices": [{"message": {"content": reply}}]}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--k", type=int, default=3, help="how many hits are scored (default 3)")
    parser.add_argument("--docs", help="a folder of your own documents (needs --golden)")
    parser.add_argument("--golden", help="your own golden set, one JSON case per line (needs --docs)")
    parser.add_argument("--provider", choices=sorted(PROVIDERS), help="use a real model and real embeddings "
                        "(<PROVIDER>_MODEL, <PROVIDER>_EMBED_MODEL)")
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
        client = ChatClient(args.provider) if args.provider else ChatClient("ollama", model="scripted", transport=scripted_model)
        store = VectorStore(api_embedder(args.provider) if args.provider else content_word_embedder())
        store.index(chunks)
        scorer = llm_scorer(client) if args.provider else overlap_scorer
        k = args.k
        setups = [("vector search only", AdvancedRetriever(store, k=k)),
                  ("+ expansion and fusion", AdvancedRetriever(store, client, k=k, expansions=1)),
                  ("+ re-rank only", AdvancedRetriever(store, scorer=scorer, k=k)),
                  ("+ expansion, fusion, re-rank", AdvancedRetriever(store, client, scorer, k=k, expansions=1)),
                  ("  same, min_score 0.2", AdvancedRetriever(store, client, scorer, k=k, expansions=1, min_score=0.2))]
        print(f"{len(chunks)} chunks, {len(cases)} questions, k={k}, model: {'real' if args.provider else 'scripted'}\n")
        print(f"{'setup':32}recall@{k}   MRR  nDCG  false alarms")
        for name, retriever in setups:
            report = evaluate(retriever, chunks, cases, k)
            alarms = f"{len(report.false_alarms)}/{report.unanswerable}" if report.unanswerable else "n/a"
            print(f"{name:32}{report.mean('recall'):6.2f}{report.mean('rr'):7.2f}{report.mean('ndcg'):6.2f}  {alarms:>12}")
        question = cases[min(1, len(cases) - 1)].question
        retriever = setups[3][1]
        hits = retriever(question)
        print(f"\nOne question through the full pipeline: {question!r}")
        print(f"  vector search alone: {[h.chunk.id for h in store.search(question, k) if h.score > 0] or 'nothing'}")
        print(f"  queries searched:    {retriever.queries}")
        print(f"  after re-ranking:    {[(h.chunk.id, round(h.score, 2)) for h in hits]}")
        print("\nA follow-up rewritten from the conversation:")
        history = [("what is a refund", "Money returned to your card.")]
        print(f"  'how long does it take?' -> {rewrite_query(client, 'how long does it take?', history)!r}")
    except (LLMError, LoaderError, ValueError, OSError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
