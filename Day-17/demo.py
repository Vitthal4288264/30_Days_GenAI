"""RAG chat with citations. Usage: python demo.py ["question" "follow-up" ...] [--provider ollama] [--docs folder]

Without --provider nothing is sent anywhere: a stand-in, which is not a model, repeats the top source
and cites it. That shows the retrieval, the history and the citations, not the quality of an answer.
"""

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))  # run from this folder without installing

from genai30.llm.client import PROVIDERS, ChatClient, LLMError
from genai30.rag import (Document, Embedder, LoaderError, RagChat, VectorStore, chunk_document, chunk_documents,
                         format_answer, hash_embedder, load_directory)

DOCS = {
    "billing.md": "# Billing\n\n## Refunds\n\nA refund takes five working days to reach your card.\n\n"
                  "## Invoices\n\nAn invoice is sent by email on the first day of each month.",
    "setup.md": "# Setup\n\n## Install\n\nInstall the tool with pip inside a virtual environment.\n\n"
                "## Update\n\nRun pip with the upgrade flag to get a new version.",
}
FOLLOW_UPS = ["how long does a refund take", "is that faster at weekends", "how do I install the tool"]
FRESH = ["what is the weather in Oslo", "can I get my money back"]
STOP_WORDS = frozenset("a an and are at be by can do does for from get how i in is it my of on or that the to "
                       "what when which will with you your".split())


def content_word_embedder() -> Embedder:
    """``hash_embedder`` without common words, so a shared "the" does not make two texts look related."""
    base = hash_embedder()

    def embed(texts):
        return base.embed([" ".join(w for w in re.findall(r"\w+", t.casefold()) if w not in STOP_WORDS) for t in texts])

    return Embedder("hash-content-words", embed)


def stand_in(url, headers, payload):
    """A transport in place of a model: the last paragraph of source S1, cited."""
    prompt = payload["messages"][-1]["content"]
    first = re.search(r'<source id="S1"[^>]*>\n(.*?)\n</source>', prompt, re.DOTALL).group(1)
    return {"choices": [{"message": {"content": f"{first.split(chr(10) * 2)[-1]} [S1]"}}]}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("questions", nargs="*", help="asked in order, as one conversation")
    parser.add_argument("--provider", choices=sorted(PROVIDERS), help="use a real model (<PROVIDER>_MODEL)")
    parser.add_argument("--docs", help="a folder of your own documents instead of the two samples")
    args = parser.parse_args(argv)
    try:
        client = (ChatClient(args.provider) if args.provider
                  else ChatClient("ollama", model="offline-stand-in", transport=stand_in))
        store = VectorStore(content_word_embedder())
        if args.docs:
            store.index(chunk_documents(load_directory(args.docs), "heading", size=800))
        else:
            for source, text in DOCS.items():
                store.index(chunk_document(Document(text, source), "heading", size=300, overlap=0))
        chat = RagChat(store, client, min_score=0.1)  # a cutoff that suits this embedder, not others
        for question in args.questions or FOLLOW_UPS:
            print(f"\n? {question}\n{format_answer(chat.ask(question))}")
        if not args.questions:
            for question in FRESH:
                chat.reset()
                print(f"\n? {question}   (new conversation)\n{format_answer(chat.ask(question))}")
    except (LLMError, LoaderError, ValueError, OSError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
