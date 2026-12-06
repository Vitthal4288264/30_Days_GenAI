"""Day 10: command line for the chat-template and tokenizer explorer.

    python -m genai30.hf.explore formats
    python -m genai30.hf.explore render --format llama3 --system "Be brief." --user "Hi"
    python -m genai30.hf.explore explain --format gemma "<bos><start_of_turn>user\\nHi<end_of_turn>"
    python -m genai30.hf.explore compare "Hello, world!" --bpe-corpus notes.txt

``--model`` swaps in a real tokenizer from the Hub or a local folder (``pip install -e .[templates]``).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Callable, Sequence

from .compare import (bpe_tokenizer, byte_tokens, char_tokens, compare, hf_render, hf_specials, load_tokenizer,
                      table, train_bpe, word_tokens)
from .qa import HFError, require
from .templates import FORMATS, TemplateError, explain, get_format, render


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m genai30.hf.explore", description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("formats", help="list the built-in chat formats and their control tokens")
    which = argparse.ArgumentParser(add_help=False)
    which.add_argument("--format", default="chatml", help=f"built-in format: {', '.join(FORMATS)} (default chatml)")
    which.add_argument("--model", help="use this Hub id or folder's own tokenizer and template instead")
    draw = commands.add_parser("render", parents=[which], help="turn messages into the prompt a model is given")
    draw.add_argument("--system", help="a system message")
    draw.add_argument("--user", help="a user message")
    draw.add_argument("--messages", help="a JSON file holding a list of {role, content} messages")
    draw.add_argument("--no-generation-prompt", action="store_true", help="leave out the start of the reply")
    draw.add_argument("--allow-special-text", action="store_true", help="allow control tokens inside the messages")
    draw.add_argument("--explain", action="store_true", help="show the prompt piece by piece")
    parse = commands.add_parser("explain", parents=[which], help="mark the control tokens in a prompt")
    parse.add_argument("text", help="the prompt, or - to read it from stdin")
    versus = commands.add_parser("compare", help="count the tokens of a text under several tokenizers")
    versus.add_argument("text", help="the text, or - to read it from stdin")
    versus.add_argument("--bpe-corpus", help="a UTF-8 file to train a small byte-pair encoder on")
    versus.add_argument("--merges", type=int, default=50, help="how many merges to learn (default 50)")
    versus.add_argument("--model", action="append", default=[], help="a real tokenizer; repeat for several")
    versus.add_argument("--show-tokens", action="store_true", help="print the pieces too")
    return parser


def _messages(args: argparse.Namespace) -> list[dict]:
    if args.messages:
        messages = json.loads(Path(args.messages).read_text("utf-8"))
        if not isinstance(messages, list):
            raise HFError("the messages file must hold a JSON list")
        return messages
    if not args.user:
        raise HFError("give --user (and maybe --system), or --messages FILE")
    return ([{"role": "system", "content": args.system}] if args.system else []) + [
        {"role": "user", "content": args.user}]


def main(argv: Sequence[str] | None = None, loader: Callable = load_tokenizer) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "formats":
            lines = [f"{f.name:<8}{' '.join(f.specials)}" for f in FORMATS.values()]
        elif args.command == "compare":
            text = sys.stdin.read() if args.text == "-" else args.text
            tokenizers = {"characters": char_tokens, "words": word_tokens, "utf-8 bytes": byte_tokens}
            if args.bpe_corpus:
                corpus = Path(args.bpe_corpus).read_text("utf-8")
                tokenizers[f"bpe ({args.merges} merges)"] = bpe_tokenizer(train_bpe(corpus, args.merges))
            for name in args.model:
                tokenizers[name] = loader(name).tokenize
            lines = [table(compare(text, tokenizers), args.show_tokens)]
        else:
            tokenizer = loader(args.model) if args.model else None
            tokens = hf_specials(tokenizer) if tokenizer else get_format(args.format).specials
            if args.command == "explain":
                text = sys.stdin.read() if args.text == "-" else args.text
                require(text)
            else:
                messages, generate = _messages(args), not args.no_generation_prompt
                text = (hf_render(tokenizer, messages, generate) if tokenizer else
                        render(messages, args.format, generate, args.allow_special_text))
            lines = [explain(text, tokens) if args.command == "explain" or args.explain else text]
    except (HFError, TemplateError, OSError, UnicodeError, ValueError) as err:  # ValueError covers bad JSON
        print(f"failed: {err}", file=sys.stderr)
        return 1
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
