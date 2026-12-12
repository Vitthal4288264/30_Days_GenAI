"""Day 15: HTML to Markdown-like text, standard library only.

Headings become ``#`` lines, list items ``- `` lines, ``<pre>`` a fenced block and table cells ``a | b``; scripts
and styles are dropped. Keeping the headings is what lets the heading-aware chunker work on web pages.
"""

from __future__ import annotations

import re
from html.parser import HTMLParser

_SKIP = {"script", "style", "noscript", "template", "svg"}
_BLOCKS = {"p", "div", "section", "article", "header", "footer", "main", "aside", "nav", "ul", "ol", "table",
           "blockquote", "figure", "figcaption", "details", "summary", "form", "dl", "dt", "dd", "hr"}


class _HTMLToText(HTMLParser):
    """Headings become ``#`` lines, list items ``- `` lines, ``<pre>`` a fenced block, table cells ``a | b``."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.buf, self.title = "", ""
        self._skip = self._pre = self._cells = 0
        self._in_title = self._pre_fresh = False

    def _break(self, lines: int) -> None:
        self.buf = self.buf.rstrip(" \t")
        if self.buf:
            self.buf += "\n" * max(0, lines - (len(self.buf) - len(self.buf.rstrip("\n"))))

    def handle_starttag(self, tag, attrs) -> None:
        if tag in _SKIP:
            self._skip += 1
        elif tag == "title":
            self._in_title = True
        elif tag == "br":
            self.buf = self.buf.rstrip(" \t") + "\n"
        elif tag == "pre":
            self._break(2)
            self.buf, self._pre, self._pre_fresh = self.buf + "```\n", self._pre + 1, True
        elif len(tag) == 2 and tag[0] == "h" and tag[1] in "123456":
            self._break(2)
            self.buf += "#" * int(tag[1]) + " "
        elif tag == "li":
            self._break(1)
            self.buf += "- "
        elif tag == "tr":
            self._break(1)
            self._cells = 0
        elif tag in ("td", "th"):
            self.buf = self.buf.rstrip(" ") + (" | " if self._cells else "")
            self._cells += 1
        elif tag in _BLOCKS:
            self._break(2)

    def handle_endtag(self, tag) -> None:
        if tag in _SKIP:
            self._skip = max(0, self._skip - 1)
        elif tag == "title":
            self._in_title = False
        elif tag == "pre" and self._pre:
            self._pre -= 1
            if not self._pre:
                self.buf = self.buf.rstrip("\n") + "\n```"
                self._break(2)
        elif len(tag) == 2 and tag[0] == "h" and tag[1] in "123456" or tag in _BLOCKS:
            self._break(2)

    def handle_data(self, data) -> None:
        if self._skip:
            return
        if self._in_title:
            self.title = " ".join((self.title + " " + data).split())
        elif self._pre:
            if self._pre_fresh and data.startswith("\n"):  # a browser ignores the newline right after <pre>
                data = data[1:]
            self.buf, self._pre_fresh = self.buf + data, False
        else:
            data = re.sub(r"\s+", " ", data)
            self.buf += data.lstrip() if not self.buf or self.buf[-1].isspace() else data


def html_to_text(html: str) -> tuple[str, str]:
    """Return ``(text, title)``. Scripts and styles are dropped; links keep their text only."""
    parser = _HTMLToText()
    parser.feed(html)
    parser.close()
    return parser.buf.strip(), parser.title
