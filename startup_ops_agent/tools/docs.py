"""search_knowledge: retrieve from the policy and runbook documents.

A small BM25-flavoured retriever over Markdown split on `##` headings. No embeddings, no
vector store, no network. It is good enough to answer "what is the refund limit" from five
documents and it is fully deterministic, which the evals need.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

from ..errors import ToolError
from .registry import ToolContext, ToolSpec

_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    """a an and are as at be by can could do does for from has have how i if in into is it
    its of on or our should so than that the their them there these this to us was we what
    when where which who why will with you your""".split()
)


def _tokens(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS and len(t) > 1]


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    title: str
    section: str
    text: str
    tokens: tuple[str, ...]

    @property
    def citation(self) -> str:
        return f"{self.doc_id}#{self.section}"


def load_chunks(data_dir: Path) -> list[Chunk]:
    knowledge_dir = Path(data_dir) / "knowledge"
    if not knowledge_dir.is_dir():
        raise ToolError("knowledge_unavailable", f"No knowledge directory at {knowledge_dir}.")
    chunks: list[Chunk] = []
    for path in sorted(knowledge_dir.glob("*.md")):
        raw = path.read_text(encoding="utf-8")
        title = path.stem.replace("_", " ")
        lines = raw.splitlines()
        if lines and lines[0].startswith("# "):
            title = lines[0][2:].strip()
        section = "intro"
        buffer: list[str] = []
        for line in lines[1:]:
            if line.startswith("## "):
                _flush(chunks, path, title, section, buffer)
                section = _slug(line[3:].strip())
                buffer = []
            else:
                buffer.append(line)
        _flush(chunks, path, title, section, buffer)
    return chunks


def _slug(heading: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", heading.lower()).strip("-") or "section"


def _flush(chunks: list[Chunk], path: Path, title: str, section: str, buffer: list[str]) -> None:
    text = "\n".join(buffer).strip()
    if not text:
        return
    # the heading carries signal, so it is weighted into the term counts
    heading_tokens = _tokens(section.replace("-", " ")) * 2 + _tokens(title)
    chunks.append(
        Chunk(
            doc_id=path.name,
            title=title,
            section=section,
            text=text,
            tokens=tuple(_tokens(text)) + tuple(heading_tokens),
        )
    )


def search(query: str, chunks: list[Chunk], k: int = 3) -> list[tuple[float, Chunk]]:
    """BM25 over the chunks. Deterministic, no embeddings, no index to rebuild."""
    terms = sorted(set(_tokens(query)))
    if not terms:
        raise ToolError("empty_query", "The search query has no searchable words.")
    total = len(chunks)
    average_length = sum(len(chunk.tokens) for chunk in chunks) / total
    doc_freq = {term: sum(1 for chunk in chunks if term in chunk.tokens) for term in terms}
    k1, b = 1.2, 0.75
    scored: list[tuple[float, Chunk]] = []
    for chunk in chunks:
        length = max(len(chunk.tokens), 1)
        score = 0.0
        for term in terms:
            tf = chunk.tokens.count(term)
            if not tf:
                continue
            idf = math.log(1 + (total - doc_freq[term] + 0.5) / (doc_freq[term] + 0.5))
            score += idf * (tf * (k1 + 1)) / (
                tf + k1 * (1 - b + b * length / max(average_length, 1))
            )
        if score > 0:
            scored.append((round(score, 6), chunk))
    scored.sort(key=lambda pair: (-pair[0], pair[1].citation))
    return scored[:k]


def _handler(args: dict, ctx: ToolContext) -> dict:
    query = str(args["query"])
    k = int(args.get("k", 3))
    chunks = load_chunks(ctx.data_dir)
    hits = search(query, chunks, k=k)
    if not hits:
        return {
            "query": query,
            "results": [],
            "note": "No document matched. Say so instead of guessing.",
        }
    return {
        "query": query,
        "results": [
            {
                "citation": chunk.citation,
                "doc_id": chunk.doc_id,
                "title": chunk.title,
                "section": chunk.section,
                "text": chunk.text,
                "score": score,
            }
            for score, chunk in hits
        ],
    }


def build_doc_tools(ctx: ToolContext) -> list[ToolSpec]:
    return [
        ToolSpec(
            name="search_knowledge",
            description=(
                "Search the company policy and runbook documents (refund policy, email "
                "playbook, data handling rules, incident runbook, metric definitions). "
                "Returns the matching sections with a citation you can quote."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "minLength": 2,
                        "example": "refund limit without founder approval",
                    },
                    "k": {"type": "integer", "minimum": 1, "maximum": 5, "default": 3},
                },
                "required": ["query"],
                "additionalProperties": False,
            },
            risk="read",
            handler=_handler,
        )
    ]
