"""Finds the knowledge-base articles most relevant to a customer's question.

RAG as taught: index once up front, then at query time take the top few matches (not the whole knowledge base).
Matching here is by weighted shared words (rare words count more), built once when the index is created."""

import math
import re
from dataclasses import dataclass
from pathlib import Path

from deskguard.cluster_detector import STOPWORDS, _stem

MIN_WORD_LENGTH = 3  # shorter than ticket clustering on purpose: PDF, VAT, SSO and API decide which article fits
KB_DIR = Path(__file__).resolve().parents[2] / "data" / "kb"


@dataclass(frozen=True)
class Article:
    id: str
    title: str
    text: str


def _words(text: str) -> set[str]:
    return {_stem(word) for word in re.findall(r"[a-z]+", text.lower()) if len(word) >= MIN_WORD_LENGTH and word not in STOPWORDS}


def load_articles(kb_dir: Path = KB_DIR) -> list[Article]:
    articles = []
    for path in sorted(kb_dir.glob("kb-*.md")):
        _, header, body = path.read_text(encoding="utf-8").split("---", 2)
        fields = dict(line.split(":", 1) for line in header.strip().splitlines())
        articles.append(Article(id=fields["id"].strip(), title=fields["title"].strip(), text=body.strip()))
    return articles


class KbIndex:
    def __init__(self, articles: list[Article]) -> None:
        self.articles = {article.id: article for article in articles}
        self._words = {article.id: _words(f"{article.title} {article.text}") for article in articles}
        document_frequency: dict[str, int] = {}
        for words in self._words.values():
            for word in words:
                document_frequency[word] = document_frequency.get(word, 0) + 1
        self._weight = {word: math.log(1 + len(articles) / count) for word, count in document_frequency.items()}

    def search(self, question: str, top_k: int = 2) -> list[Article]:
        """The best-matching articles, best first; an article that shares no word with the question is never returned."""
        asked = _words(question)
        scored = [(sum(self._weight[word] for word in asked & words), article_id) for article_id, words in self._words.items()]
        best = sorted((item for item in scored if item[0] > 0), key=lambda item: (-item[0], item[1]))[:top_k]
        return [self.articles[article_id] for _, article_id in best]
