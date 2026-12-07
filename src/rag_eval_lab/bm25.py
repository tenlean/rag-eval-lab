"""BM25 keyword search (R4.2).

BM25 scores a document for a query by adding up, for each query word it
contains:

    idf(word) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * doc_length / average_length))

- `tf` is how often the word appears in the document. Its effect saturates:
  the tenth occurrence adds much less than the first. `k1` controls how fast.
- `idf` rewards rare words: a word found in few documents says more about
  them than a word found in most.
- `b` normalizes for length, so long documents don't win just by containing
  more words.

This uses Lucene's IDF, `ln(1 + (N - n + 0.5) / (n + 0.5))`, which stays
positive even for words found in more than half the documents. Robertson's
original version goes negative there, which is a real problem in small corpora.
See docs/decisions/005-bm25-and-hybrid-fusion.md.
"""

import math
import re
from collections import Counter

from rag_eval_lab.models import ScoredChunkId

_WORD = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    """Lowercase words and numbers. No stemming and no stop-word removal."""
    return _WORD.findall(text.lower())


class BM25Index:
    """An in-memory inverted index: for each word, the documents containing it and how often."""

    def __init__(self, documents: list[tuple[str, str]], k1: float, b: float) -> None:
        """`documents` are (chunk ID, text) pairs."""
        self._ids = [doc_id for doc_id, _ in documents]
        self._k1 = k1
        self._b = b
        self._lengths: list[int] = []
        self._postings: dict[str, dict[int, int]] = {}
        for position, (_, text) in enumerate(documents):
            terms = tokenize(text)
            self._lengths.append(len(terms))
            for term, count in Counter(terms).items():
                self._postings.setdefault(term, {})[position] = count
        self._average_length = sum(self._lengths) / len(self._lengths) if self._lengths else 0.0

    def idf(self, term: str) -> float:
        document_count = len(self._ids)
        containing = len(self._postings.get(term, {}))
        return math.log(1 + (document_count - containing + 0.5) / (containing + 0.5))

    def search(self, query: str, k: int) -> list[ScoredChunkId]:
        """The k best-scoring chunks, best first.

        Each distinct query word counts once, so repeating a word in the query
        doesn't change the ranking. Chunks that share no word with the query
        score 0 and are left out, so fewer than k results can come back.
        """
        scores: dict[int, float] = {}
        for term in set(tokenize(query)):
            idf = self.idf(term)
            for position, term_frequency in self._postings.get(term, {}).items():
                scores[position] = scores.get(position, 0.0) + idf * self._saturate(
                    term_frequency, self._lengths[position]
                )
        ranked = sorted(scores, key=lambda position: (-scores[position], self._ids[position]))
        return [ScoredChunkId(self._ids[position], scores[position]) for position in ranked[:k]]

    def _saturate(self, term_frequency: int, length: int) -> float:
        length_ratio = length / self._average_length
        normalizer = self._k1 * (1 - self._b + self._b * length_ratio)
        return term_frequency * (self._k1 + 1) / (term_frequency + normalizer)
