"""
Graph search: finds passages connected to a question, even when they share no words with it.

Names (people, teams, products, codes) and the passages that mention them form a graph.
The search starts from the names in the question and from the best vector and keyword hits,
then spreads along shared names (personalised PageRank), so a passage two steps away can
still be found.

The graph is built from the chunks BM25 already holds, so there is nothing extra to store,
and added or removed documents are reflected at once. Names are found with simple rules
rather than a language model, so a link means "mentioned together", not a typed relationship.
"""

import re
import threading
from collections import OrderedDict, defaultdict
from functools import lru_cache
from typing import Any, Dict, FrozenSet, Iterator, List, Optional, Tuple

import numpy as np
from scipy.sparse import csr_matrix

from app.ingestion.chunker import HierarchicalChunk

RESTART = 0.5        # how strongly the walk stays near its starting points
STEPS = 12
SEED_PASSAGES = 5    # top hits taken from each of the other searches
MAX_NAME_WORDS = 6
CACHED_WORKSPACES = 32

# Words that are capitalised for grammar, not because they are names
_COMMON = frozenset("""
a an the this that these those it its he she they we you i his her their our your my who whom whose what when where
which why how is are was were be been being am do does did has have had can could may might must shall should will would
in on at by for from to of with without within into onto over under after before during between through against about
and or but nor so yet if then than as while because although though since until unless also however therefore moreover
furthermore meanwhile instead each every all any both either neither some many most more few several other another such
no not only there here one two three four five six seven eight nine ten first second third last next new
section chapter page table figure note introduction overview summary document
january february march april may june july august september october november december
monday tuesday wednesday thursday friday saturday sunday
""".split())

_WORD = r"(?:[A-Z][\w&'’\-]*|\d+[A-Z][\w\-]*)"
_NAME = re.compile(rf"{_WORD}(?:(?:\s+(?:of|the|de|van|von)){{0,2}}\s+(?:{_WORD}|\d+))*")
_TOKEN = re.compile(r"[\w&\-]+")


def _normalise(name: str) -> str:
    return " ".join(_TOKEN.findall(re.sub(r"['’]s\b", "", name).lower()))


def _spans(tokens: List[str]) -> Iterator[Tuple[range, str]]:
    """Every run of up to MAX_NAME_WORDS words, longest first."""
    for size in range(MAX_NAME_WORDS, 0, -1):
        for start in range(len(tokens) - size + 1):
            yield range(start, start + size), " ".join(tokens[start:start + size])


@lru_cache(maxsize=50_000)
def names_in(text: str) -> FrozenSet[str]:
    """Names mentioned in a passage, in lower case."""
    found = set()
    for sentence in re.split(r"(?<=[.!?:;])\s+|\n+", text):
        for match in _NAME.finditer(sentence):
            words = match.group().split()
            # Drops grammar and dates in front of a name: "On 4 May the Checkout Service"
            while words and (_normalise(words[0]) in _COMMON or (
                words[0].isdigit() and len(words) > 1 and _normalise(words[1]) in _COMMON
            )):
                words.pop(0)
            while words and _normalise(words[-1]) in _COMMON:
                words.pop()
            if not words or len(words) > MAX_NAME_WORDS:
                continue
            name = _normalise(" ".join(words))
            # "Payment is due": one ordinary capitalised word opening a sentence is not evidence of a name
            opener = match.start() == 0 and len(words) == 1 and words[0][1:].islower() and words[0].isalpha()
            if len(name) > 1 and not name.isdigit() and not (opener and len(sentence.split()) > 3):
                found.add(name)
    return frozenset(found)


class _Graph:
    """Names and passages of one workspace."""

    def __init__(self, chunks: List[HierarchicalChunk]):
        self.chunks = chunks
        self.position = {c.chunk_id: i for i, c in enumerate(chunks)}
        known = set().union(*(names_in(c.child_text) for c in chunks))
        mentions: Dict[str, List[int]] = defaultdict(list)
        for i, chunk in enumerate(chunks):
            # A name recognised in one passage also counts where another writes it differently
            tokens = _normalise(chunk.child_text).split()
            for name in {n for _, n in _spans(tokens) if n in known}:
                mentions[name].append(i)
        self.names = list(mentions)
        self.name_index = {n: i for i, n in enumerate(self.names)}

        rows = [r for r, n in enumerate(self.names) for _ in mentions[n]]
        cols = [c for n in self.names for c in mentions[n]]
        # A name found everywhere says little about any one passage
        rarity = [np.log(1 + len(chunks) / len(mentions[n])) for n in self.names]
        links = csr_matrix(([rarity[r] for r in rows], (rows, cols)), shape=(len(self.names), len(chunks)))
        self.rarity = np.array(rarity)
        self.links = links
        self.to_chunks = _share(links)           # name -> passages
        self.to_names = _share(links.T.tocsr())  # passage -> names

    def names_in_question(self, question: str) -> List[int]:
        """Known names in the question, longest first, whatever their capitalisation."""
        found, used = [], set()
        for span, name in _spans(_normalise(question).split()):
            if name in self.name_index and used.isdisjoint(span):
                found.append(self.name_index[name])
                used.update(span)
        return found


def _share(matrix: csr_matrix) -> csr_matrix:
    """Scales each row to add up to 1."""
    totals = np.asarray(matrix.sum(axis=1)).ravel()
    totals[totals == 0] = 1
    return csr_matrix(matrix.multiply(1 / totals[:, None]))


class GraphRetriever:
    """Searches the graph of names behind the BM25 index."""

    def __init__(self, sparse_retriever: Any):
        self.source = sparse_retriever
        self._graphs: "OrderedDict[str, _Graph]" = OrderedDict()
        self._built_from: Optional[list] = None
        self._lock = threading.Lock()

    def _graph(self, tenant_id: str) -> _Graph:
        with self._lock:
            chunks = self.source.chunks  # replaced, never edited, when documents change
            if chunks is not self._built_from:
                self._graphs.clear()
                self._built_from = chunks
            graph = self._graphs.get(tenant_id)
            if graph is None:
                graph = _Graph([c for c in chunks if c.metadata.get("tenant_id", "default") == tenant_id])
                self._graphs[tenant_id] = graph
                if len(self._graphs) > CACHED_WORKSPACES:
                    self._graphs.popitem(last=False)
            self._graphs.move_to_end(tenant_id)
            return graph

    def search(
        self,
        query: str,
        top_k: int = 20,
        tenant_id: str = "default",
        seed_lists: Tuple[List[Dict[str, Any]], ...] = (),
    ) -> List[Dict[str, Any]]:
        """
        Passages reached from the question's names and from the top of `seed_lists`
        (results of the other searches), best connected first. Each has a `path`:
        the names that lead to it.
        """
        graph = self._graph(tenant_id)
        if not graph.names:
            return []

        asked = graph.names_in_question(query)
        name_start, chunk_start = np.zeros(len(graph.names)), np.zeros(len(graph.chunks))
        name_start[asked] = graph.rarity[asked]
        for hits in seed_lists:
            for rank, hit in enumerate(hits[:SEED_PASSAGES]):
                position = graph.position.get(hit["chunk_id"])
                if position is not None:
                    chunk_start[position] += 1 / (rank + 1)
        if not name_start.any() and not chunk_start.any():
            return []
        # Names and seed passages each get half of the starting weight
        parts = [p for p in (name_start, chunk_start) if p.any()]
        for part in parts:
            part /= part.sum() * len(parts)

        names, passages = name_start.copy(), chunk_start.copy()
        for _ in range(STEPS):
            names, passages = (
                RESTART * name_start + (1 - RESTART) * (graph.to_names.T @ passages),
                RESTART * chunk_start + (1 - RESTART) * (graph.to_chunks.T @ names),
            )

        asked_set = set(asked)
        results = []
        for i in np.argsort(-passages, kind="stable")[:top_k]:
            if passages[i] <= 0:
                break
            chunk = graph.chunks[i]
            results.append({
                "chunk_id": chunk.chunk_id,
                "parent_id": chunk.parent_id,
                "score": float(passages[i]),
                "child_text": chunk.child_text,
                "parent_text": chunk.parent_text,
                "metadata": chunk.metadata,
                "path": self._path(graph, i, asked_set, names),
            })
        return results

    @staticmethod
    def _path(graph: _Graph, passage: int, asked: set, weight: np.ndarray) -> List[str]:
        """Shortest explanation: a name from the question, then the name linking it to this passage."""
        by_chunk = graph.to_names
        here = by_chunk.indices[by_chunk.indptr[passage]:by_chunk.indptr[passage + 1]]
        if not len(here):
            return []
        direct = [n for n in here if n in asked]
        if direct:
            return [graph.names[max(direct, key=lambda n: weight[n])]]
        for bridge in sorted(here, key=lambda n: -weight[n])[:5]:
            for other in graph.links[bridge].indices:
                shared = [n for n in by_chunk.indices[by_chunk.indptr[other]:by_chunk.indptr[other + 1]] if n in asked]
                if shared:
                    return [graph.names[max(shared, key=lambda n: weight[n])], graph.names[bridge]]
        return [graph.names[max(here, key=lambda n: weight[n])]]
