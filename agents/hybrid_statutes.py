"""Local BM25 + dense retrieval and a bounded topic-graph expansion."""
from collections import Counter
from math import log
from pathlib import Path
import re

import numpy as np

from agents.citation_verifier_agent import in_force, citation_key
from agents.statute_catalog import CATALOG, PREDECESSOR


def tokens(text):
    for part in re.findall(r"[\u4e00-\u9fff]+|[a-z0-9]+", text.lower()):
        if part.isascii() or len(part) == 1:
            yield part
        else:
            yield from (part[i:i + 2] for i in range(len(part) - 1))


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-10)


def load_local_models(encoder_dir="", reranker_dir=""):
    """Opt in to locally provisioned checkpoints. Never fetch models at request time."""
    if not encoder_dir and not reranker_dir:
        return None, None
    from sentence_transformers import SentenceTransformer, CrossEncoder
    for path in (encoder_dir, reranker_dir):
        if path and not Path(path).is_dir():
            raise ValueError("请提供已下载的模型目录")
    return (SentenceTransformer(encoder_dir, local_files_only=True) if encoder_dir else None,
            CrossEncoder(reranker_dir, local_files_only=True) if reranker_dir else None)


class HybridStatutes:
    def __init__(self, as_of, catalog=CATALOG, encoder=None, reranker=None):
        self.as_of = as_of
        self.encoder, self.reranker = encoder, reranker
        self.docs = [p.document() for p in catalog if in_force(p.document()["metadata"], as_of)]
        self.by_title = {d["metadata"]["title"]: i for i, d in enumerate(self.docs)}
        if len(self.by_title) != len(self.docs):
            raise ValueError("同一法条存在重叠版本")
        self.texts = [d["metadata"]["title"] + " " + d["text"] for d in self.docs]
        self.counts = [Counter(tokens(s)) for s in self.texts]
        df = Counter(t for row in self.counts for t in row)
        self.idf = {t: log(1 + (len(self.docs) - f + .5) / (f + .5)) for t, f in df.items()}
        self.avg = sum(map(sum, (c.values() for c in self.counts))) / max(1, len(self.docs)) or 1
        if self.docs:
            if encoder is not None:
                vectors = encoder.encode(self.texts)
            else:
                matrix = np.array([self._tfidf(c) for c in self.counts])
                # Bound the factorization cost for longer local acts.
                sample = matrix
                if len(matrix) > 64:
                    omega = np.random.default_rng(42).normal(size=(matrix.shape[1], 24))
                    basis, _ = np.linalg.qr(matrix @ omega)
                    sample = basis.T @ matrix
                _, _, vt = np.linalg.svd(sample, full_matrices=False)
                self.projection = vt[:min(12, max(1, len(self.docs) - 1))].T
                vectors = matrix @ self.projection
            self.vectors = unit(np.asarray(vectors))

    def _tfidf(self, counts):
        return np.array([counts[t] * w for t, w in self.idf.items()])

    def _bm25(self, query, doc):
        bias = 1.5 * (.25 + .75 * sum(doc.values()) / self.avg)
        return sum(self.idf[t] * doc[t] * 2.5 / (doc[t] + bias) for t in query if t in doc)

    def search_hybrid(self, query, top_k=8):
        if not self.docs or not query.strip() or top_k <= 0:
            return []
        q = Counter(tokens(query))
        sparse = [self._bm25(q, c) for c in self.counts]
        embedding = (self.encoder.encode([query])[0] if self.encoder is not None
                     else self._tfidf(q) @ self.projection)
        dense = self.vectors @ unit(np.asarray(embedding))
        scores = Counter()
        for channel in (sparse, dense):
            order = sorted(range(len(channel)), key=lambda i: -channel[i])
            for rank, i in enumerate(order[:top_k * 2], 1):
                if channel[i] > 1e-6:
                    scores[i] += 1 / (60 + rank)
        seeds = [i for t, i in self.by_title.items() if t in query]
        paths = {}
        for i in seeds or [j for j, _ in scores.most_common(2)]:
            title = self.docs[i]["metadata"]["title"]
            for related in self.docs[i]["metadata"]["related"]:
                j = self.by_title.get(related)
                if j is not None:
                    paths.setdefault(j, []).append(title)
                    scores[j] += .004
        for i in seeds:
            scores[i] += .1
        candidates = [i for i, _ in scores.most_common(top_k * 3)]
        rerank = {}
        if self.reranker is not None and candidates:
            values = np.asarray(self.reranker.predict([(query, self.texts[i]) for i in candidates])).reshape(-1)
            if len(values) != len(candidates) or not np.all(np.isfinite(values)):
                raise ValueError("重排模型必须为每对输入返回一个有限分值")
            rerank = dict(zip(candidates, map(float, values)))
            candidates.sort(key=lambda i: -rerank[i])
        return [{**self.docs[i], "score": float(rerank.get(i, scores[i])),
                 "trace": {"bm25": round(sparse[i], 4), "dense": round(float(dense[i]), 4),
                           "via": paths.get(i, []), "rerank": rerank.get(i)}}
                for i in candidates[:top_k]]

    def research(self, state):
        requested = list(dict.fromkeys(t for claim in state.get("claims", []) for t in claim["legal_basis"]))
        for ref in state.get("references") or []:
            key = citation_key(ref["title"])
            title = f"{key[0]}第{key[1]}条" if key else ref["title"]
            if title not in requested:
                requested.append(title)
        query = state["case_description"] + " " + " ".join(requested)
        docs = self.search_hybrid(query, 6) if requested or state.get("case_type") != "其他" else []
        if requested:
            laws = {key[0] for title in requested if (key := citation_key(title))}
            if any(PREDECESSOR.get(title) in self.by_title for title in requested):
                laws.add("合同法")
            docs = [d for d in docs if d["metadata"]["law"] in laws]
        found = {d["metadata"]["title"] for d in docs}
        retries, history = [], []
        for title in requested:
            if title in found:
                continue
            retries.append(title)
            hit = self.by_title.get(title)
            if hit is not None:
                docs.append({**self.docs[hit], "trace": {"exact_retry": True}})
            elif PREDECESSOR.get(title) in self.by_title:
                old = PREDECESSOR[title]
                history.append({"requested": title, "related": old})
                if old not in found:
                    docs.append({**self.docs[self.by_title[old]], "trace": {"historical": True}})
        return {"mode": "retrieval", "success": True, "documents": docs, "retries": retries,
                "history": history, "requested": requested,
                "engine": "BM25 + " + ("SentenceTransformer" if self.encoder is not None else "LSA")
                          + " + RRF" + (" + CrossEncoder" if self.reranker is not None else "")}

    def run(self, state):
        # Restrict the query to this case. Failures must not silently become empty hits.
        return self.research(state)
