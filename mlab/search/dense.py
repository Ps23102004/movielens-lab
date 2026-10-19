"""Dense retrieval through a local Ollama embedding model. No cloud calls; vectors cached on disk; fails soft."""
import hashlib
import http.client
import json
import logging
import urllib.request
from pathlib import Path

import numpy as np

from mlab.search.base import BaseSearcher

log = logging.getLogger(__name__)
QUERY_PREFIX = "Instruct: Given a movie search query, retrieve movies that match it\nQuery: "


class EmbedUnavailable(RuntimeError):
    pass


class OllamaEmbedder:
    def __init__(self, model: str = "qwen3-embedding:0.6b", url: str = "http://localhost:11434", timeout: float = 120.0,
                 batch: int = 64):
        self.model, self.url, self.timeout, self.batch = model, url.rstrip("/"), timeout, batch

    def embed(self, texts: list[str]) -> np.ndarray:
        out = []
        for i in range(0, len(texts), self.batch):
            req = urllib.request.Request(f"{self.url}/api/embed", method="POST", headers={"Content-Type": "application/json"},
                                         data=json.dumps({"model": self.model, "input": texts[i:i + self.batch]}).encode())
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    out.extend(json.load(r)["embeddings"])
            except (OSError, ValueError, KeyError, TypeError, http.client.HTTPException) as e:
                # URLError/timeout/refused are OSError; bad JSON is ValueError; IncompleteRead is only an HTTPException; a JSON null is TypeError
                raise EmbedUnavailable(str(e)) from e
        if len(out) != len(texts):
            raise EmbedUnavailable("embedding count mismatch")
        v = np.asarray(out, dtype=np.float32)
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)


class DenseSearcher(BaseSearcher):
    name = "dense"

    def __init__(self, embedder=None, cache_dir: str | Path | None = None, **kw):
        super().__init__(**kw)
        self.embedder = embedder or OllamaEmbedder()
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.matrix: np.ndarray | None = None
        self._qcache: dict[str, np.ndarray] = {}

    @property
    def available(self) -> bool:
        return self.matrix is not None

    def _doc(self, m) -> str:
        tags = list(dict.fromkeys(t.casefold() for t in self.tags.get(m.item, [])))[:15]
        return f"{m.title}. Genres: {', '.join(m.genres)}." + (f" Tags: {', '.join(tags)}." if tags else "")

    def _build(self) -> None:
        docs = [self._doc(m) for m in self.movies]
        model = getattr(self.embedder, "model", "custom")
        path = None
        if self.cache_dir:
            key = hashlib.sha1((model + "\n" + "\n".join(docs)).encode()).hexdigest()[:16]
            path = self.cache_dir / f"emb-{model.replace(':', '_').replace('/', '_')}-{key}.npy"
            if path.exists():
                try:
                    cached = np.load(path)
                except (ValueError, OSError, EOFError) as e:  # truncated/garbage cache file: re-embed and overwrite it
                    log.warning("ignoring unreadable embedding cache %s (%s)", path, e)
                else:
                    if cached.ndim == 2 and len(cached) == len(docs):
                        self.matrix = cached
                        return
                    log.warning("ignoring embedding cache %s with shape %s", path, cached.shape)
        try:
            self.matrix = self.embedder.embed(docs) if docs else np.zeros((0, 1), dtype=np.float32)
        except EmbedUnavailable as e:
            log.warning("dense index unavailable (%s); dense search returns nothing", e)
            self.matrix = None
            return
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, self.matrix)

    def _ranked(self, query: str, depth: int) -> list[int]:
        if self.matrix is None:
            return []
        p = self._parsed(query)
        if p.empty:
            return []
        try:
            if query not in self._qcache:
                self._qcache[query] = self.embedder.embed([QUERY_PREFIX + query])[0]
        except EmbedUnavailable as e:
            log.warning("query embedding failed (%s)", e)
            return []
        order = np.argsort(-(self.matrix @ self._qcache[query]), kind="stable")
        m = self._mask(p)[order]
        order = np.concatenate([order[m], order[~m]])  # filtered matches first, then the rest by similarity
        return [int(i) for i in self.ids[order[:depth]]]
