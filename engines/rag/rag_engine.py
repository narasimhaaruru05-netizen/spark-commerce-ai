import os
import numpy as np
from rank_bm25 import BM25Okapi

EMBED_MODEL_NAME = os.getenv("RAG_EMBED_MODEL", "all-MiniLM-L6-v2")
DISABLE_DENSE = os.getenv("RAG_DISABLE_DENSE", "0").lower() in {"1", "true", "yes"}

class RagEngine:
    def __init__(self, docs=None):
        self.docs = docs or []
        self.bm25 = None
        self.model = None
        self.index = None
        self.embeddings = None
        self._dense_loaded = False
        self._build_bm25()

    def _build_bm25(self):
        tokenized = [d.lower().split() for d in self.docs] if self.docs else [[""]]
        self.bm25 = BM25Okapi(tokenized)

    def _ensure_dense_loaded(self):
        if self._dense_loaded or DISABLE_DENSE or not self.docs:
            return
        import faiss
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(EMBED_MODEL_NAME, device="cpu")
        emb = self.model.encode(self.docs, normalize_embeddings=True, show_progress_bar=False)
        self.embeddings = np.asarray(emb, dtype="float32")
        self.index = faiss.IndexFlatIP(self.embeddings.shape[1])
        self.index.add(self.embeddings)
        self._dense_loaded = True

    def search(self, question: str, top_k: int = 3):
        tokens = question.lower().split()
        bm25_raw = np.asarray(self.bm25.get_scores(tokens), dtype="float32")
        max_bm25 = float(bm25_raw.max()) if bm25_raw.size else 0.0
        bm25_scores = bm25_raw / max_bm25 if max_bm25 > 0 else np.zeros_like(bm25_raw)

        try:
            self._ensure_dense_loaded()
        except Exception:
            self._dense_loaded = False

        if self._dense_loaded and self.index is not None:
            q_emb = np.asarray(
                self.model.encode([question], normalize_embeddings=True, show_progress_bar=False),
                dtype="float32",
            )
            vec_scores, _ = self.index.search(q_emb, len(self.docs))
            vec_scores = np.asarray(vec_scores[0], dtype="float32")
            hybrid_scores = 0.65 * vec_scores + 0.35 * bm25_scores
            retriever = "hybrid_faiss_bm25"
        else:
            hybrid_scores = bm25_scores
            retriever = "bm25_fallback"

        top_idx = np.argsort(hybrid_scores)[::-1][:top_k]
        return {"retriever": retriever, "indices": top_idx.tolist(), "scores": hybrid_scores[top_idx].tolist()}

class HybridRAGEngine(RagEngine):
    pass
