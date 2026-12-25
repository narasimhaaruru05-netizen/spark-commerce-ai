import os
import time
import numpy as np
import faiss
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

DOCS_DIR = "data/docs"
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"


class HybridRAGEngine:
    def __init__(self, docs_dir: str = DOCS_DIR):
        self.docs_dir = docs_dir
        self.chunks = []
        self.model = None
        self.index = None
        self.bm25 = None
        self._load_and_index()

    def _chunk_markdown(self, text: str, source: str):
        sections = text.split("\n## ")
        results = []
        for i, sec in enumerate(sections):
            clean = sec.strip()
            if not clean:
                continue
            if i > 0:
                clean = "## " + clean
            lines = clean.splitlines()
            title = lines[0].lstrip("#").strip() if lines else source
            results.append({
                "source": source,
                "section": title,
                "content": clean,
            })
        return results

    def _load_and_index(self):
        if not os.path.exists(self.docs_dir):
            return

        for fname in sorted(os.listdir(self.docs_dir)):
            if fname.endswith((".md", ".txt")):
                fpath = os.path.join(self.docs_dir, fname)
                with open(fpath, "r", encoding="utf-8") as f:
                    text = f.read()
                self.chunks.extend(self._chunk_markdown(text, fname))

        if not self.chunks:
            return

        corpus = [c["content"] for c in self.chunks]

        # 1. BM25 Lexical Index
        tokenized = [doc.lower().split() for doc in corpus]
        self.bm25 = BM25Okapi(tokenized)

        # 2. FAISS Dense Vector Index
        self.model = SentenceTransformer(EMBED_MODEL_NAME)
        embeddings = self.model.encode(corpus, normalize_embeddings=True)
        embeddings = np.array(embeddings, dtype="float32")
        self.index = faiss.IndexFlatIP(embeddings.shape[1])
        self.index.add(embeddings)

    def query(self, question: str, top_k: int = 2):
        start = time.time()
        if not self.chunks:
            return {
                "question": question,
                "answer": "No operational documents are indexed yet.",
                "citations": [],
                "latency_ms": 0.0,
            }

        # Dense scores (FAISS cosine similarity)
        q_emb = self.model.encode([question], normalize_embeddings=True)
        q_emb = np.array(q_emb, dtype="float32")
        dense_scores, _ = self.index.search(q_emb, len(self.chunks))
        dense_scores = dense_scores[0]

        # Wait—align scores by chunk index using direct dot product
        corpus_embs = self.model.encode([c["content"] for c in self.chunks], normalize_embeddings=True)
        vec_scores = np.dot(corpus_embs, q_emb[0])

        # BM25 scores (normalized 0-1)
        bm25_raw = self.bm25.get_scores(question.lower().split())
        max_bm25 = max(bm25_raw) if max(bm25_raw) > 0 else 1.0
        bm25_scores = bm25_raw / max_bm25

        # Hybrid score: 65% semantic + 35% lexical
        hybrid_scores = 0.65 * vec_scores + 0.35 * bm25_scores
        top_indices = np.argsort(hybrid_scores)[::-1][:top_k]

        citations = []
        answer_parts = []
        for idx in top_indices:
            chunk = self.chunks[idx]
            score = round(float(hybrid_scores[idx]), 4)
            citations.append({
                "source": chunk["source"],
                "section": chunk["section"],
                "relevance_score": score,
                "excerpt": chunk["content"],
            })
            answer_parts.append(chunk["content"])

        latency_ms = round((time.time() - start) * 1000, 2)
        synthesized = (
            f"Based on the Spark Commerce AI knowledge base ({citations[0]['section']}):\n\n"
            + "\n\n---\n\n".join(answer_parts)
        )

        return {
            "question": question,
            "answer": synthesized,
            "citations": citations,
            "retriever": "hybrid_faiss_bm25",
            "latency_ms": latency_ms,
        }