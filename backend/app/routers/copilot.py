from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from engines.rag.rag_engine import HybridRAGEngine

router = APIRouter(prefix="/copilot", tags=["Engine 3: Production RAG Copilot"])

rag_engine = HybridRAGEngine()


class AskRequest(BaseModel):
    question: str = Field(..., example="When should a transaction be blocked as HIGH fraud risk?")
    top_k: int = Field(2, ge=1, le=5, example=2)


@router.get("/status")
def copilot_status():
    return {
        "status": "online",
        "indexed_chunks": len(rag_engine.chunks),
        "retriever": "hybrid_faiss_bm25",
    }


@router.post("/ask")
def ask_copilot(req: AskRequest):
    try:
        return rag_engine.query(req.question, top_k=req.top_k)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))