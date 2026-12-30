import os, math, requests
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional

app = FastAPI(title="Legal Embedding API v2")
MODEL = os.getenv("MODEL_ID", "AdamLucek/ModernBERT-embed-base-legal-MRL")
HF_TOKEN = os.getenv("HF_TOKEN", "")
URL = f"https://router.huggingface.co/hf-inference/models/{MODEL}/pipeline/feature-extraction"

class EmbedRequest(BaseModel):
    text: Optional[str] = None
    texts: Optional[List[str]] = None

class SimilarityRequest(BaseModel):
    query: str
    documents: List[str]

def get_embeddings(texts):
    headers = {"Authorization": f"Bearer {HF_TOKEN}"} if HF_TOKEN else {}
    r = requests.post(URL, headers=headers, json={"inputs": texts, "options": {"wait_for_model": True}}, timeout=120)
    if r.status_code != 200:
        raise HTTPException(status_code=502, detail=r.text)
    data = r.json()
    # HF sometimes returns token-level vectors; mean-pool them
    out = []
    for item in data:
        if item and isinstance(item[0], list):
            dim = len(item[0])
            pooled = [sum(t[i] for t in item) / len(item) for i in range(dim)]
            out.append(pooled)
        else:
            out.append(item)
    return out

def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)); nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0

@app.get("/")
def root():
    return {"service": "Legal Embedding API v2", "model": MODEL, "docs": "/docs"}

@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL}

@app.post("/embed")
def embed(req: EmbedRequest):
    texts = req.texts or ([req.text] if req.text else None)
    if not texts:
        raise HTTPException(status_code=400, detail="Send 'text' or 'texts'")
    embs = get_embeddings(texts)
    return {"model": MODEL, "dimension": len(embs[0]), "embeddings": embs}

@app.post("/similarity")
def similarity(req: SimilarityRequest):
    embs = get_embeddings([req.query] + req.documents)
    scores = [{"document": d, "score": round(cosine(embs[0], e), 4)} for d, e in zip(req.documents, embs[1:])]
    return {"query": req.query, "results": sorted(scores, key=lambda x: x["score"], reverse=True)}
