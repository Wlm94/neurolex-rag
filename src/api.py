import re
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import chromadb
import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer

from src.rag_engine import DEFAULT_MODEL, generate_rag_answer

ROOT_DIR = Path(__file__).resolve().parent.parent
CHROMA_DIR = ROOT_DIR / "data" / "chroma_db"
EMBEDDING_MODEL_NAME = "intfloat/multilingual-e5-small"
OLLAMA_TAGS_URL = "http://127.0.0.1:11434/api/tags"

state: dict = {
    "embedder": None,
    "chroma_client": None,
    "collection": None,
}

FRENCH_QUESTION_STARTERS = {
    "Quel", "Quelle", "Quels", "Quelles", "Qui", "Que", "Quoi", "Quand", "Où",
    "Pourquoi", "Comment", "Combien", "Selon", "Dans", "Sur", "Pour", "Par", "Les", "Des", "Une",
}


def get_or_attach_collection(client: chromadb.PersistentClient):
    """Attache automatiquement la collection existante contenant les chunks indexés."""
    cols = client.list_collections()
    if cols:
        non_empty = [c for c in cols if c.count() > 0]
        return non_empty[0] if non_empty else cols[0]
    return client.get_or_create_collection(
        name="neurolex_rag",
        metadata={"hnsw:space": "cosine"},
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    state["embedder"] = SentenceTransformer(EMBEDDING_MODEL_NAME)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    state["chroma_client"] = client
    state["collection"] = get_or_attach_collection(client)
    yield
    state.clear()


app = FastAPI(
    title="NeuroLex RAG API",
    description="API REST souveraine de recherche sémantique et génération RAG sur l'histoire de l'IA (1943–2024).",
    version="1.4.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=2)
    top_k: int = Field(default=8, ge=1, le=20)
    format_filter: Optional[str] = Field(default=None)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=2)
    model: str = Field(default=DEFAULT_MODEL)
    top_k: int = Field(default=8, ge=1, le=20)
    min_score: float = Field(default=0.79, ge=0.0, le=1.0)
    format_filter: Optional[str] = Field(default=None)


def _extract_entity_query(query: str) -> Optional[str]:
    """Extrait les noms propres, sigles et années pour renforcer la recherche cross-lingue."""
    tokens = re.findall(r"\b(?:[A-ZÀ-Ý][a-zA-ZÀ-ÿ0-9\-]+|[A-Z0-9\-]{2,}|\d{4})\b", query)
    filtered = [t for t in tokens if t not in FRENCH_QUESTION_STARTERS]
    if len(filtered) >= 2:
        return " ".join(dict.fromkeys(filtered))
    return None


def _run_chroma_query(text_query: str, n_results: int, where_clause: Optional[dict]) -> list[dict]:
    embedder: SentenceTransformer = state["embedder"]
    collection = state["collection"]
    query_vec = embedder.encode([f"query: {text_query}"], normalize_embeddings=True)[0].tolist()

    results = collection.query(
        query_embeddings=[query_vec],
        n_results=min(n_results, collection.count()),
        where=where_clause,
        include=["documents", "metadatas", "distances"],
    )

    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    dists = results.get("distances", [[]])[0]

    space = (collection.metadata or {}).get("hnsw:space", "cosine")
    passages = []
    for doc, meta, dist in zip(docs, metas, dists):
        d = float(dist)
        sim = (1.0 - (d / 2.0)) if space == "l2" else (1.0 - d)
        sim = max(0.0, min(1.0, sim))
        passages.append(
            {
                "fichier": meta.get("fichier", "inconnu"),
                "titre": meta.get("titre", meta.get("fichier", "inconnu")),
                "page": int(meta.get("page", 1)),
                "format": meta.get("format", ""),
                "url": meta.get("url", ""),
                "licence": meta.get("licence", ""),
                "score_similarite": round(sim, 4),
                "extrait": doc,
            }
        )
    return passages


def search_vector_store(query: str, top_k: int = 8, format_filter: Optional[str] = None) -> list[dict]:
    embedder = state.get("embedder")
    collection = state.get("collection")
    if embedder is None or collection is None or collection.count() == 0:
        return []

    where_clause = None
    if format_filter and format_filter.lower() != "tous":
        where_clause = {"format": format_filter.lower()}

    # 1. Recherche principale sur la phrase complète
    primary_hits = _run_chroma_query(query, n_results=top_k, where_clause=where_clause)

    # 2. Recherche ciblée sur les entités / auteurs / années (améliore le cross-lingue FR -> EN)
    merged: dict[tuple[str, int, str], dict] = {}
    for p in primary_hits:
        key = (p["fichier"], p["page"], p["extrait"][:80])
        merged[key] = p

    entity_q = _extract_entity_query(query)
    if entity_q:
        entity_hits = _run_chroma_query(entity_q, n_results=max(4, top_k // 2), where_clause=where_clause)
        for p in entity_hits:
            key = (p["fichier"], p["page"], p["extrait"][:80])
            if key not in merged or p["score_similarite"] > merged[key]["score_similarite"]:
                merged[key] = p

    ranked = sorted(merged.values(), key=lambda x: x["score_similarite"], reverse=True)
    return ranked[:top_k]


@app.get("/status")
def get_status():
    collection = state.get("collection")
    count = collection.count() if collection is not None else 0
    return {
        "status": "online",
        "embedding_model": EMBEDDING_MODEL_NAME,
        "collection": collection.name if collection is not None else None,
        "indexed_chunks": count,
    }


@app.get("/documents")
def list_indexed_documents():
    collection = state.get("collection")
    if collection is None or collection.count() == 0:
        return {"total_documents": 0, "documents": []}

    data = collection.get(include=["metadatas"])
    metas = data.get("metadatas", [])
    by_file: dict[str, dict] = {}
    for m in metas:
        fname = m.get("fichier", "inconnu")
        if fname not in by_file:
            by_file[fname] = {
                "fichier": fname,
                "titre": m.get("titre", fname),
                "format": m.get("format", ""),
                "url": m.get("url", ""),
                "licence": m.get("licence", ""),
                "chunks_count": 0,
            }
        by_file[fname]["chunks_count"] += 1

    docs_sorted = sorted(by_file.values(), key=lambda x: x["chunks_count"], reverse=True)
    return {"total_documents": len(docs_sorted), "documents": docs_sorted}


@app.get("/models")
def get_available_models():
    try:
        with httpx.Client(timeout=5.0) as client:
            resp = client.get(OLLAMA_TAGS_URL)
            resp.raise_for_status()
            models = [m["name"] for m in resp.json().get("models", [])]
            return {"models": models or [DEFAULT_MODEL]}
    except Exception:
        return {"models": [DEFAULT_MODEL, "mistral:7b", "qwen2.5:7b"]}


@app.post("/search")
def search_corpus(req: SearchRequest):
    passages = search_vector_store(req.query, top_k=req.top_k, format_filter=req.format_filter)
    return {"query": req.query, "total_results": len(passages), "passages": passages}


@app.post("/ask")
def ask_rag(req: AskRequest):
    t0 = time.time()
    passages = search_vector_store(req.question, top_k=req.top_k, format_filter=req.format_filter)
    try:
        result = generate_rag_answer(
            question=req.question,
            passages=passages,
            model=req.model,
            min_score=req.min_score,
        )
    except httpx.ConnectError:
        raise HTTPException(
            status_code=503,
            detail="Impossible de joindre Ollama sur 127.0.0.1:11434. Vérifie qu'Ollama est bien démarré.",
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Erreur lors de la génération RAG : {exc}")

    elapsed = round(time.time() - t0, 2)
    return {
        "question": req.question,
        "reponse": result["reponse"],
        "hors_corpus": result["hors_corpus"],
        "sources": result["sources"],
        "max_score": result["max_score"],
        "model_used": req.model,
        "elapsed_seconds": elapsed,
    }


@app.post("/index")
def reindex_corpus():
    from src.chunk_and_embed import main as run_chunk_embed
    from src.parse_corpus import main as run_parse

    run_parse()
    run_chunk_embed()
    client = state["chroma_client"]
    state["collection"] = get_or_attach_collection(client)
    return {"status": "indexed", "indexed_chunks": state["collection"].count()}


@app.delete("/reset")
def reset_collection():
    client = state["chroma_client"]
    collection = state["collection"]
    if client is not None and collection is not None:
        name = collection.name
        client.delete_collection(name)
        state["collection"] = client.get_or_create_collection(name=name, metadata={"hnsw:space": "cosine"})
    return {"status": "reset", "indexed_chunks": 0}