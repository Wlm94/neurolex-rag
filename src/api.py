import csv
import time
from collections import Counter
from contextlib import asynccontextmanager
from pathlib import Path

import chromadb
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer

from src.chunk_and_embed import MODEL_NAME, build_chunks, encode_passages
from src.parse_corpus import (
    SOURCES_CSV,
    parse_docx,
    parse_html,
    parse_pdf,
    parse_txt,
)
from src.rag_engine import (
    DEFAULT_LLM_MODEL,
    generate_rag_answer,
    list_ollama_models,
)

CHROMA_DIR = Path("data/chroma_db")
COLLECTION_NAME = "neurolex_corpus"

# État global chargé une seule fois au démarrage du serveur
state: dict = {
    "model": None,
    "chroma_client": None,
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Charge le modèle d'embedding et la base ChromaDB au démarrage de l'API."""
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    state["model"] = SentenceTransformer(MODEL_NAME)
    state["chroma_client"] = chromadb.PersistentClient(path=str(CHROMA_DIR))
    yield
    state.clear()


app = FastAPI(
    title="NeuroLex RAG API",
    description="API REST d'indexation, de recherche sémantique et de génération RAG sur l'histoire de l'IA (1950–2024).",
    version="1.2.0",
    lifespan=lifespan,
)

# Autorise les appels depuis le futur front-end web (Étape 6)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class IndexRequest(BaseModel):
    raw_dir: str = Field(default="data/raw", description="Dossier contenant les documents bruts à indexer")
    chunk_size: int = Field(default=800, ge=100, le=4000)
    chunk_overlap: int = Field(default=150, ge=0, le=1000)
    reset: bool = Field(default=True, description="Réinitialiser la collection avant l'indexation")


class SearchRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=2,
        examples=["Quel score BLEU le modèle Transformer atteint-il sur WMT 2014 ?"],
        description="Question ou requête de recherche",
    )
    top_k: int = Field(default=5, ge=1, le=20, description="Nombre de passages à retourner")
    format_filter: str | None = Field(
        default=None,
        examples=[None],
        description="Filtre optionnel par format : pdf, html, docx ou txt (laisser null pour tout chercher)",
    )


class AskRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=3,
        examples=["Quel score BLEU le modèle Transformer atteint-il sur WMT 2014 ?"],
        description="Question en langage naturel posée au système RAG",
    )
    top_k: int = Field(default=5, ge=1, le=10, description="Nombre de passages injectés dans le contexte")
    model_name: str = Field(
        default=DEFAULT_LLM_MODEL,
        examples=["llama3.1:8b-instruct-q4_K_M", "qwen2.5:7b", "mistral:7b"],
        description="Nom du modèle Ollama local à utiliser",
    )
    min_score: float = Field(
        default=0.81,
        ge=0.0,
        le=1.0,
        description="Seuil minimal de similarité cosinus pour accepter un passage",
    )
    format_filter: str | None = Field(
        default=None,
        examples=[None],
        description="Filtre optionnel par format : pdf, html, docx ou txt",
    )


def load_metadata_map() -> dict[str, dict]:
    """Charge les métadonnées depuis sources.csv indexées par nom de fichier."""
    meta_map = {}
    if SOURCES_CSV.exists():
        with SOURCES_CSV.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                meta_map[row["fichier"].strip()] = {
                    "titre": row["titre"].strip(),
                    "url": row["url"].strip(),
                    "date_acces": row["date_acces"].strip(),
                    "licence": row["licence"].strip(),
                }
    return meta_map


@app.get("/status")
def get_status():
    """Vérifie l'état du serveur et le nombre de chunks indexés dans ChromaDB."""
    client: chromadb.PersistentClient = state["chroma_client"]
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    return {
        "status": "online",
        "embedding_model": MODEL_NAME,
        "collection": COLLECTION_NAME,
        "indexed_chunks": collection.count(),
    }


@app.get("/documents")
def list_indexed_documents():
    """Liste tous les documents stockés dans ChromaDB et leur nombre de chunks."""
    client: chromadb.PersistentClient = state["chroma_client"]
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    if collection.count() == 0:
        return {"total_documents": 0, "total_chunks": 0, "documents": []}

    data = collection.get(include=["metadatas"])
    counts = Counter()
    doc_info = {}

    for meta in data["metadatas"]:
        fname = meta["fichier"]
        counts[fname] += 1
        if fname not in doc_info:
            doc_info[fname] = {
                "fichier": fname,
                "titre": meta["titre"],
                "format": meta["format"],
                "url": meta["url"],
            }

    documents = [
        {**doc_info[fname], "nb_chunks": counts[fname]}
        for fname in sorted(doc_info.keys())
    ]
    return {
        "total_documents": len(documents),
        "total_chunks": collection.count(),
        "documents": documents,
    }


@app.get("/models")
def get_available_models():
    """Liste les modèles LLM locaux disponibles dans Ollama."""
    return {
        "default_model": DEFAULT_LLM_MODEL,
        "models": list_ollama_models(),
    }


@app.delete("/reset")
def reset_collection():
    """Supprime et recrée une collection vide dans ChromaDB."""
    client: chromadb.PersistentClient = state["chroma_client"]
    try:
        client.delete_collection(name=COLLECTION_NAME)
    except Exception:
        pass
    client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    return {"status": "reset", "collection": COLLECTION_NAME, "indexed_chunks": 0}


@app.post("/index")
def index_corpus(req: IndexRequest):
    """Exécute le pipeline complet : parsing -> chunking -> embeddings -> stockage ChromaDB."""
    t0 = time.time()
    folder = Path(req.raw_dir)
    if not folder.exists() or not folder.is_dir():
        raise HTTPException(status_code=404, detail=f"Dossier introuvable : {req.raw_dir}")

    meta_map = load_metadata_map()
    corpus = []

    for file_path in sorted(folder.iterdir()):
        if not file_path.is_file():
            continue
        ext = file_path.suffix.lower()
        if ext == ".pdf":
            sections = parse_pdf(file_path)
        elif ext == ".html":
            sections = parse_html(file_path)
        elif ext == ".docx":
            sections = parse_docx(file_path)
        elif ext == ".txt":
            sections = parse_txt(file_path)
        else:
            continue

        info = meta_map.get(
            file_path.name,
            {"titre": file_path.stem, "url": "", "date_acces": "", "licence": "Inconnue"},
        )
        corpus.append({
            "fichier": file_path.name,
            "titre": info["titre"],
            "url": info["url"],
            "date_acces": info["date_acces"],
            "licence": info["licence"],
            "format": ext.lstrip("."),
            "contenu": sections,
        })

    if not corpus:
        raise HTTPException(status_code=400, detail="Aucun document valide trouvé dans le dossier.")

    chunks = build_chunks(corpus, chunk_size=req.chunk_size, chunk_overlap=req.chunk_overlap)
    model: SentenceTransformer = state["model"]
    embeddings = encode_passages(model, chunks)

    client: chromadb.PersistentClient = state["chroma_client"]
    if req.reset:
        try:
            client.delete_collection(name=COLLECTION_NAME)
        except Exception:
            pass

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    batch_size = 500
    for i in range(0, len(chunks), batch_size):
        batch_chunks = chunks[i : i + batch_size]
        batch_vecs = embeddings[i : i + batch_size].tolist()

        ids = [f"chunk_{c['chunk_id']}" for c in batch_chunks]
        documents = [c["text"] for c in batch_chunks]
        metadatas = [
            {
                "fichier": str(c["fichier"]),
                "titre": str(c["titre"]),
                "url": str(c["url"]),
                "licence": str(c["licence"]),
                "format": str(c["format"]),
                "page": int(c["page"]),
            }
            for c in batch_chunks
        ]
        collection.upsert(ids=ids, embeddings=batch_vecs, documents=documents, metadatas=metadatas)

    elapsed = round(time.time() - t0, 2)
    return {
        "status": "indexed",
        "documents_traites": len(corpus),
        "passages_indexes": collection.count(),
        "chunk_size": req.chunk_size,
        "chunk_overlap": req.chunk_overlap,
        "duree_secondes": elapsed,
    }


@app.post("/search")
def search_corpus(req: SearchRequest):
    """Recherche sémantique dans ChromaDB avec retour des sources et métadonnées."""
    client: chromadb.PersistentClient = state["chroma_client"]
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    if collection.count() == 0:
        raise HTTPException(
            status_code=400,
            detail="La base vectorielle est vide. Lance d'abord POST /index.",
        )

    model: SentenceTransformer = state["model"]
    query_vec = model.encode(
        [f"query: {req.query}"],
        normalize_embeddings=True,
    )[0].tolist()

    where_clause = {"format": req.format_filter.lower()} if req.format_filter else None

    results = collection.query(
        query_embeddings=[query_vec],
        n_results=req.top_k,
        where=where_clause,
        include=["documents", "metadatas", "distances"],
    )

    passages = []
    docs = results["documents"][0]
    metas = results["metadatas"][0]
    dists = results["distances"][0]

    for rank, (text, meta, dist) in enumerate(zip(docs, metas, dists), start=1):
        similarity = round(1.0 - float(dist), 4)
        passages.append({
            "rang": rank,
            "score_similarite": similarity,
            "fichier": meta["fichier"],
            "titre": meta["titre"],
            "page": meta["page"],
            "format": meta["format"],
            "url": meta["url"],
            "extrait": text,
        })

    return {
        "query": req.query,
        "total_retourne": len(passages),
        "resultats": passages,
    }


@app.post("/ask")
def ask_rag(req: AskRequest):
    """Pipeline RAG complet : recherche sémantique ChromaDB + génération locale Ollama avec sources."""
    search_res = search_corpus(
        SearchRequest(
            query=req.question,
            top_k=req.top_k,
            format_filter=req.format_filter,
        )
    )
    try:
        rag_result = generate_rag_answer(
            question=req.question,
            passages=search_res["resultats"],
            model_name=req.model_name,
            min_score=req.min_score,
        )
    except RuntimeError as err:
        raise HTTPException(status_code=503, detail=str(err)) from err

    return rag_result