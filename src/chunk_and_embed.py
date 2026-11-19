import json
import time
from pathlib import Path

import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

CORPUS_JSON = Path("data/processed/corpus_clean.json")
CHUNKS_OUT = Path("data/processed/chunks.json")
EMBEDDINGS_OUT = Path("data/processed/embeddings.npy")

# Modèle multilingue léger et performant (questions FR <-> documents EN/FR)
MODEL_NAME = "intfloat/multilingual-e5-small"


def build_chunks(corpus: list[dict], chunk_size: int, chunk_overlap: int) -> list[dict]:
    """Découpe chaque page du corpus en passages avec chevauchement et métadonnées."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = []
    chunk_id = 0

    for doc in corpus:
        for section in doc["contenu"]:
            page_num = section["page"]
            splits = splitter.split_text(section["text"])
            for idx, text_chunk in enumerate(splits):
                if len(text_chunk.strip()) < 40:
                    continue
                chunks.append({
                    "chunk_id": chunk_id,
                    "fichier": doc["fichier"],
                    "titre": doc["titre"],
                    "url": doc["url"],
                    "licence": doc["licence"],
                    "format": doc["format"],
                    "page": page_num,
                    "chunk_index_page": idx,
                    "char_len": len(text_chunk),
                    "text": text_chunk.strip(),
                })
                chunk_id += 1
    return chunks


def encode_passages(model: SentenceTransformer, chunks: list[dict]) -> np.ndarray:
    """Vectorise les passages (préfixe 'passage: ' requis par la famille E5)."""
    texts = [f"passage: {c['text']}" for c in chunks]
    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True,
    )
    return np.asarray(embeddings, dtype=np.float32)


def benchmark_chunk_sizes(corpus: list[dict], model: SentenceTransformer) -> None:
    """Compare l'impact de 3 tailles de chunks sur des requêtes de questions.md."""
    configs = [
        (300, 50),    # Petits chunks (contexte très fragmenté)
        (800, 150),   # Taille intermédiaire recommandée
        (1500, 250),  # Grands chunks (plus de contexte, mais plus de bruit)
    ]
    test_queries = [
        "Quel score BLEU le modèle Transformer atteint-il sur WMT 2014 anglais-français ?",
        "Quel pourcentage de tokens est masqué dans le pré-entraînement MLM de BERT ?",
        "Quelles sont les tailles de fenêtre recommandées pour Skip-gram et CBOW dans Word2Vec ?",
    ]

    query_vecs = model.encode(
        [f"query: {q}" for q in test_queries],
        normalize_embeddings=True,
    )

    print("\n================ BENCHMARK TAILLE DES CHUNKS ================")
    for size, overlap in configs:
        t0 = time.time()
        test_chunks = build_chunks(corpus, chunk_size=size, chunk_overlap=overlap)
        vecs = encode_passages(model, test_chunks)
        elapsed = time.time() - t0

        # Similarité cosinus (produit scalaire car vecteurs normalisés L2)
        sims = query_vecs @ vecs.T
        top1_scores = sims.max(axis=1)
        avg_top1 = float(np.mean(top1_scores))

        print(f"\nConfig chunk_size={size}, overlap={overlap} -> {len(test_chunks)} chunks en {elapsed:.1f}s")
        print(f"Score cosinus Top-1 moyen : {avg_top1:.4f}")
        for q_idx, q in enumerate(test_queries):
            best_idx = int(np.argmax(sims[q_idx]))
            best_c = test_chunks[best_idx]
            print(f"  Q{q_idx+1} -> [{sims[q_idx, best_idx]:.4f}] {best_c['fichier']} (p.{best_c['page']})")


def main():
    if not CORPUS_JSON.exists():
        raise FileNotFoundError(f"Fichier introuvable : {CORPUS_JSON}. Lance d'abord parse_corpus.py.")

    corpus = json.loads(CORPUS_JSON.read_text(encoding="utf-8"))
    print(f"Chargement du modèle d'embedding local : {MODEL_NAME}...")
    model = SentenceTransformer(MODEL_NAME)

    # 1. Comparaison expérimentale des tailles de passages (objectif Étape 3)
    benchmark_chunk_sizes(corpus, model)

    # 2. Génération finale avec la configuration retenue (800 caractères / overlap 150)
    CHOSEN_SIZE = 800
    CHOSEN_OVERLAP = 150
    print(f"\n================ GÉNÉRATION FINALE ({CHOSEN_SIZE}/{CHOSEN_OVERLAP}) ================")
    final_chunks = build_chunks(corpus, chunk_size=CHOSEN_SIZE, chunk_overlap=CHOSEN_OVERLAP)
    final_embeddings = encode_passages(model, final_chunks)

    CHUNKS_OUT.write_text(json.dumps(final_chunks, ensure_ascii=False, indent=2), encoding="utf-8")
    np.save(EMBEDDINGS_OUT, final_embeddings)

    lengths = [c["char_len"] for c in final_chunks]
    print(f"Chunks sauvegardés : {len(final_chunks)} -> {CHUNKS_OUT}")
    print(f"Matrice vecteurs   : {final_embeddings.shape} -> {EMBEDDINGS_OUT}")
    print(f"Taille moyenne     : {np.mean(lengths):.0f} car. (min={min(lengths)}, max={max(lengths)})")


if __name__ == "__main__":
    main()