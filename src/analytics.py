import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

CORPUS_JSON = Path("data/processed/corpus_clean.json")
CHUNKS_JSON = Path("data/processed/chunks.json")

# Mots vides bilingues (FR + EN) et artefacts techniques/bibliographiques à exclure
STOPWORDS = {
    # Français
    "les", "des", "dans", "pour", "par", "sur", "avec", "une", "est", "sont",
    "plus", "comme", "qui", "que", "aux", "cette", "ces", "son", "ses", "leur",
    "leurs", "mais", "entre", "aussi", "ainsi", "peut", "peuvent", "être", "avoir",
    "fait", "faire", "tout", "tous", "toute", "toutes", "sans", "sous", "vers",
    "chez", "dont", "où", "quand", "comment", "pourquoi", "car", "donc", "ni",
    "modifier", "code", "article", "articles", "notes", "références", "liens",
    "externes", "voir", "exemple", "cas", "première", "premier", "deux", "trois",
    "années", "année", "partir", "permet", "permettent", "notamment", "cependant",
    # Anglais
    "the", "and", "for", "that", "with", "are", "this", "from", "which", "can",
    "also", "used", "using", "use", "such", "into", "more", "than", "other",
    "each", "both", "between", "through", "during", "before", "after", "above",
    "below", "where", "when", "why", "how", "all", "any", "most", "some", "only",
    "own", "same", "too", "very", "just", "should", "now", "will", "would", "could",
    "may", "might", "must", "shall", "have", "has", "had", "having", "does", "did",
    "doing", "been", "being", "was", "were", "its", "their", "them", "they", "these",
    "those", "our", "out", "over", "under", "again", "further", "then", "once",
    "here", "there", "about", "while", "what", "who", "whom", "whose", "but", "not",
    "one", "two", "three", "first", "second", "new", "based", "different", "given",
    "shown", "figure", "table", "section", "paper", "work", "results", "number",
    "set", "per", "well", "many", "however", "therefore", "thus", "since", "order",
    # Artefacts PDF / arXiv / bibliographie
    "et", "al", "fig", "eq", "sec", "arxiv", "preprint", "ieee", "acm", "proc",
    "vol", "pp", "doi", "http", "https", "www", "org", "com", "pdf", "html",
}


def load_corpus_dataframes() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Charge corpus_clean.json et chunks.json sous forme de DataFrames pandas."""
    if not CORPUS_JSON.exists() or not CHUNKS_JSON.exists():
        raise FileNotFoundError(
            "Fichiers introuvables dans data/processed/. "
            "Exécute d'abord parse_corpus.py et chunk_and_embed.py."
        )

    corpus_raw = json.loads(CORPUS_JSON.read_text(encoding="utf-8"))
    chunks_raw = json.loads(CHUNKS_JSON.read_text(encoding="utf-8"))

    df_docs = pd.DataFrame([
        {
            "fichier": d["fichier"],
            "titre": d["titre"],
            "format": d["format"],
            "licence": d["licence"],
            "nb_pages": d["nb_pages"],
            "total_caracteres": d["total_caracteres"],
            "url": d["url"],
        }
        for d in corpus_raw
    ])

    df_chunks = pd.DataFrame(chunks_raw)
    return df_docs, df_chunks


def compute_corpus_kpis(df_docs: pd.DataFrame, df_chunks: pd.DataFrame) -> dict:
    """Calcule les indicateurs statistiques globaux sur le corpus et les passages."""
    lengths = df_chunks["char_len"].to_numpy()
    return {
        "nb_documents": int(len(df_docs)),
        "nb_chunks": int(len(df_chunks)),
        "total_caracteres": int(df_docs["total_caracteres"].sum()),
        "total_pages": int(df_docs["nb_pages"].sum()),
        "chunk_mean": round(float(np.mean(lengths)), 1),
        "chunk_median": round(float(np.median(lengths)), 1),
        "chunk_std": round(float(np.std(lengths)), 1),
        "chunk_min": int(np.min(lengths)),
        "chunk_max": int(np.max(lengths)),
    }


def compute_format_distribution(df_docs: pd.DataFrame, df_chunks: pd.DataFrame) -> pd.DataFrame:
    """Agrège le nombre de documents, de chunks et de caractères par format."""
    doc_counts = df_docs.groupby("format", as_index=False).agg(
        nb_documents=("fichier", "count"),
        total_caracteres=("total_caracteres", "sum"),
    )
    chunk_counts = df_chunks.groupby("format", as_index=False).agg(
        nb_chunks=("chunk_id", "count"),
    )
    merged = pd.merge(doc_counts, chunk_counts, on="format", how="left").fillna(0)
    merged["nb_chunks"] = merged["nb_chunks"].astype(int)
    return merged.sort_values(by="nb_documents", ascending=False)


def compute_top_keywords(df_chunks: pd.DataFrame, top_n: int = 15, format_filter: str | None = None) -> pd.DataFrame:
    """Extrait les mots-clés les plus fréquents du corpus après filtrage des stopwords."""
    subset = df_chunks
    if format_filter and format_filter != "Tous":
        subset = df_chunks[df_chunks["format"] == format_filter]

    counter: Counter = Counter()
    token_pattern = re.compile(r"[a-zàâäéèêëîïôöùûüç-]{3,}")

    for text in subset["text"]:
        words = token_pattern.findall(text.lower())
        filtered = [w.strip("-") for w in words if w.strip("-") not in STOPWORDS and len(w.strip("-")) >= 3]
        counter.update(filtered)

    most_common = counter.most_common(top_n)
    return pd.DataFrame(most_common, columns=["mot_cle", "occurrences"])


def compute_chunks_per_document(df_chunks: pd.DataFrame) -> pd.DataFrame:
    """Calcule le volume de passages indexés par document source."""
    grouped = df_chunks.groupby(["fichier", "format"], as_index=False).agg(
        nb_chunks=("chunk_id", "count"),
        taille_moyenne=("char_len", "mean"),
    )
    grouped["taille_moyenne"] = grouped["taille_moyenne"].round(0).astype(int)
    return grouped.sort_values(by="nb_chunks", ascending=True)


def main():
    df_docs, df_chunks = load_corpus_dataframes()
    kpis = compute_corpus_kpis(df_docs, df_chunks)

    print("================ INDICATEURS CORPUS NEUROLEX ================")
    for k, v in kpis.items():
        print(f"{k:<20} : {v}")

    print("\n--- Répartition par format ---")
    print(compute_format_distribution(df_docs, df_chunks).to_string(index=False))

    print("\n--- Top 15 mots-clés stratégiques ---")
    print(compute_top_keywords(df_chunks, top_n=15).to_string(index=False))


if __name__ == "__main__":
    main()