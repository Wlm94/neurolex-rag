import csv
import json
import re
import unicodedata
from pathlib import Path

from bs4 import BeautifulSoup
from docx import Document
from pypdf import PdfReader

try:
    import trafilatura
    HAS_TRAFILATURA = True
except ImportError:
    HAS_TRAFILATURA = False

RAW_DIR = Path("data/raw")
SOURCES_CSV = Path("sources.csv")
OUTPUT_JSON = Path("data/processed/corpus_clean.json")


def clean_text(text: str) -> str:
    """Normalise l'encodage, répare les césures et nettoie les espaces/sauts de ligne."""
    if not text:
        return ""
    # Normalisation Unicode (ligatures, espaces insécables, accents)
    text = unicodedata.normalize("NFKC", text)
    # Réparer les mots coupés en fin de ligne dans les PDF (ex: "transfor-\nmers" -> "transformers")
    text = re.sub(r"(\w+)-\s*\n\s*(\w+)", r"\1\2", text)
    # Supprimer les numéros de page isolés sur une ligne
    text = re.sub(r"(?m)^\s*\d{1,3}\s*$", "", text)
    # Supprimer les appels de notes Wikipédia entre crochets [1], [12], [note 1]
    text = re.sub(r"\[(?:\d+|note \d+|edit|modifier|modifier le code)\]", "", text)
    # Remplacer les retours à la ligne simples par des espaces tout en gardant les paragraphes
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
    # Réduire les sauts de ligne multiples à deux maximum
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Réduire les espaces et tabulations multiples
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def parse_pdf(file_path: Path) -> list[dict]:
    """Extrait le texte d'un PDF page par page pour préserver la traçabilité."""
    reader = PdfReader(str(file_path))
    pages = []
    for idx, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        cleaned = clean_text(raw_text)
        if cleaned:
            pages.append({"page": idx, "text": cleaned})
    return pages


def parse_html(file_path: Path) -> list[dict]:
    """Extrait le contenu principal d'une page HTML (Wikipédia / web)."""
    html_content = file_path.read_text(encoding="utf-8", errors="replace")
    extracted = ""

    if HAS_TRAFILATURA:
        extracted = trafilatura.extract(
            html_content,
            include_comments=False,
            include_tables=True,
            no_fallback=False,
        ) or ""

    # Repli ou complément ciblé BeautifulSoup si trafilatura renvoie peu de texte
    if len(extracted) < 300:
        soup = BeautifulSoup(html_content, "html.parser")
        main_content = soup.find(id="mw-content-text") or soup.body or soup
        for tag in main_content(["script", "style", "nav", "footer", "header", "aside"]):
            tag.decompose()
        for noisy_class in ["navbox", "reflist", "mw-editsection", "infobox", "toc"]:
            for el in main_content.find_all(class_=noisy_class):
                el.decompose()
        extracted = main_content.get_text(separator="\n")

    cleaned = clean_text(extracted)
    return [{"page": 1, "text": cleaned}] if cleaned else []


def parse_docx(file_path: Path) -> list[dict]:
    """Extrait les paragraphes et tableaux d'un document Word (.docx)."""
    doc = Document(str(file_path))
    blocks = []
    for p in doc.paragraphs:
        if p.text.strip():
            blocks.append(p.text.strip())
    for table in doc.tables:
        for row in table.rows:
            row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
            if row_text:
                blocks.append(row_text)
    cleaned = clean_text("\n\n".join(blocks))
    return [{"page": 1, "text": cleaned}] if cleaned else []


def parse_txt(file_path: Path) -> list[dict]:
    """Extrait le texte d'un fichier brut (.txt)."""
    raw_text = file_path.read_text(encoding="utf-8", errors="replace")
    cleaned = clean_text(raw_text)
    return [{"page": 1, "text": cleaned}] if cleaned else []


def main():
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    corpus = []
    stats = {".pdf": 0, ".html": 0, ".docx": 0, ".txt": 0}

    with SOURCES_CSV.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    for row in rows:
        filename = row["fichier"].strip()
        file_path = RAW_DIR / filename
        ext = file_path.suffix.lower()

        if not file_path.exists():
            print(f"[ERREUR] Fichier introuvable : {filename}")
            continue

        if ext == ".pdf":
            sections = parse_pdf(file_path)
        elif ext == ".html":
            sections = parse_html(file_path)
        elif ext == ".docx":
            sections = parse_docx(file_path)
        elif ext == ".txt":
            sections = parse_txt(file_path)
        else:
            print(f"[IGNORÉ] Format non supporté : {filename}")
            continue

        total_chars = sum(len(s["text"]) for s in sections)
        stats[ext] = stats.get(ext, 0) + 1

        corpus.append({
            "fichier": filename,
            "titre": row["titre"].strip(),
            "url": row["url"].strip(),
            "date_acces": row["date_acces"].strip(),
            "licence": row["licence"].strip(),
            "format": ext.lstrip("."),
            "nb_pages": len(sections),
            "total_caracteres": total_chars,
            "contenu": sections,
        })
        print(f"[OK] {filename:<55} | {ext:<5} | {len(sections):>3} page(s) | {total_chars:>7} car.")

    OUTPUT_JSON.write_text(json.dumps(corpus, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n--- Résumé de l'extraction ---")
    print(f"Documents traités : {len(corpus)} / {len(rows)}")
    print(f"Répartition par format : {stats}")
    print(f"Fichier unifié généré : {OUTPUT_JSON}")


if __name__ == "__main__":
    main()