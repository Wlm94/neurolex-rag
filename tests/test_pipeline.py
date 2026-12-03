import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from fastapi.testclient import TestClient

from src.api import app
from src.chunk_and_embed import build_chunks
from src.parse_corpus import clean_text
from src.rag_engine import FALLBACK_MESSAGE, generate_rag_answer


def test_clean_cesure_pdf():
    assert clean_text("transfor-\nmers et ré-\nseaux") == "transformers et réseaux"


def test_clean_espaces_et_notes_wiki():
    raw = "Le   Perceptron[1]   a   été   inventé[edit]   en   1957."
    assert clean_text(raw) == "Le Perceptron a été inventé en 1957."


def test_clean_numero_de_page():
    assert clean_text("fin du paragraphe.\n\n42\n\nsuite du texte.") == "fin du paragraphe.\n\nsuite du texte."


def test_chunk_taille_et_chevauchement():
    corpus_fictif = [
        {
            "fichier": "test.txt",
            "titre": "Document test",
            "url": "https://example.com",
            "licence": "CC-BY",
            "format": "txt",
            "contenu": [{"page": 1, "text": "Phrase numéro un sur les réseaux de neurones. " * 40}],
        }
    ]
    chunks = build_chunks(corpus_fictif, chunk_size=250, chunk_overlap=50)
    assert len(chunks) > 1
    assert all(len(c["text"]) <= 250 for c in chunks)
    fin_chunk_0 = chunks[0]["text"].split()[-1]
    assert fin_chunk_0 in chunks[1]["text"]


def test_chunk_texte_vide():
    corpus_vide = [
        {
            "fichier": "vide.txt",
            "titre": "Vide",
            "url": "",
            "licence": "CC-BY",
            "format": "txt",
            "contenu": [{"page": 1, "text": "   "}],
        }
    ]
    assert build_chunks(corpus_vide, chunk_size=200, chunk_overlap=50) == []


def test_verrou_anti_hallucination_score_faible():
    passages_non_pertinents = [
        {
            "fichier": "bert_wiki.docx",
            "titre": "BERT",
            "page": 1,
            "format": "docx",
            "url": "",
            "score_similarite": 0.62,
            "extrait": "Texte sans rapport.",
        }
    ]
    res = generate_rag_answer("Quel est le prix du Bitcoin ?", passages_non_pertinents, min_score=0.83)
    assert res["hors_corpus"] is True
    assert res["reponse"] == FALLBACK_MESSAGE
    assert res["sources"] == []


def test_api_status_et_documents():
    with TestClient(app) as client:
        resp_status = client.get("/status")
        assert resp_status.status_code == 200
        data_status = resp_status.json()
        assert data_status["status"] == "online"
        assert data_status["indexed_chunks"] > 0

        resp_docs = client.get("/documents")
        assert resp_docs.status_code == 200
        assert resp_docs.json()["total_documents"] == 21