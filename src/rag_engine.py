import time
import httpx

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
OLLAMA_TAGS_URL = "http://127.0.0.1:11434/api/tags"
DEFAULT_LLM_MODEL = "llama3.1:8b-instruct-q4_K_M"

FALLBACK_MESSAGE = (
    "Je ne dispose pas d'informations suffisantes dans le corpus NeuroLex "
    "pour répondre à cette question."
)

SYSTEM_PROMPT = f"""Tu es l'assistant documentaire spécialisé NeuroLex RAG (histoire des réseaux de neurones et des modèles de langage, 1950–2024).

RÈGLES ABSOLUES ET NON NÉGOCIABLES :
1. Réponds UNIQUEMENT à partir des extraits du CONTEXTE fournis ci-dessous. N'utilise JAMAIS tes connaissances générales externes.
2. Si la réponse exacte à la question ne figure pas explicitement dans le CONTEXTE (ou si la question est hors sujet), réponds EXCLUSIVEMENT par cette phrase exacte, sans rien ajouter :
"{FALLBACK_MESSAGE}"
3. Cite systématiquement tes sources après chaque affirmation factuelle au format exact : [nom_du_fichier, p. X].
4. Rédige en français clair, précis et concis, en conservant les chiffres, noms et termes techniques exacts du contexte.
5. Ne mentionne jamais les libellés techniques internes comme "EXTRAIT 1", "EXTRAIT 2" ou "CONTEXTE" dans ta réponse finale."""


def list_ollama_models() -> list[str]:
    """Récupère la liste des modèles LLM locaux disponibles dans Ollama."""
    try:
        with httpx.Client(timeout=5.0) as client:
            resp = client.get(OLLAMA_TAGS_URL)
            resp.raise_for_status()
            models = resp.json().get("models", [])
            return [m["name"] for m in models]
    except Exception:
        return [DEFAULT_LLM_MODEL]


def format_context(passages: list[dict]) -> str:
    """Formate les passages retrouvés avec leurs métadonnées pour le prompt du LLM."""
    blocks = []
    for idx, p in enumerate(passages, start=1):
        blocks.append(
            f"--- EXTRAIT {idx} | Fichier: {p['fichier']} | Page: {p['page']} "
            f"| Titre: {p['titre']} | Score: {p['score_similarite']} ---\n"
            f"{p['extrait']}"
        )
    return "\n\n".join(blocks)


def generate_rag_answer(
    question: str,
    passages: list[dict],
    model_name: str = DEFAULT_LLM_MODEL,
    min_score: float = 0.83,
) -> dict:
    """Orchestre le verrou anti-hallucination, l'appel à Ollama et la traçabilité des sources."""
    t0 = time.time()
    best_score = passages[0]["score_similarite"] if passages else 0.0

    # Verrou 1 : court-circuit immédiat si aucun passage ne dépasse le seuil de pertinence
    valid_passages = [p for p in passages if p["score_similarite"] >= min_score]
    if not valid_passages:
        return {
            "question": question,
            "reponse": FALLBACK_MESSAGE,
            "hors_corpus": True,
            "raison_repli": f"Score max ({best_score}) inférieur au seuil ({min_score})",
            "modele_llm": model_name,
            "duree_generation_s": round(time.time() - t0, 3),
            "sources": [],
        }

    context_str = format_context(valid_passages)
    user_prompt = (
        f"CONTEXTE DOCUMENTAIRE :\n{context_str}\n\n"
        f"QUESTION UTILISATEUR :\n{question}\n\n"
        f"RÉPONSE (en français, avec citations [fichier, p. X] ou message de repli exact) :"
    )

    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,
        "options": {
            "temperature": 0.0,
            "num_ctx": 4096,
        },
    }

    try:
        with httpx.Client(timeout=120.0) as client:
            resp = client.post(OLLAMA_URL, json=payload)
            resp.raise_for_status()
            data = resp.json()
    except httpx.ConnectError as exc:
        raise RuntimeError(
            "Impossible de joindre Ollama sur http://127.0.0.1:11434. "
            "Vérifie qu'Ollama est bien lancé sur ta machine."
        ) from exc

    answer_text = data.get("message", {}).get("content", "").strip()
    if answer_text.startswith(FALLBACK_MESSAGE):
        answer_text = FALLBACK_MESSAGE

    is_out_of_corpus = answer_text == FALLBACK_MESSAGE

    unique_sources = []
    seen = set()
    if not is_out_of_corpus:
        for p in valid_passages:
            key = (p["fichier"], p["page"])
            if key not in seen:
                seen.add(key)
                unique_sources.append({
                    "fichier": p["fichier"],
                    "titre": p["titre"],
                    "page": p["page"],
                    "format": p["format"],
                    "url": p["url"],
                    "score_similarite": p["score_similarite"],
                    "extrait": p["extrait"],
                })

    return {
        "question": question,
        "reponse": answer_text,
        "hors_corpus": is_out_of_corpus,
        "raison_repli": "Filtré par le LLM (information absente du contexte)" if is_out_of_corpus else None,
        "modele_llm": model_name,
        "duree_generation_s": round(time.time() - t0, 2),
        "sources": unique_sources,
    }