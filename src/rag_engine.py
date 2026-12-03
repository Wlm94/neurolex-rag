import httpx

FALLBACK_MESSAGE = (
    "Je ne dispose pas d'informations suffisantes dans le corpus NeuroLex pour répondre à cette question."
)

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
DEFAULT_MODEL = "llama3.1:8b-instruct-q4_K_M"

SYSTEM_PROMPT = f"""Tu es l'assistant documentaire spécialisé NeuroLex RAG (histoire des réseaux de neurones et des modèles de langage, 1943–2024).

RÈGLES ABSOLUES :
1. Réponds UNIQUEMENT à partir des extraits fournis dans le CONTEXTE ci-dessous. N'utilise jamais de connaissances externes.
2. Si le CONTEXTE contient des éléments pertinents liés à la question, synthétise-les de façon claire, précise et fluide en français (avec les chiffres, dates et noms exacts). Si un sous-détail de la question ne figure pas dans les extraits, indique simplement qu'il n'est pas précisé dans les extraits fournis (sans utiliser la phrase de repli complète de la règle 3).
3. UNIQUEMENT si les extraits du CONTEXTE ne permettent de répondre à AUCUN élément de la question (sujet hors corpus), réponds EXCLUSIVEMENT par cette phrase exacte, sans rien ajouter :
"{FALLBACK_MESSAGE}"
4. Cite systématiquement tes sources après chaque affirmation factuelle au format exact : [nom_du_fichier, p. X] (exemple : [attention_is_all_you_need.pdf, p. 8]).
5. Ne mentionne jamais les libellés internes comme "SOURCE", "DOCUMENT" ou "CONTEXTE"."""


def format_context(passages: list[dict]) -> str:
    """Formate les passages retenus avec leur balise de citation exacte."""
    blocks = []
    for p in passages:
        fichier = p.get("fichier", "inconnu")
        page = p.get("page", 1)
        extrait = p.get("extrait", "").strip()
        blocks.append(f"[{fichier}, p. {page}]\n{extrait}")
    return "\n\n---\n\n".join(blocks)


def deduplicate_sources(passages: list[dict]) -> list[dict]:
    """Déduplique les sources par (fichier, page) en conservant le meilleur score."""
    seen: dict[tuple[str, int], dict] = {}
    for p in passages:
        key = (p.get("fichier", "inconnu"), int(p.get("page", 1)))
        score = float(p.get("score_similarite", 0.0))
        if key not in seen or score > seen[key]["score_similarite"]:
            seen[key] = {
                "fichier": key[0],
                "titre": p.get("titre", key[0]),
                "page": key[1],
                "format": p.get("format", ""),
                "url": p.get("url", ""),
                "score_similarite": round(score, 4),
                "extrait": p.get("extrait", ""),
            }
    return sorted(seen.values(), key=lambda x: x["score_similarite"], reverse=True)


def generate_rag_answer(
    question: str,
    passages: list[dict],
    model: str = DEFAULT_MODEL,
    min_score: float = 0.79,
    ollama_url: str = DEFAULT_OLLAMA_URL,
) -> dict:
    """Exécute le double verrou anti-hallucination et génère la réponse via Ollama."""
    if not passages:
        return {
            "reponse": FALLBACK_MESSAGE,
            "hors_corpus": True,
            "sources": [],
            "max_score": 0.0,
        }

    max_score = max(float(p.get("score_similarite", 0.0)) for p in passages)
    valid_passages = [p for p in passages if float(p.get("score_similarite", 0.0)) >= min_score]

    if not valid_passages:
        return {
            "reponse": FALLBACK_MESSAGE,
            "hors_corpus": True,
            "sources": [],
            "max_score": round(max_score, 4),
        }

    context_str = format_context(valid_passages)
    user_message = (
        f"CONTEXTE DOCUMENTAIRE :\n{context_str}\n\n"
        f"QUESTION UTILISATEUR :\n{question}\n\n"
        "Réponds en respectant strictement les règles du système et en citant [nom_du_fichier, p. X]."
    )

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        "stream": False,
        "options": {
            "temperature": 0.0,
            "num_ctx": 4096,
        },
    }

    with httpx.Client(timeout=180.0) as client:
        resp = client.post(ollama_url, json=payload)
        resp.raise_for_status()
        data = resp.json()

    answer = data.get("message", {}).get("content", "").strip()

    if not answer or answer.lower() == FALLBACK_MESSAGE.lower():
        return {
            "reponse": FALLBACK_MESSAGE,
            "hors_corpus": True,
            "sources": [],
            "max_score": round(max_score, 4),
        }

    return {
        "reponse": answer,
        "hors_corpus": False,
        "sources": deduplicate_sources(valid_passages),
        "max_score": round(max_score, 4),
    }