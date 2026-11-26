import httpx
import streamlit as st

API_BASE_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="NeuroLex RAG — Histoire de l'IA",
    page_icon="🧠",
    layout="wide",
)

# CSS léger pour masquer le bouton Deploy et affiner l'affichage
st.markdown(
    """
    <style>
        .stDeployButton { display: none; }
        #MainMenu { visibility: hidden; }
        footer { visibility: hidden; }
        .block-container { padding-top: 2rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


def fetch_api_status() -> dict | None:
    try:
        resp = httpx.get(f"{API_BASE_URL}/status", timeout=3.0)
        resp.raise_for_status()
        return resp.json()
    except Exception:
        return None


def fetch_available_models() -> list[str]:
    try:
        resp = httpx.get(f"{API_BASE_URL}/models", timeout=3.0)
        resp.raise_for_status()
        models = resp.json().get("models", [])
        return models if models else ["llama3.1:8b-instruct-q4_K_M"]
    except Exception:
        return ["llama3.1:8b-instruct-q4_K_M"]


def fetch_documents() -> list[dict]:
    try:
        resp = httpx.get(f"{API_BASE_URL}/documents", timeout=5.0)
        resp.raise_for_status()
        return resp.json().get("documents", [])
    except Exception:
        return []


def render_sources(sources: list[dict]) -> None:
    if not sources:
        return

    with st.expander(f"📚 Sources mobilisées ({len(sources)})", expanded=False):
        for idx, src in enumerate(sources, start=1):
            fichier = src.get("fichier", "Document inconnu")
            page = src.get("page", "?")
            score = src.get("score_similarite", 0.0)
            url = src.get("url", "")
            extrait = src.get("extrait", "")

            badge = "🟢" if score >= 0.86 else "🟡"
            header = f"{badge} **[{idx}] `{fichier}` — page {page}** · similarité : `{score:.2f}`"
            if url:
                header += f" · [Source originale]({url})"
            st.markdown(header)

            if extrait:
                st.caption(f"« {extrait} »")

            if idx < len(sources):
                st.divider()


# --- Barre latérale ---
with st.sidebar:
    st.title("⚙️ Paramètres RAG")

    status_data = fetch_api_status()
    if status_data:
        st.success(f"API en ligne · **{status_data['indexed_chunks']}** chunks indexés")
    else:
        st.error(
            "API FastAPI hors ligne (`127.0.0.1:8000`). "
            "Lance `uvicorn src.api:app --reload`."
        )

    st.divider()

    available_models = fetch_available_models()
    default_idx = (
        available_models.index("llama3.1:8b-instruct-q4_K_M")
        if "llama3.1:8b-instruct-q4_K_M" in available_models
        else 0
    )
    selected_model = st.selectbox(
        "Modèle LLM local (Ollama)",
        options=available_models,
        index=default_idx,
    )

    top_k = st.slider(
        "Nombre de passages (Top-K)",
        min_value=1,
        max_value=10,
        value=5,
        help="Nombre de segments extraits de ChromaDB et injectés dans le prompt.",
    )

    min_score = st.slider(
        "Seuil minimal de similarité",
        min_value=0.50,
        max_value=0.95,
        value=0.83,
        step=0.01,
        help="En dessous de ce score cosinus, la question est rejetée immédiatement.",
    )

    format_choice = st.selectbox(
        "Filtrer par format de document",
        options=["Tous", "pdf", "html", "docx", "txt"],
        index=0,
    )
    format_filter = None if format_choice == "Tous" else format_choice

    st.divider()
    if st.button("🗑️ Effacer la conversation", use_container_width=True):
        st.session_state["messages"] = []
        st.rerun()


# --- En-tête & Onglets ---
st.title("🧠 NeuroLex RAG — Histoire de l'IA (1950–2024)")
st.caption(
    "Assistant documentaire local et souverain · Réponses ancrées exclusivement dans le corpus de 21 sources."
)

tab_chat, tab_docs = st.tabs(["💬 Chat documentaire", "📚 Corpus indexé"])

with tab_docs:
    docs = fetch_documents()
    if docs:
        st.markdown(f"**{len(docs)} documents** actuellement stockés dans ChromaDB :")
        st.dataframe(
            docs,
            use_container_width=True,
            hide_index=True,
            column_config={
                "fichier": "Fichier",
                "titre": "Titre",
                "format": "Format",
                "nb_chunks": "Chunks",
                "url": st.column_config.LinkColumn("Lien source"),
            },
        )
    else:
        st.info("Aucun document récupéré. Vérifie que l'API FastAPI est démarrée.")

with tab_chat:
    if "messages" not in st.session_state:
        st.session_state["messages"] = []

    # Suggestions rapides lorsque le chat est vide
    if not st.session_state["messages"]:
        st.markdown("##### 💡 Exemples de questions à tester :")
        examples = [
            "Quel score BLEU le modèle Transformer atteint-il sur WMT 2014 ?",
            "Qui sont les premiers chercheurs à avoir modélisé les neurones formels en 1943 ?",
            "Comment fonctionne le pré-entraînement MLM de BERT ?",
            "Quel est le prix du Bitcoin aujourd'hui ? (test hors corpus)",
        ]
        cols = st.columns(2)
        for i, ex in enumerate(examples):
            clean_q = ex.replace(" (test hors corpus)", "")
            if cols[i % 2].button(ex, key=f"ex_{i}", use_container_width=True):
                st.session_state["pending_prompt"] = clean_q
                st.rerun()

    # Historique de la conversation
    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                if msg.get("meta_info"):
                    st.caption(msg["meta_info"])
                render_sources(msg.get("sources", []))

    user_input = st.chat_input("Pose ta question sur l'histoire des réseaux de neurones et des LLM...")
    prompt = st.session_state.pop("pending_prompt", None) or user_input

    if prompt:
        st.session_state["messages"].append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Recherche sémantique dans ChromaDB et génération locale..."):
                payload = {
                    "question": prompt,
                    "top_k": top_k,
                    "model_name": selected_model,
                    "min_score": min_score,
                    "format_filter": format_filter,
                }
                try:
                    response = httpx.post(
                        f"{API_BASE_URL}/ask",
                        json=payload,
                        timeout=120.0,
                    )
                    response.raise_for_status()
                    data = response.json()

                    answer = data.get("reponse", "")
                    sources = data.get("sources", [])
                    duree = data.get("duree_generation_s", 0)
                    modele = data.get("modele_llm", selected_model)
                    hors_corpus = data.get("hors_corpus", False)

                    st.markdown(answer)

                    if hors_corpus:
                        raison = data.get("raison_repli", "Information absente du corpus")
                        meta_info = f"🛡️ Repli anti-hallucination · {raison} · {duree} s"
                    else:
                        meta_info = f"⚡ Modèle : `{modele}` · Temps : `{duree} s`"

                    st.caption(meta_info)
                    render_sources(sources)

                    st.session_state["messages"].append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources,
                        "meta_info": meta_info,
                    })

                except httpx.ConnectError:
                    st.error(
                        "❌ Impossible de contacter l'API REST (`http://127.0.0.1:8000`). "
                        "Vérifie que le serveur FastAPI est bien démarré."
                    )
                except httpx.ReadTimeout:
                    st.error(
                        "⏱️ Délai d'attente dépassé (120 s) lors de la génération Ollama."
                    )
                except httpx.HTTPStatusError as exc:
                    detail = exc.response.json().get("detail", str(exc))
                    st.error(f"❌ Erreur API ({exc.response.status_code}) : {detail}")