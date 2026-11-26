import httpx
import plotly.express as px
import streamlit as st
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import httpx
import plotly.express as px
import streamlit as st
from src.analytics import (
    compute_chunks_per_document,
    compute_corpus_kpis,
    compute_format_distribution,
    compute_top_keywords,
    load_corpus_dataframes,
)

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


@st.cache_data
def get_cached_analytics():
    return load_corpus_dataframes()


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

tab_chat, tab_analytics, tab_docs = st.tabs(
    ["💬 Chat documentaire", "📊 Analyse exploratoire", "📚 Corpus indexé"]
)

# ==================== ONGLET 1 : CHAT DOCUMENTAIRE ====================
with tab_chat:
    if "messages" not in st.session_state:
        st.session_state["messages"] = []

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

# ==================== ONGLET 2 : ANALYSE EXPLORATOIRE (DATAVIZ) ====================
with tab_analytics:
    try:
        df_docs, df_chunks = get_cached_analytics()
        kpis = compute_corpus_kpis(df_docs, df_chunks)

        # 1. Bandeau d'indicateurs clés (KPIs)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("📄 Documents sources", f"{kpis['nb_documents']} fichiers", f"{kpis['total_pages']} pages")
        c2.metric("🧩 Passages indexés", f"{kpis['nb_chunks']:,}".replace(",", " "))
        c3.metric("🔤 Volume textuel", f"{kpis['total_caracteres']:,}".replace(",", " ") + " car.")
        c4.metric("📏 Taille moyenne chunk", f"{kpis['chunk_mean']} car.", f"médiane : {kpis['chunk_median']}")

        st.divider()

        # 2. Ligne 1 : Répartition par format + Top mots-clés
        col_left, col_right = st.columns(2)

        with col_left:
            st.subheader("Répartition des documents par format")
            df_fmt = compute_format_distribution(df_docs, df_chunks)
            fig_fmt = px.pie(
                df_fmt,
                names="format",
                values="nb_documents",
                hole=0.45,
                color="format",
                color_discrete_map={
                    "pdf": "#6366F1",
                    "html": "#10B981",
                    "docx": "#F59E0B",
                    "txt": "#EC4899",
                },
                hover_data=["nb_chunks", "total_caracteres"],
            )
            fig_fmt.update_traces(textposition="inside", textinfo="percent+label")
            fig_fmt.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                margin=dict(t=20, b=20, l=10, r=10),
                legend_title_text="Format",
            )
            st.plotly_chart(fig_fmt, use_container_width=True)
            st.caption(
                "Les articles scientifiques PDF (10) et pages Wikipédia HTML (7) constituent le cœur du corpus, "
                "complétés par 2 DOCX et 2 TXT."
            )

        with col_right:
            st.subheader("Mots-clés stratégiques les plus fréquents")
            kw_fmt = st.selectbox(
                "Filtrer l'analyse lexicale par format :",
                options=["Tous", "pdf", "html", "docx", "txt"],
                key="kw_format_select",
            )
            df_kw = compute_top_keywords(df_chunks, top_n=12, format_filter=kw_fmt)
            df_kw_sorted = df_kw.sort_values(by="occurrences", ascending=True)

            fig_kw = px.bar(
                df_kw_sorted,
                x="occurrences",
                y="mot_cle",
                orientation="h",
                color="occurrences",
                color_continuous_scale="Purples",
                labels={"occurrences": "Occurrences", "mot_cle": "Terme"},
            )
            fig_kw.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                coloraxis_showscale=False,
                margin=dict(t=10, b=20, l=10, r=10),
                height=370,
            )
            st.plotly_chart(fig_kw, use_container_width=True)

        st.divider()

        # 3. Ligne 2 : Histogramme de taille des passages + Volume par document
        col_hist, col_doc_vol = st.columns(2)

        with col_hist:
            st.subheader("Distribution de la taille des passages (caractères)")
            fig_hist = px.histogram(
                df_chunks,
                x="char_len",
                nbins=30,
                color="format",
                labels={"char_len": "Taille du passage (caractères)", "count": "Nombre de chunks"},
                color_discrete_map={
                    "pdf": "#6366F1",
                    "html": "#10B981",
                    "docx": "#F59E0B",
                    "txt": "#EC4899",
                },
            )
            fig_hist.add_vline(
                x=kpis["chunk_mean"],
                line_dash="dash",
                line_color="#FBBF24",
                annotation_text=f"Moyenne : {kpis['chunk_mean']} car.",
            )
            fig_hist.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                margin=dict(t=20, b=20, l=10, r=10),
                bargap=0.05,
            )
            st.plotly_chart(fig_hist, use_container_width=True)
            st.caption(
                "La forte concentration entre 650 et 800 caractères confirme la régularité du découpage "
                "récursif (`chunk_size=800`) ; les passages plus courts correspondent aux fins de pages/sections."
            )

        with col_doc_vol:
            st.subheader("Nombre de passages indexés par document")
            df_vol = compute_chunks_per_document(df_chunks)
            fig_vol = px.bar(
                df_vol,
                x="nb_chunks",
                y="fichier",
                color="format",
                orientation="h",
                labels={"nb_chunks": "Nombre de chunks", "fichier": "Document"},
                color_discrete_map={
                    "pdf": "#6366F1",
                    "html": "#10B981",
                    "docx": "#F59E0B",
                    "txt": "#EC4899",
                },
            )
            fig_vol.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                margin=dict(t=20, b=20, l=10, r=10),
                height=520,
            )
            st.plotly_chart(fig_vol, use_container_width=True)

    except FileNotFoundError as err:
        st.warning(str(err))

# ==================== ONGLET 3 : CORPUS INDEXÉ ====================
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