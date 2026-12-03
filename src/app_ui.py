import sys
import uuid
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import httpx
import pandas as pd
import streamlit as st

from src.analytics import (
    AI_MILESTONES,
    build_ai_timeline_chart,
    build_chunk_length_hist,
    build_chunks_per_doc_bar,
    build_format_donut,
    build_top_keywords_bar,
    compute_kpis,
)

API_BASE_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="NeuroLex RAG — Histoire de l'IA",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- DESIGN IMMERSIF : CONSTELLATION NEURONALE CONTINUE + GLASSMORPHISM ---
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Fond principal avec réseau neuronal SVG et halos synaptiques */
    [data-testid="stAppViewContainer"] {
        background-color: #060913;
        background-image:
            radial-gradient(circle at 12% 20%, rgba(99, 102, 241, 0.24) 0%, transparent 42%),
            radial-gradient(circle at 86% 24%, rgba(6, 182, 212, 0.18) 0%, transparent 40%),
            radial-gradient(circle at 52% 88%, rgba(139, 92, 246, 0.18) 0%, transparent 46%),
            url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='420' height='420' viewBox='0 0 420 420'%3E%3Cg fill='none' stroke='%236366f1' stroke-opacity='0.15' stroke-width='1'%3E%3Cpath d='M40 60 L150 110 L260 50 L370 120 M150 110 L110 230 L230 260 L340 210 M260 50 L230 260 M110 230 L50 350 L190 370 L320 340 L370 120 M230 260 L190 370'/%3E%3Cpath stroke='%2306b6d4' stroke-opacity='0.13' d='M150 110 L340 210 M40 60 L110 230 M260 50 L370 120 M190 370 L340 210'/%3E%3C/g%3E%3Cg%3E%3Ccircle cx='40' cy='60' r='3' fill='%2338bdf8' fill-opacity='0.5'/%3E%3Ccircle cx='150' cy='110' r='4.5' fill='%23818cf8' fill-opacity='0.6'/%3E%3Ccircle cx='260' cy='50' r='3.5' fill='%2338bdf8' fill-opacity='0.5'/%3E%3Ccircle cx='370' cy='120' r='4' fill='%23a78bfa' fill-opacity='0.55'/%3E%3Ccircle cx='110' cy='230' r='4' fill='%2338bdf8' fill-opacity='0.55'/%3E%3Ccircle cx='230' cy='260' r='5' fill='%236366f1' fill-opacity='0.65'/%3E%3Ccircle cx='340' cy='210' r='3.5' fill='%2322d3ee' fill-opacity='0.5'/%3E%3Ccircle cx='50' cy='350' r='3' fill='%23818cf8' fill-opacity='0.45'/%3E%3Ccircle cx='190' cy='370' r='4' fill='%2338bdf8' fill-opacity='0.55'/%3E%3Ccircle cx='320' cy='340' r='3.5' fill='%23a78bfa' fill-opacity='0.5'/%3E%3C/g%3E%3C/svg%3E");
        background-attachment: fixed;
    }

    /* En-tête transparent pour laisser le bouton ouvrir/fermer la barre latérale visible */
    [data-testid="stHeader"] {
        background: transparent !important;
    }

    /* Boutons d'ouverture / fermeture de la barre latérale bien visibles */
    [data-testid="stSidebarCollapseButton"] button,
    [data-testid="stExpandSidebarButton"] button,
    [data-testid="collapsedControl"] button {
        background: rgba(15, 23, 42, 0.85) !important;
        border: 1px solid rgba(99, 102, 241, 0.5) !important;
        border-radius: 10px !important;
        color: #E0E7FF !important;
        backdrop-filter: blur(10px);
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.35);
    }
    [data-testid="stSidebarCollapseButton"] button:hover,
    [data-testid="stExpandSidebarButton"] button:hover,
    [data-testid="collapsedControl"] button:hover {
        border-color: #38BDF8 !important;
        background: rgba(30, 41, 59, 0.95) !important;
    }

    /* Barre latérale en verre dépoli laissant voir le fond constellation à gauche */
    [data-testid="stSidebar"],
    [data-testid="stSidebar"] > div:first-child {
        background: linear-gradient(180deg, rgba(8, 13, 28, 0.62) 0%, rgba(12, 19, 38, 0.68) 100%) !important;
        backdrop-filter: blur(10px);
        border-right: 1px solid rgba(99, 102, 241, 0.28);
    }

    /* Style des discussions dans la barre latérale façon Gemini */
    [data-testid="stSidebar"] div[data-testid="stHorizontalBlock"] button[kind="secondary"] {
        background: transparent !important;
        border: 1px solid transparent !important;
        color: #CBD5E1 !important;
        text-align: left !important;
        justify-content: flex-start !important;
        padding: 0.42rem 0.65rem !important;
        border-radius: 10px !important;
        font-weight: 500 !important;
        font-size: 0.86rem !important;
        transition: background 0.15s ease, color 0.15s ease;
    }
    [data-testid="stSidebar"] div[data-testid="stHorizontalBlock"] button[kind="secondary"]:hover {
        background: rgba(99, 102, 241, 0.16) !important;
        color: #F8FAFC !important;
    }
    [data-testid="stSidebar"] div[data-testid="stHorizontalBlock"] button[kind="primary"] {
        background: rgba(99, 102, 241, 0.28) !important;
        border: 1px solid rgba(129, 140, 248, 0.45) !important;
        color: #FFFFFF !important;
        text-align: left !important;
        justify-content: flex-start !important;
        padding: 0.42rem 0.65rem !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
        font-size: 0.86rem !important;
    }

    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
        max-width: 1360px;
    }

    /* Bannière d'en-tête */
    .hero-card {
        position: relative;
        overflow: hidden;
        background: linear-gradient(135deg, rgba(17, 25, 48, 0.84) 0%, rgba(26, 36, 68, 0.78) 50%, rgba(15, 23, 42, 0.88) 100%);
        backdrop-filter: blur(18px);
        border: 1px solid rgba(99, 102, 241, 0.42);
        border-radius: 20px;
        padding: 1.55rem 2rem;
        margin-bottom: 1.35rem;
        box-shadow: 0 18px 45px rgba(0, 0, 0, 0.45), inset 0 1px 0 rgba(255, 255, 255, 0.08);
    }
    .hero-card::after {
        content: "";
        position: absolute;
        top: -50%;
        right: -10%;
        width: 340px;
        height: 340px;
        background: radial-gradient(circle, rgba(56, 189, 248, 0.18) 0%, transparent 70%);
        pointer-events: none;
    }
    .hero-kicker {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.12em;
        color: #38BDF8;
        margin-bottom: 0.35rem;
    }
    .hero-title {
        font-size: 2rem;
        font-weight: 800;
        background: linear-gradient(90deg, #FFFFFF 0%, #C7D2FE 55%, #67E8F9 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
        letter-spacing: -0.025em;
    }
    .hero-subtitle {
        color: #CBD5E1;
        font-size: 0.96rem;
        margin-top: 0.4rem;
        margin-bottom: 0.9rem;
    }
    .badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.55rem;
    }
    .badge {
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        padding: 0.3rem 0.8rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background: rgba(99, 102, 241, 0.18);
        color: #E0E7FF;
        border: 1px solid rgba(129, 140, 248, 0.38);
        backdrop-filter: blur(8px);
    }
    .badge-green {
        background: rgba(16, 185, 129, 0.18);
        color: #6EE7B7;
        border: 1px solid rgba(52, 211, 153, 0.42);
    }
    .badge-cyan {
        background: rgba(6, 182, 212, 0.16);
        color: #67E8F9;
        border: 1px solid rgba(34, 211, 238, 0.38);
    }

    /* Onglets principaux Streamlit */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
        background: rgba(13, 19, 36, 0.65);
        padding: 0.4rem;
        border-radius: 14px;
        border: 1px solid rgba(148, 163, 184, 0.16);
        backdrop-filter: blur(12px);
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 10px;
        padding: 0.5rem 1rem;
        font-weight: 600;
        color: #94A3B8;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.35), rgba(6, 182, 212, 0.25)) !important;
        color: #F8FAFC !important;
        border: 1px solid rgba(129, 140, 248, 0.45);
    }

    /* Cartes KPI */
    .kpi-card {
        background: rgba(15, 23, 42, 0.72);
        backdrop-filter: blur(14px);
        border: 1px solid rgba(99, 102, 241, 0.24);
        border-radius: 16px;
        padding: 1.1rem 1.3rem;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.25);
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    .kpi-card:hover {
        transform: translateY(-2px);
        border-color: rgba(56, 189, 248, 0.55);
    }
    .kpi-label {
        color: #94A3B8;
        font-size: 0.78rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }
    .kpi-value {
        color: #F8FAFC;
        font-size: 1.8rem;
        font-weight: 800;
        margin: 0.25rem 0;
    }
    .kpi-sub {
        color: #38BDF8;
        font-size: 0.8rem;
        font-weight: 500;
    }

    /* Messages du chat */
    [data-testid="stChatMessage"] {
        background: rgba(15, 23, 42, 0.74);
        backdrop-filter: blur(14px);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 16px;
        padding: 1rem 1.25rem;
        margin-bottom: 0.75rem;
        box-shadow: 0 6px 20px rgba(0, 0, 0, 0.22);
    }

    /* Cartes de sources */
    .source-card {
        background: rgba(9, 14, 28, 0.85);
        border-left: 3px solid #38BDF8;
        border-top: 1px solid rgba(99, 102, 241, 0.2);
        border-right: 1px solid rgba(99, 102, 241, 0.2);
        border-bottom: 1px solid rgba(99, 102, 241, 0.2);
        border-radius: 10px;
        padding: 0.8rem 1rem;
        margin-bottom: 0.6rem;
    }
    .source-header {
        font-weight: 700;
        color: #E0E7FF;
        font-size: 0.88rem;
        margin-bottom: 0.3rem;
    }
    .source-excerpt {
        color: #CBD5E1;
        font-size: 0.84rem;
        line-height: 1.5;
    }

    /* Encadré jalon chronologique */
    .milestone-box {
        background: rgba(15, 23, 42, 0.78);
        backdrop-filter: blur(14px);
        border: 1px solid rgba(56, 189, 248, 0.35);
        border-radius: 16px;
        padding: 1.3rem 1.5rem;
        margin-top: 0.75rem;
        box-shadow: 0 10px 28px rgba(0, 0, 0, 0.28);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# --- FONCTIONS API ---
@st.cache_data(ttl=15)
def fetch_api_status() -> dict:
    try:
        with httpx.Client(timeout=3.0) as client:
            r = client.get(f"{API_BASE_URL}/status")
            r.raise_for_status()
            return r.json()
    except Exception:
        return {"status": "offline", "indexed_chunks": 0}


@st.cache_data(ttl=30)
def fetch_models() -> list[str]:
    try:
        with httpx.Client(timeout=4.0) as client:
            r = client.get(f"{API_BASE_URL}/models")
            r.raise_for_status()
            return r.json().get("models", ["llama3.1:8b-instruct-q4_K_M"])
    except Exception:
        return ["llama3.1:8b-instruct-q4_K_M", "mistral:7b", "qwen2.5:7b"]


@st.cache_data(ttl=30)
def fetch_documents() -> list[dict]:
    try:
        with httpx.Client(timeout=5.0) as client:
            r = client.get(f"{API_BASE_URL}/documents")
            r.raise_for_status()
            return r.json().get("documents", [])
    except Exception:
        return []


def query_rag_api(question: str, model: str, top_k: int, min_score: float, format_filter: str) -> dict:
    payload = {
        "question": question,
        "model": model,
        "top_k": top_k,
        "min_score": min_score,
        "format_filter": None if format_filter == "Tous" else format_filter,
    }
    with httpx.Client(timeout=180.0) as client:
        r = client.post(f"{API_BASE_URL}/ask", json=payload)
        r.raise_for_status()
        return r.json()


# --- GESTION MULTI-CONVERSATIONS FAÇON GEMINI ---
def init_conversations():
    if "conversations" not in st.session_state:
        first_id = str(uuid.uuid4())[:8]
        st.session_state.conversations = {
            first_id: {
                "title": "Nouvelle discussion",
                "messages": [],
            }
        }
        st.session_state.active_conv_id = first_id


def create_new_conversation():
    new_id = str(uuid.uuid4())[:8]
    st.session_state.conversations[new_id] = {
        "title": "Nouvelle discussion",
        "messages": [],
    }
    st.session_state.active_conv_id = new_id


def delete_conversation(conv_id: str):
    convs = st.session_state.conversations
    if conv_id in convs:
        del convs[conv_id]
    if not convs:
        create_new_conversation()
    elif st.session_state.active_conv_id == conv_id:
        st.session_state.active_conv_id = next(iter(convs.keys()))


init_conversations()
status_info = fetch_api_status()
is_online = status_info.get("status") == "online"

# --- BARRE LATÉRALE GAUCHE (STYLE GEMINI) ---
with st.sidebar:
    if st.button("Nouveau chat", use_container_width=True, type="primary"):
        create_new_conversation()
        st.rerun()

    st.write("")
    # Liste directe des discussions cliquables façon Gemini (sans bouton radio ni compteur)
    for cid, conv_data in list(st.session_state.conversations.items()):
        is_active = cid == st.session_state.active_conv_id
        col_title, col_del = st.columns([5, 1], gap="small")
        with col_title:
            if st.button(
                conv_data["title"],
                key=f"select_conv_{cid}",
                use_container_width=True,
                type="primary" if is_active else "secondary",
            ):
                if not is_active:
                    st.session_state.active_conv_id = cid
                    st.rerun()
        with col_del:
            if st.button("✕", key=f"del_conv_{cid}", use_container_width=True, help="Supprimer"):
                delete_conversation(cid)
                st.rerun()

    st.divider()
    st.markdown("### Paramètres RAG")

    if is_online:
        st.success(f"API en ligne • {status_info.get('indexed_chunks', 0):,} chunks".replace(",", " "))
    else:
        st.error("API FastAPI hors ligne (`127.0.0.1:8000`)")

    available_models = fetch_models()
    default_idx = (
        available_models.index("llama3.1:8b-instruct-q4_K_M")
        if "llama3.1:8b-instruct-q4_K_M" in available_models
        else 0
    )
    selected_model = st.selectbox("Modèle LLM local (Ollama)", options=available_models, index=default_idx)

    top_k = st.slider(
        "Nombre de passages (Top-K)",
        min_value=1,
        max_value=15,
        value=8,
        help="Nombre de chunks les plus proches extraits de ChromaDB et envoyés au LLM.",
    )
    min_score = st.slider(
        "Seuil minimal de similarité",
        min_value=0.50,
        max_value=0.95,
        value=0.79,
        step=0.01,
        help="Score cosinus minimum exigé pour accepter un passage (verrou anti-hallucination).",
    )
    format_filter = st.selectbox("Filtrer par format", options=["Tous", "pdf", "html", "docx", "txt"])

# --- EN-TÊTE PRINCIPAL ---
st.markdown(
    f"""
    <div class="hero-card">
        <div class="hero-kicker">SYSTÈME SOUVERAIN DE RECHERCHE AUGMENTÉE • ARCHIVES IA 1943–2024</div>
        <div class="hero-title">NeuroLex RAG — Histoire de l'Intelligence Artificielle</div>
        <div class="hero-subtitle">
            Exploration sémantique cross-lingue et synthèse sourcée sur 21 publications scientifiques et encyclopédiques fondatrices.
        </div>
        <div class="badge-row">
            <span class="badge badge-green">{"● API Connectée" if is_online else "○ API Hors ligne"}</span>
            <span class="badge">21 documents • 421 pages</span>
            <span class="badge badge-cyan">2 849 chunks vectorisés (384d)</span>
            <span class="badge">Modèle actif : {selected_model}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_chat, tab_timeline, tab_analytics, tab_corpus = st.tabs(
    [
        "💬 Chat documentaire",
        "🕰️ Chronologie de l'IA (1943–2024)",
        "📊 Analyse exploratoire",
        "📚 Corpus indexé",
    ]
)

# ==============================================================================
# ONGLET 1 : CHAT DOCUMENTAIRE
# ==============================================================================
with tab_chat:
    active_conv = st.session_state.conversations[st.session_state.active_conv_id]

    if not active_conv["messages"]:
        st.markdown("#### Questions rapides pour démarrer")
        suggestions = [
            "Quel score BLEU le modèle Transformer atteint-il sur WMT 2014 anglais-français ?",
            "Comment fonctionne le pré-entraînement MLM de BERT ?",
            "Quel est le rôle des paramètres beta et gamma dans l'objectif PPO-ptx du RLHF ?",
            "Quel est le prix du Bitcoin aujourd'hui ? (test hors corpus)",
        ]
        cols = st.columns(2)
        for idx, sug in enumerate(suggestions):
            if cols[idx % 2].button(sug, key=f"sug_{st.session_state.active_conv_id}_{idx}", use_container_width=True):
                st.session_state.pending_prompt = sug
                st.rerun()

    # Affichage des messages de la conversation active
    for msg in active_conv["messages"]:
        with st.chat_message(msg["role"], avatar="🧑‍💻" if msg["role"] == "user" else "🧠"):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                meta_txt = (
                    f"Modèle : `{msg.get('model', selected_model)}` • "
                    f"Temps : `{msg.get('elapsed', 0):.2f} s` • "
                    f"Score max : `{msg.get('max_score', 0):.4f}`"
                )
                st.caption(meta_txt)
                sources = msg.get("sources", [])
                if sources:
                    with st.expander(f"Sources mobilisées ({len(sources)})", expanded=False):
                        for s in sources:
                            st.markdown(
                                f"""
                                <div class="source-card">
                                    <div class="source-header">
                                        {s['fichier']} — Page {s['page']} &nbsp;|&nbsp; Similarité : {s['score_similarite']*100:.1f}%
                                    </div>
                                    <div class="source-excerpt">{s['extrait'][:360]}...</div>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )

    user_input = st.chat_input("Pose ta question sur l'histoire des réseaux de neurones et des LLM...")
    prompt_to_run = st.session_state.pop("pending_prompt", None) or user_input

    if prompt_to_run:
        if not active_conv["messages"]:
            active_conv["title"] = prompt_to_run[:28] + ("..." if len(prompt_to_run) > 28 else "")

        active_conv["messages"].append({"role": "user", "content": prompt_to_run})
        with st.chat_message("user", avatar="🧑‍💻"):
            st.markdown(prompt_to_run)

        with st.chat_message("assistant", avatar="🧠"):
            if not is_online:
                err_msg = "L'API FastAPI est hors ligne. Lance `startNeuroLex.bat` ou `uvicorn src.api:app --reload`."
                st.error(err_msg)
                active_conv["messages"].append({"role": "assistant", "content": err_msg})
            else:
                with st.spinner(f"Recherche sémantique (Top-{top_k}) et génération avec {selected_model}..."):
                    try:
                        res = query_rag_api(prompt_to_run, selected_model, top_k, min_score, format_filter)
                        answer = res["reponse"]
                        sources = res.get("sources", [])
                        elapsed = res.get("elapsed_seconds", 0.0)
                        max_sc = res.get("max_score", 0.0)

                        st.markdown(answer)
                        st.caption(
                            f"Modèle : `{selected_model}` • Temps : `{elapsed:.2f} s` • Score max : `{max_sc:.4f}`"
                        )
                        if sources:
                            with st.expander(f"Sources mobilisées ({len(sources)})", expanded=True):
                                for s in sources:
                                    st.markdown(
                                        f"""
                                        <div class="source-card">
                                            <div class="source-header">
                                                {s['fichier']} — Page {s['page']} &nbsp;|&nbsp; Similarité : {s['score_similarite']*100:.1f}%
                                            </div>
                                            <div class="source-excerpt">{s['extrait'][:360]}...</div>
                                        </div>
                                        """,
                                        unsafe_allow_html=True,
                                    )
                        active_conv["messages"].append(
                            {
                                "role": "assistant",
                                "content": answer,
                                "sources": sources,
                                "model": selected_model,
                                "elapsed": elapsed,
                                "max_score": max_sc,
                            }
                        )
                    except Exception as exc:
                        st.error(f"Erreur lors de l'appel API : {exc}")

# ==============================================================================
# ONGLET 2 : FRISE CHRONOLOGIQUE INTERACTIVE DE L'IA (1943–2024)
# ==============================================================================
with tab_timeline:
    st.markdown("### Des neurones formels aux grands modèles de langage")
    st.caption(
        "Explore les 10 étapes clés couvertes par le corpus NeuroLex RAG et interroge directement le document associé."
    )

    st.plotly_chart(build_ai_timeline_chart(), use_container_width=True)

    milestone_options = [f"{m['annee']} — {m['titre']}" for m in AI_MILESTONES]
    selected_label = st.selectbox("Inspecter une étape historique en détail :", milestone_options, index=6)
    selected_m = AI_MILESTONES[milestone_options.index(selected_label)]

    st.markdown(
        f"""
        <div class="milestone-box">
            <span class="badge">{selected_m['ere']}</span>
            <h4 style="margin: 0.65rem 0 0.25rem 0; color: #F8FAFC;">{selected_m['annee']} — {selected_m['titre']}</h4>
            <p style="color: #94A3B8; margin-bottom: 0.6rem;"><strong>Auteurs :</strong> {selected_m['auteurs']}</p>
            <p style="color: #E2E8F0; line-height: 1.55;">{selected_m['apport']}</p>
            <p style="color: #38BDF8; font-size: 0.88rem; margin-bottom: 0;"><strong>Source indexée dans le corpus :</strong> <code>{selected_m['source']}</code></p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")
    if st.button(f"Poser la question associée dans le Chat : « {selected_m['question_suggerée']} »", type="primary"):
        create_new_conversation()
        st.session_state.pending_prompt = selected_m["question_suggerée"]
        st.info("Question envoyée ! Clique sur l'onglet **💬 Chat documentaire** en haut à gauche.")

# ==============================================================================
# ONGLET 3 : ANALYSE EXPLORATOIRE & DATAVIZ
# ==============================================================================
with tab_analytics:
    kpis = compute_kpis()
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(
        f"""<div class="kpi-card"><div class="kpi-label">Documents sources</div><div class="kpi-value">{kpis['total_docs']} fichiers</div><div class="kpi-sub">↑ {kpis['total_pages']} pages extraites</div></div>""",
        unsafe_allow_html=True,
    )
    c2.markdown(
        f"""<div class="kpi-card"><div class="kpi-label">Passages indexés</div><div class="kpi-value">{kpis['total_chunks']:,}</div><div class="kpi-sub">↑ Vecteurs 384 dimensions</div></div>""".replace(",", " "),
        unsafe_allow_html=True,
    )
    c3.markdown(
        f"""<div class="kpi-card"><div class="kpi-label">Volume textuel</div><div class="kpi-value">{kpis['total_chars']:,} car.</div><div class="kpi-sub">↑ ~260 000 mots</div></div>""".replace(",", " "),
        unsafe_allow_html=True,
    )
    c4.markdown(
        f"""<div class="kpi-card"><div class="kpi-label">Taille moyenne chunk</div><div class="kpi-value">{kpis['mean_chunk_len']} car.</div><div class="kpi-sub">↑ Médiane : {kpis['median_chunk_len']} car.</div></div>""",
        unsafe_allow_html=True,
    )

    st.write("")
    col_left, col_right = st.columns(2)
    with col_left:
        st.plotly_chart(build_format_donut(), use_container_width=True)
    with col_right:
        kw_fmt = st.selectbox("Filtrer l'analyse lexicale par format :", ["Tous", "pdf", "html", "docx", "txt"], key="kw_fmt")
        st.plotly_chart(build_top_keywords_bar(format_filter=kw_fmt), use_container_width=True)

    col_b1, col_b2 = st.columns(2)
    with col_b1:
        st.plotly_chart(build_chunk_length_hist(), use_container_width=True)
    with col_b2:
        st.plotly_chart(build_chunks_per_doc_bar(), use_container_width=True)

# ==============================================================================
# ONGLET 4 : CORPUS INDEXÉ
# ==============================================================================
with tab_corpus:
    st.markdown("### Inventaire des documents indexés dans ChromaDB")
    docs = fetch_documents()
    if not docs:
        st.warning("Aucun document récupéré. Vérifie que l'API FastAPI est démarrée.")
    else:
        search_doc = st.text_input("Rechercher un fichier ou un titre dans le corpus :", "")
        df_docs = pd.DataFrame(docs)
        if search_doc.strip():
            mask = df_docs["fichier"].str.contains(search_doc, case=False, na=False) | df_docs["titre"].str.contains(
                search_doc, case=False, na=False
            )
            df_docs = df_docs[mask]

        st.dataframe(
            df_docs[["fichier", "titre", "format", "chunks_count", "licence", "url"]],
            use_container_width=True,
            hide_index=True,
            column_config={
                "fichier": "Fichier source",
                "titre": "Titre du document",
                "format": "Format",
                "chunks_count": st.column_config.NumberColumn("Chunks indexés", format="%d"),
                "licence": "Licence",
                "url": st.column_config.LinkColumn("Lien source"),
            },
        )