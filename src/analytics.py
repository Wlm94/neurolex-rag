import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

ROOT_DIR = Path(__file__).resolve().parent.parent
CORPUS_CLEAN_PATH = ROOT_DIR / "data" / "processed" / "corpus_clean.json"
CHUNKS_PATH = ROOT_DIR / "data" / "processed" / "chunks.json"

STOPWORDS = {
    # Anglais
    "the", "and", "of", "to", "in", "a", "is", "for", "that", "on", "with", "as", "are", "by",
    "this", "be", "from", "or", "an", "at", "which", "we", "can", "it", "not", "have", "has",
    "was", "were", "their", "more", "also", "used", "using", "between", "such", "into", "than",
    "each", "other", "both", "these", "its", "they", "been", "all", "one", "two", "first", "new",
    "where", "when", "only", "different", "based", "set", "over", "use", "about", "after", "most",
    "many", "through", "while", "however", "same", "some", "may", "but", "our", "per", "et", "al",
    "fig", "figure", "table", "section", "http", "https", "www", "org", "arxiv", "pdf", "wikipedia",
    # Français
    "les", "des", "une", "dans", "pour", "par", "sur", "avec", "est", "sont", "plus", "qui", "que",
    "aux", "cette", "ces", "comme", "entre", "être", "avoir", "fait", "peut", "dont", "sans", "sous",
    "vers", "chez", "ainsi", "alors", "donc", "mais", "ou", "ni", "car", "très", "tout", "tous",
    "toute", "toutes", "autre", "autres", "même", "mêmes", "aussi", "bien", "encore", "lors", "depuis",
    "modifier", "code", "article", "articles", "voir", "lien", "liens", "externes", "références",
    "notes", "catégorie", "portail", "consulté", "isbn", "doi", "page", "pages", "édition",
}

AI_MILESTONES = [
    {
        "annee": 1943,
        "label_court": "1943 • Neurone MCP",
        "y_pos": 1.1,
        "titre": "Neurone formel de McCulloch & Pitts",
        "ere": "1. Fondations connexionnistes (1943–1986)",
        "auteurs": "Warren McCulloch & Walter Pitts",
        "apport": "Premier modèle mathématique binaire du neurone biologique capable de calculer des fonctions logiques (ET, OU, NON).",
        "source": "mcculloch_pitts_neuron.txt",
        "question_suggerée": "Quelle fonction booléenne célèbre un neurone de McCulloch-Pitts ne peut-il pas représenter ?",
    },
    {
        "annee": 1957,
        "label_court": "1957 • Perceptron",
        "y_pos": -1.1,
        "titre": "Le Perceptron",
        "ere": "1. Fondations connexionnistes (1943–1986)",
        "auteurs": "Frank Rosenblatt",
        "apport": "Premier algorithme d'apprentissage supervisé ajustant automatiquement les poids synaptiques d'un classifieur linéaire.",
        "source": "Perceptron_Wikipedia.html",
        "question_suggerée": "Qu'est-ce que le Perceptron de Frank Rosenblatt et quelles sont ses limites ?",
    },
    {
        "annee": 1970,
        "label_court": "1970 • Rétropropagation",
        "y_pos": 1.1,
        "titre": "Rétropropagation du gradient (mode inverse)",
        "ere": "1. Fondations connexionnistes (1943–1986)",
        "auteurs": "Seppo Linnainmaa (puis Rumelhart, Hinton & Williams en 1986)",
        "apport": "Calcul efficace des gradients couche par couche permettant d'entraîner des réseaux de neurones multicouches profonds.",
        "source": "Backpropagation_Wikipedia.html",
        "question_suggerée": "Selon le rapport historique de Jürgen Schmidhuber, qui a publié en 1970 la rétropropagation ?",
    },
    {
        "annee": 1997,
        "label_court": "1997 • LSTM",
        "y_pos": -1.1,
        "titre": "Long Short-Term Memory (LSTM)",
        "ere": "2. Séquences & Récurrence (1997–2014)",
        "auteurs": "Sepp Hochreiter & Jürgen Schmidhuber",
        "apport": "Architecture récurrente à portes (entrée, oubli, sortie) résolvant la disparition du gradient sur les longues dépendances temporelles.",
        "source": "LSTM_A_Search_Space_Odyssey.pdf",
        "question_suggerée": "Combien de variantes de LSTM, de tâches représentatives et de runs expérimentaux l'étude de Greff et al. compare-t-elle ?",
    },
    {
        "annee": 2013,
        "label_court": "2013 • Word2Vec",
        "y_pos": 1.55,
        "titre": "Word2Vec (Skip-gram & CBOW)",
        "ere": "2. Séquences & Récurrence (1997–2014)",
        "auteurs": "Tomas Mikolov et al. (Google)",
        "apport": "Plongements lexicaux denses (word embeddings) capturant les relations sémantiques et syntaxiques dans un espace vectoriel continu.",
        "source": "efficient_estimation_of_word_representations_in_vector_space.pdf",
        "question_suggerée": "Quelles sont les tailles de fenêtre de contexte recommandées par les auteurs de Word2Vec respectivement pour Skip-gram et CBOW ?",
    },
    {
        "annee": 2014,
        "label_court": "2014 • Attention (RNNsearch)",
        "y_pos": -1.55,
        "titre": "Mécanisme d'Attention en Traduction (RNNsearch)",
        "ere": "2. Séquences & Récurrence (1997–2014)",
        "auteurs": "Dzmitry Bahdanau, Kyunghyun Cho & Yoshua Bengio",
        "apport": "Alignement dynamique entre mots sources et cibles sans compresser toute la phrase dans un vecteur fixe unique.",
        "source": "NEURAL_MACHINE_TRANSLATION.pdf",
        "question_suggerée": "Quel score BLEU le modèle RNNsearch-50 obtient-il sur l'ensemble de test complet ?",
    },
    {
        "annee": 2017,
        "label_court": "2017 • Transformer",
        "y_pos": 0.72,
        "titre": "Architecture Transformer (« Attention Is All You Need »)",
        "ere": "3. Révolution Transformers (2017–2020)",
        "auteurs": "Ashish Vaswani et al. (Google Brain)",
        "apport": "Suppression totale de la récurrence au profit de la Self-Attention multi-têtes, permettant une parallélisation massive sur GPU.",
        "source": "attention_is_all_you_need.pdf",
        "question_suggerée": "Quel score BLEU le modèle Transformer atteint-il sur WMT 2014 anglais-français ?",
    },
    {
        "annee": 2018,
        "label_court": "2018 • BERT",
        "y_pos": -0.72,
        "titre": "BERT (Pré-entraînement bidirectionnel)",
        "ere": "3. Révolution Transformers (2017–2020)",
        "auteurs": "Jacob Devlin et al. (Google AI)",
        "apport": "Encodeur Transformer bidirectionnel pré-entraîné par Masked Language Modeling (MLM) et Next Sentence Prediction.",
        "source": "BERT_pre-training_of_deep_bidirectional_transformers.pdf",
        "question_suggerée": "Dans le pré-entraînement de BERT par Masked Language Modeling (MLM), quel pourcentage de tokens est sélectionné ?",
    },
    {
        "annee": 2020,
        "label_court": "2020 • GPT-3 (175B)",
        "y_pos": 1.55,
        "titre": "GPT-3 & Apprentissage Few-Shot (175B paramètres)",
        "ere": "4. Grands Modèles & Alignement RLHF (2020–2024)",
        "auteurs": "Tom B. Brown et al. (OpenAI)",
        "apport": "Démonstration des lois d'échelle (scaling laws) : capacité d'adaptation en contexte sans mise à jour des poids.",
        "source": "language_Models_are_Few-Shot_Learners.pdf",
        "question_suggerée": "Combien de tailles de modèles GPT-3 Brown et al. ont-ils entraînées ?",
    },
    {
        "annee": 2022,
        "label_court": "2022 • InstructGPT (RLHF)",
        "y_pos": -1.55,
        "titre": "InstructGPT & Alignement par RLHF (PPO-ptx)",
        "ere": "4. Grands Modèles & Alignement RLHF (2020–2024)",
        "auteurs": "Long Ouyang et al. (OpenAI)",
        "apport": "Alignement des grands modèles de langage sur les intentions humaines par apprentissage par renforcement à partir de retours humains.",
        "source": "training_language_models_to_follow_instructions.pdf",
        "question_suggerée": "Dans l'objectif PPO-ptx utilisé pour l'alignement par RLHF, quel est le rôle des paramètres beta et gamma ?",
    },
]


def load_corpus_data() -> tuple[list[dict], list[dict]]:
    corpus = json.loads(CORPUS_CLEAN_PATH.read_text(encoding="utf-8")) if CORPUS_CLEAN_PATH.exists() else []
    chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8")) if CHUNKS_PATH.exists() else []
    return corpus, chunks


def compute_kpis() -> dict:
    corpus, chunks = load_corpus_data()
    total_docs = len(corpus)
    total_pages = sum(len(doc.get("contenu", [])) for doc in corpus)
    total_chunks = len(chunks)
    lengths = [len(c.get("text", "")) for c in chunks]
    total_chars = int(sum(lengths)) if lengths else 0
    mean_len = round(float(np.mean(lengths)), 1) if lengths else 0.0
    median_len = round(float(np.median(lengths)), 1) if lengths else 0.0
    return {
        "total_docs": total_docs,
        "total_pages": total_pages,
        "total_chunks": total_chunks,
        "total_chars": total_chars,
        "mean_chunk_len": mean_len,
        "median_chunk_len": median_len,
    }


def _apply_dark_layout(fig, title: str, height: int = 400):
    fig.update_layout(
        title=dict(text=title, font=dict(size=17, color="#F8FAFC")),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.45)",
        font=dict(color="#E2E8F0", size=12),
        height=height,
        margin=dict(l=20, r=20, t=55, b=25),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    return fig


def build_format_donut():
    corpus, _ = load_corpus_data()
    if not corpus:
        return go.Figure()
    df = pd.DataFrame([{"format": d.get("format", "inconnu")} for d in corpus])
    counts = df["format"].value_counts().reset_index()
    counts.columns = ["Format", "Documents"]

    fig = px.pie(
        counts,
        names="Format",
        values="Documents",
        hole=0.52,
        color="Format",
        color_discrete_map={
            "pdf": "#6366F1",
            "html": "#10B981",
            "docx": "#F59E0B",
            "txt": "#EC4899",
        },
    )
    fig.update_traces(textposition="inside", textinfo="label+percent")
    return _apply_dark_layout(fig, "Répartition des documents par format", height=380)


def build_top_keywords_bar(format_filter: str = "Tous", top_n: int = 12):
    _, chunks = load_corpus_data()
    if not chunks:
        return go.Figure()

    counter: Counter = Counter()
    for c in chunks:
        if format_filter != "Tous" and c.get("format", "").lower() != format_filter.lower():
            continue
        words = re.findall(r"[a-zA-ZÀ-ÿ]{3,}", c.get("text", "").lower())
        counter.update(w for w in words if w not in STOPWORDS)

    most_common = counter.most_common(top_n)
    if not most_common:
        return go.Figure()

    df = pd.DataFrame(most_common, columns=["Terme", "Occurrences"]).iloc[::-1]
    fig = px.bar(
        df,
        x="Occurrences",
        y="Terme",
        orientation="h",
        color="Occurrences",
        color_continuous_scale=["#38BDF8", "#6366F1", "#A855F7"],
    )
    fig.update_layout(coloraxis_showscale=False)
    return _apply_dark_layout(fig, f"Top {top_n} mots-clés stratégiques ({format_filter})", height=380)


def build_chunk_length_hist():
    _, chunks = load_corpus_data()
    if not chunks:
        return go.Figure()

    df = pd.DataFrame(
        [{"Taille": len(c.get("text", "")), "Format": c.get("format", "inconnu")} for c in chunks]
    )
    mean_val = df["Taille"].mean()

    fig = px.histogram(
        df,
        x="Taille",
        color="Format",
        nbins=30,
        color_discrete_map={
            "pdf": "#6366F1",
            "html": "#10B981",
            "docx": "#F59E0B",
            "txt": "#EC4899",
        },
        labels={"Taille": "Taille du passage (caractères)", "count": "Nombre de chunks"},
    )
    fig.add_vline(
        x=mean_val,
        line_dash="dash",
        line_color="#FACC15",
        annotation_text=f"Moyenne : {mean_val:.1f} car.",
        annotation_font_color="#FACC15",
    )
    return _apply_dark_layout(fig, "Distribution de la taille des passages (caractères)", height=400)


def build_chunks_per_doc_bar():
    _, chunks = load_corpus_data()
    if not chunks:
        return go.Figure()

    df = pd.DataFrame(
        [{"Document": c.get("fichier", "inconnu"), "Format": c.get("format", "inconnu")} for c in chunks]
    )
    grouped = df.groupby(["Document", "Format"]).size().reset_index(name="Chunks")
    grouped = grouped.sort_values("Chunks", ascending=True)

    fig = px.bar(
        grouped,
        x="Chunks",
        y="Document",
        color="Format",
        orientation="h",
        color_discrete_map={
            "pdf": "#6366F1",
            "html": "#10B981",
            "docx": "#F59E0B",
            "txt": "#EC4899",
        },
        labels={"Chunks": "Nombre de passages indexés"},
    )
    return _apply_dark_layout(fig, "Volume de passages indexés par document", height=540)


def build_ai_timeline_chart():
    """Construit une frise chronologique interactive sans chevauchement (1943–2024)."""
    df = pd.DataFrame(AI_MILESTONES)

    fig = px.scatter(
        df,
        x="annee",
        y="y_pos",
        color="ere",
        text="label_court",
        custom_data=["titre", "auteurs", "apport", "source", "annee"],
        color_discrete_sequence=["#38BDF8", "#10B981", "#A855F7", "#F59E0B"],
    )

    fig.add_hline(y=0, line_width=2, line_color="#334155")

    for _, row in df.iterrows():
        fig.add_shape(
            type="line",
            x0=row["annee"],
            y0=0,
            x1=row["annee"],
            y1=row["y_pos"],
            line=dict(color="#475569", width=1.5, dash="dot"),
        )

    fig.update_traces(
        marker=dict(size=15, line=dict(width=2, color="#0F172A")),
        textposition=["top center" if y > 0 else "bottom center" for y in df["y_pos"]],
        textfont=dict(size=11, color="#F8FAFC"),
        hovertemplate=(
            "<b>%{customdata[4]} — %{customdata[0]}</b><br>"
            "<i>%{customdata[1]}</i><br><br>"
            "%{customdata[2]}<br>"
            "<b>Source corpus :</b> %{customdata[3]}<extra></extra>"
        ),
    )

    fig.update_yaxes(visible=False, range=[-2.2, 2.2])
    fig.update_xaxes(
        title="Année de publication",
        range=[1936, 2029],
        gridcolor="rgba(148,163,184,0.12)",
        dtick=10,
    )
    fig.update_layout(
        title=dict(
            text="Frise chronologique interactive : des neurones formels aux LLM alignés (1943–2024)",
            font=dict(size=18, color="#F8FAFC"),
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.45)",
        font=dict(color="#E2E8F0"),
        height=460,
        margin=dict(l=20, r=20, t=70, b=35),
        legend=dict(
            title="Ère scientifique",
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="left",
            x=0,
            bgcolor="rgba(0,0,0,0)",
        ),
    )
    return fig