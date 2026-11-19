# NeuroLex RAG — Histoire de l'IA

## Thématique délimitée
L'évolution des réseaux de neurones et des modèles de langage (1950–2024) : des premiers modèles de neurones formels et du perceptron aux architectures modernes basées sur l'attention (Transformers, BERT, GPT) et l'alignement par renforcement (RLHF).

## Structure du dépôt
- `data/raw/` : Corpus local de 21 documents bruts (PDF, HTML, DOCX, TXT) — exclu du versionnement Git via `.gitignore`.
- `data/processed/` : Corpus nettoyé (`corpus_clean.json`), passages découpés (`chunks.json`) et vecteurs (`embeddings.npy`) — exclu de Git via `.gitignore`.
- `src/parse_corpus.py` : Pipeline d'extraction multi-formats, de nettoyage Regex et de normalisation Unicode.
- `src/chunk_and_embed.py` : Découpage récursif, benchmark des tailles de chunks et vectorisation locale.
- `sources.csv` : Inventaire complet des 21 sources avec titres, URLs exactes, dates d'accès et licences.
- `questions.md` : Jeu de validation composé de 11 questions factuelles ancrées dans le corpus et 2 questions hors corpus.
- `check_corpus.py` : Script Python de contrôle d'intégrité du corpus brut.
- `requirements.txt` : Liste des dépendances Python de l'environnement virtuel.

## Choix techniques — Étape 2 (Parsing et prétraitement)

| Format / Étape | Outils comparés | Choix retenu & Justification |
| :--- | :--- | :--- |
| **PDF** | `pypdf` vs `pdfplumber` | **`pypdf`** : rapide et léger sur des articles scientifiques natifs (arXiv), avec extraction page par page pour conserver la traçabilité des citations. |
| **HTML** | `trafilatura` vs `BeautifulSoup` | **`trafilatura` + `BeautifulSoup`** : `trafilatura` isole automatiquement le corps principal des articles Wikipédia sans les menus ; `BeautifulSoup` sert de repli ciblé sur `#mw-content-text`. |
| **Word (`.docx`)** | `python-docx` | **`python-docx`** : extraction directe des paragraphes et tableaux sans dépendance externe. |
| **Nettoyage** | `re` + `unicodedata` | **`re` + `unicodedata`** : normalisation Unicode (`NFKC`), recollement des mots coupés en fin de ligne dans les PDF, suppression des appels de notes (`[1]`, `[edit]`) et normalisation des espaces. |

## Choix techniques — Étape 3 (Chunking et vectorisation locale)

| Brique technique | Options comparées | Choix retenu & Justification |
| :--- | :--- | :--- |
| **Découpage (`Chunking`)** | Taille fixe brute vs `RecursiveCharacterTextSplitter` vs découpage sémantique | **`RecursiveCharacterTextSplitter` (`langchain-text-splitters`)** : découpe hiérarchiquement aux fins de paragraphes (`\n\n`), puis de phrases (`. `), puis de mots, préservant l'intégrité des phrases scientifiques tout en respectant une taille cible et un chevauchement exacts. |
| **Modèle d'embedding local** | `all-MiniLM-L6-v2` (EN seul) vs `intfloat/multilingual-e5-small` vs `BAAI/bge-m3` | **`intfloat/multilingual-e5-small`** (384 dimensions, ~470 Mo) : notre corpus mélange des articles arXiv/Wikipédia en anglais et des pages Wikipédia en français, alors que les requêtes sont en français. Ce modèle permet la recherche cross-lingue (question FR $\rightarrow$ passage EN) rapidement en local. |
| **Calcul vectoriel** | `numpy` | **`numpy`** : normalisation L2 des vecteurs et calcul matriciel rapide de la similarité cosinus. |

### Benchmark expérimental des tailles de chunks
- `chunk_size=300, overlap=50` $\rightarrow$ 7 871 chunks (score cosinus Top-1 moyen : `0.8767`, contexte trop fragmenté).
- **`chunk_size=800, overlap=150` (retenu)** $\rightarrow$ **2 849 chunks** (score cosinus Top-1 moyen : **`0.8853`**, taille moyenne : 665 caractères, 3/3 sources exactes retrouvées en Top-1).
- `chunk_size=1500, overlap=250` $\rightarrow$ 1 551 chunks (score cosinus Top-1 moyen : `0.8660`, contexte trop dilué).