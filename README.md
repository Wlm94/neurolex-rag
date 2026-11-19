# NeuroLex RAG — Histoire de l'IA

## Thématique délimitée
L'évolution des réseaux de neurones et des modèles de langage (1950–2024) : des premiers modèles de neurones formels et du perceptron aux architectures modernes basées sur l'attention (Transformers, BERT, GPT) et l'alignement par renforcement (RLHF).

## Structure du dépôt
- `data/raw/` : Corpus local de 21 documents bruts (PDF, HTML, DOCX, TXT) — exclu du versionnement Git via `.gitignore`.
- `data/processed/` : Corpus unifié et nettoyé (`corpus_clean.json`) généré par le pipeline de parsing — exclu de Git via `.gitignore`.
- `src/parse_corpus.py` : Pipeline d'extraction multi-formats, de nettoyage Regex et de normalisation Unicode.
- `sources.csv` : Inventaire complet des 21 sources avec titres, URLs exactes, dates d'accès et licences.
- `questions.md` : Jeu de validation composé de 11 questions factuelles ancrées dans le corpus et 2 questions hors corpus.
- `check_corpus.py` : Script Python de contrôle d'intégrité du corpus brut.
- `requirements.txt` : Liste des dépendances Python de l'environnement virtuel.

## Choix techniques — Étape 2 (Parsing et prétraitement)
- **PDF (`pypdf`)** : Choisi pour sa rapidité d'exécution sur des articles scientifiques natifs (arXiv) avec extraction page par page afin de préserver la traçabilité des sources.
- **HTML (`trafilatura` + `BeautifulSoup`)** : `trafilatura` isole automatiquement le corps principal des articles Wikipédia sans les menus de navigation ; `BeautifulSoup` sert de repli ciblé sur le conteneur `#mw-content-text`.
- **Word (`python-docx`)** : Extraction directe des paragraphes et tableaux des fichiers `.docx`.
- **Nettoyage (`re` + `unicodedata`)** : Normalisation Unicode (`NFKC`), recollement des mots coupés en fin de ligne dans les PDF, suppression des appels de notes (`[1]`, `[edit]`) et normalisation des espaces.