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

====================================================================
COMPARATIF DES OUTILS DE PARSING ET PRÉTRAITEMENT (ÉTAPE 2)
====================================================================

1. FORMAT PDF
- Outils proposés : pypdf vs pdfplumber
- Avantages / Limites : pypdf est très rapide et léger sur des PDF textuels natifs (comme arXiv) ; pdfplumber analyse finement les coordonnées géométriques et tableaux mais est 5 à 10x plus lent.
- Choix retenu & Justification : pypdf (avec repli possible sur pdfplumber). Nos 10 PDF arXiv sont des documents scientifiques natifs sans tableaux complexes scannés.

2. FORMAT HTML
- Outils proposés : trafilatura vs BeautifulSoup
- Avantages / Limites : trafilatura détecte automatiquement le corps principal d'un article web ; BeautifulSoup offre un contrôle chirurgical sur les balises DOM (#mw-content-text sur Wikipédia).
- Choix retenu & Justification : trafilatura + BeautifulSoup. trafilatura extrait le texte principal sans menus, et BeautifulSoup permet de cibler précisément le conteneur d'article Wikipédia et retirer les boîtes de références.

3. FORMAT WORD (.DOCX)
- Outils proposés : python-docx
- Avantages / Limites : Standard open-source unique pour lire paragraphes et tableaux .docx sans dépendance externe.
- Choix retenu & Justification : python-docx pour une extraction directe des paragraphes et cellules de tableaux.

4. NETTOYAGE & NORMALISATION
- Outils proposés : re (Regex) + unicodedata
- Avantages / Limites : Natifs en Python, zéro dépendance, contrôle exact sur les règles de normalisation.
- Choix retenu & Justification : re + unicodedata pour la normalisation Unicode (NFKC), la suppression des césures en fin de ligne et le nettoyage des espaces.