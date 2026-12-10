# NeuroLex RAG — Histoire de l'IA (1943–2024)

## Thématique délimitée
L'évolution des réseaux de neurones et des modèles de langage (1943–2024) : des premiers modèles de neurones formels de McCulloch & Pitts et du perceptron aux architectures modernes basées sur l'attention (Transformers, BERT, GPT) et l'alignement par renforcement (RLHF).

## Aperçu de l'interface

<p align="center">
  <img src="assets/Capture d’écran (461).png" alt="Interface Chat documentaire NeuroLex RAG" width="49%" />
  <img src="assets/Capture d’écran (459).png" alt="Frise chronologique interactive de l'IA (1943–2024)" width="49%" />  
  <img src="assets/question-hors-corpus.png" alt="Question hors corpus" width="49%" />
</p>

## Architecture du système

```text
data/raw/ (21 docs : PDF, HTML, DOCX, TXT)
   │
   ▼  [1. Ingestion & Nettoyage — src/parse_corpus.py]
data/processed/corpus_clean.json
   │
   ▼  [2. Découpage & Embeddings — src/chunk_and_embed.py]
data/processed/chunks.json + embeddings.npy (2 849 chunks, dim 384)
   │
   ▼  [3. Stockage Vectoriel — ChromaDB (data/chroma_db/)]
   │
   ▼  [4. API REST — FastAPI (src/api.py) + Moteur RAG (src/rag_engine.py)]
   │        ├── Recherche hybride cosinus + entités Top-K (intfloat/multilingual-e5-small)
   │        └── Génération locale (Ollama : llama3.1:8b-instruct-q4_K_M / mistral:7b / qwen2.5:7b)
   │
   ▼  [5. Interface Web & Dataviz — Streamlit (src/app_ui.py) + src/analytics.py]
        ├── Onglet 1 : Chat documentaire multi-sessions sourcé
        ├── Onglet 2 : Frise chronologique interactive de l'IA (1943–2024)
        ├── Onglet 3 : Analyse exploratoire (KPIs & graphiques interactifs Plotly)
        └── Onglet 4 : Explorateur des 21 documents indexés
```

## Structure du dépôt
- `data/raw/` : Corpus local de 21 documents bruts (PDF, HTML, DOCX, TXT) — exclu du versionnement Git via `.gitignore`.
- `data/processed/` : Corpus nettoyé (`corpus_clean.json`), passages découpés (`chunks.json`) et vecteurs (`embeddings.npy`) — exclu de Git via `.gitignore`.
- `data/chroma_db/` : Base de données vectorielle persistante ChromaDB (`chroma.sqlite3` + index HNSW) — exclue de Git via `.gitignore`.
- `assets/` : Captures d'écran de l'application web utilisées dans la documentation.
- `src/parse_corpus.py` : Pipeline d'extraction multi-formats, de nettoyage Regex et de normalisation Unicode.
- `src/chunk_and_embed.py` : Découpage récursif, benchmark des tailles de chunks et vectorisation locale.
- `src/rag_engine.py` : Moteur de génération RAG local (client Ollama, double verrou anti-hallucination, contexte 4 096 tokens et traçabilité des citations).
- `src/analytics.py` : Module d'analyse statistique du corpus (KPIs, répartition par format, fréquences lexicales, distribution des chunks et frise chronologique interactive 1943–2024).
- `src/api.py` : API REST FastAPI (`v1.4.0`) avec support CORS exposant l'indexation, la recherche hybride (sémantique + entités) et la génération RAG.
- `src/app_ui.py` : Interface web conversationnelle Streamlit multi-sessions connectée à l'API REST avec traçabilité des sources, frise chronologique et exploration du corpus.
- `.streamlit/config.toml` : Configuration du thème sombre personnalisé de l'interface web.
- `tests/test_pipeline.py` : Suite de tests unitaires et d'intégration automatisés (`pytest`).
- `evaluate.py` : Script de recette automatisé exécutant les 13 questions de validation de `questions.md`.
- `startNeuroLex.bat` : Lanceur automatique tout-en-un sous Windows (vérification Ollama + démarrage FastAPI + ouverture Streamlit).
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
| **Modèle d'embedding local** | `all-MiniLM-L6-v2` (EN seul) vs `intfloat/multilingual-e5-small` vs `BAAI/bge-m3` | **`intfloat/multilingual-e5-small`** (384 dimensions, ~470 Mo) : notre corpus mélange des articles arXiv/Wikipédia en anglais et des pages Wikipédia en français, alors que les requêtes sont en français. Ce modèle permet la recherche cross-lingue (question FR $\rightarrow$ passage EN) tout en restant 5× plus léger et rapide sur CPU que `BAAI/bge-m3`. |
| **Calcul vectoriel** | `numpy` | **`numpy`** : normalisation L2 des vecteurs et calcul matriciel rapide de la similarité cosinus. |

### Benchmark expérimental des tailles de chunks
- `chunk_size=300, overlap=50` $\rightarrow$ 7 871 chunks (score cosinus Top-1 moyen : `0.8767`, contexte trop fragmenté).
- **`chunk_size=800, overlap=150` (retenu)** $\rightarrow$ **2 849 chunks** (score cosinus Top-1 moyen : **`0.8853`**, taille moyenne : 664,7 caractères, médiane : 725 caractères).
- `chunk_size=1500, overlap=250` $\rightarrow$ 1 551 chunks (score cosinus Top-1 moyen : `0.8660`, contexte trop dilué).

## Choix techniques — Étape 4 (Base de données vectorielle et API REST)

| Brique technique | Options comparées | Choix retenu & Justification |
| :--- | :--- | :--- |
| **Base vectorielle locale** | `ChromaDB` vs `Qdrant` vs `FAISS` vs `pgvector` | **`ChromaDB` (`chromadb`)** : s'exécute en mode embarqué persistant (`PersistentClient` dans `data/chroma_db/`) sans serveur externe ni conteneur Docker obligatoire. Contrairement à `FAISS` (qui ne stocke que les vecteurs bruts sans métadonnées), à `Qdrant` (plus verbeux et pensé avant tout en mode client-serveur) ou à `pgvector` (qui impose un serveur PostgreSQL), ChromaDB stocke nativement vecteurs, textes et métadonnées avec filtrage `where` et distance cosinus. |
| **Framework API REST** | `FastAPI` + `Uvicorn` vs `Flask` | **`FastAPI` + `Uvicorn`** : validation stricte des schémas d'entrée/sortie via `Pydantic`, exécution performante et documentation interactive Swagger UI (`/docs`) générée automatiquement. |

### Réalisations et endpoints d'administration (`src/api.py`)
- **Stockage persistant** : 21 documents (2 849 passages vectorisés en 384 dimensions avec métadonnées `fichier`, `titre`, `page`, `format`, `url`, `licence`) enregistrés dans `data/chroma_db/`.
- `GET /status` : sonde de disponibilité retournant le modèle chargé, le nom de la collection et le compteur de passages indexés.
- `GET /documents` : inventaire des 21 fichiers stockés dans ChromaDB avec leur décompte exact de chunks.
- `GET /models` : liste les modèles LLM locaux disponibles dans Ollama (`/api/tags`).
- `POST /index` : pipeline automatisé complet (`parsing -> chunking -> embeddings -> upsert ChromaDB`).
- `POST /search` : recherche hybride (similarité cosinus + ciblage des entités nommées/années) avec filtrage optionnel par format (`pdf`, `html`, `docx`, `txt`).
- `DELETE /reset` : réinitialisation propre de la collection vectorielle.

## Choix techniques — Étape 5 (Moteur de recherche sémantique et pipeline RAG local)

| Brique technique | Options comparées | Choix retenu & Justification |
| :--- | :--- | :--- |
| **Moteur d'inférence local** | `Ollama` vs `llama.cpp` CLI | **`Ollama`** : serveur local léger (`127.0.0.1:11434`) exposant une API REST standardisée (`/api/chat`) permettant de basculer dynamiquement entre plusieurs modèles open-source sans recharger l'API FastAPI. |
| **Modèle LLM local** | `llama3.1:8b-instruct-q4_K_M` vs `mistral:7b` vs `qwen2.5:7b` vs `qwen2.5-coder:14b` | **`llama3.1:8b-instruct-q4_K_M`** (4,9 Go), **`mistral:7b`** (4,1 Go) et **`qwen2.5:7b`** (4,7 Go) : modèles généralistes quantifiés en 4 bits tenant dans les 8 Go de VRAM de la machine (contrairement à `qwen2.5-coder:14b` à 9 Go qui déborde en RAM), offrant une excellente compréhension cross-lingue anglais $\rightarrow$ français. |
| **Orchestration RAG** | Python modulaire maison (`src/rag_engine.py` + `httpx`) vs `LangChain` complet | **Architecture modulaire maison** : contrôle total et transparent sur la recherche hybride (phrase complète + entités/dates), le filtrage par seuil (`min_score = 0.79`, `Top-K = 8`), le prompt système anti-hallucination (`temperature = 0.0`, `num_ctx = 4096`) et la déduplication des citations `[fichier, p. X]`. |

### Sécurisation anti-hallucination et endpoint RAG
- **Double verrou de fiabilité** : court-circuit immédiat (< 0,1 s) si aucun passage n'atteint le seuil de similarité calibré (`min_score = 0.79`), couplé à un prompt système strict imposant le message de repli officiel lorsque l'information est absente du contexte.
- `POST /ask` : orchestre la recherche vectorielle Top-K dans ChromaDB, l'injection des passages dans le prompt structuré, la génération locale via Ollama et le retour JSON de la réponse avec ses sources tracées.

## Choix techniques — Étape 6 (Interface web front-end)

| Brique technique | Options comparées | Choix retenu & Justification |
| :--- | :--- | :--- |
| **Framework front-end** | `Streamlit` vs `Gradio` vs `HTML/CSS/JS` | **`Streamlit`** : développement 100 % Python cohérent avec le back-end, composants conversationnels natifs (`st.chat_message`, `st.chat_input`), panneau dépliable pour la traçabilité des sources (`st.expander`) et barre latérale rétractable permettant de gérer plusieurs sessions de discussion ainsi que les paramètres RAG (`Top-K`, seuil de similarité, modèle Ollama). |
| **Client HTTP** | `httpx` vs `requests` | **`httpx`** : déjà utilisé dans le moteur RAG, gestion propre des délais d'attente (`timeout=180s`) et des exceptions réseau lorsque l'API FastAPI ou Ollama est hors ligne. |

### Fonctionnalités et ergonomie de `src/app_ui.py`
- **Multi-sessions persistantes & design immersif** : création, sélection et suppression de plusieurs discussions dans la barre latérale rétractable (`st.session_state`), thème sombre sur fond constellation neuronale SVG et questions rapides au démarrage.
- **Traçabilité transparente** : sous chaque réponse générée, un volet dépliable `Sources mobilisées (N)` affiche le nom du fichier, le numéro de page exact, le score de similarité cosinus et l'extrait textuel mobilisé.
- **Explorateur et robustesse** : onglet dédié listant et filtrant les 21 documents indexés (`GET /documents`), vérification en direct de la disponibilité de l'API (`GET /status`) et messages d'erreur explicites sans plantage si le serveur est arrêté.

## Choix techniques — Étape 7 (Dataviz et analyse exploratoire)

| Brique technique | Options comparées | Choix retenu & Justification |
| :--- | :--- | :--- |
| **Visualisation interactive** | `Plotly` vs `Matplotlib` / `Seaborn` | **`Plotly` (`plotly.express`)** : graphiques interactifs (survol détaillé, zoom, filtrage dynamique) intégrés nativement à Streamlit via `st.plotly_chart` avec thème sombre harmonisé, contrairement aux exports statiques Matplotlib. |
| **Traitement statistique** | `pandas` + `numpy` | **`pandas` + `numpy`** : chargement des JSON nettoyés et découpés (`corpus_clean.json`, `chunks.json`), calcul des indicateurs descriptifs (moyenne, médiane, écart-type) et extraction des fréquences lexicales avec filtrage des mots vides bilingues (FR/EN). |

### Indicateurs et visualisations intégrés (`src/analytics.py` + onglets `Chronologie` & `Analyse exploratoire`)
- **Frise chronologique interactive (1943–2024)** : visualisation des 10 jalons majeurs couverts par le corpus (du neurone de McCulloch & Pitts à InstructGPT/RLHF) avec fiche détaillée et envoi direct de la question associée vers le chat.
- **Bandeau KPIs** : volume global de documents (21), pages extraites (421), passages indexés (2 849), volume total en caractères (1 725 774) et taille moyenne des chunks (664,7 car.).
- **Répartition par format** : diagramme en anneau (`Donut`) comparant la part des formats `pdf`, `html`, `docx` et `txt`.
- **Analyse lexicale stratégique** : histogramme horizontal des termes dominants du corpus avec filtre dynamique par format de document.
- **Contrôle qualité du découpage** : distribution de la longueur des chunks en caractères (avec repère de la moyenne) et volume de passages générés par document source.

## Choix techniques — Étape 8 (Tests automatisés et recette)

| Brique technique | Options comparées | Choix retenu & Justification |
| :--- | :--- | :--- |
| **Framework de tests** | `pytest` vs `unittest` | **`pytest`** : syntaxe concise sans classes obligatoires, assertions natives lisibles et compatibilité directe avec `TestClient` de FastAPI pour tester les endpoints sans lancer de serveur externe. |

## Tests, évaluation et limites connues

- **Tests unitaires et d'intégration (`pytest`)** :
  ```powershell
  pytest -q
  ```
  Résultat : **`7 passed`** (validation du nettoyage Regex/césures, du découpage avec chevauchement, du verrou anti-hallucination et des endpoints `/status` et `/documents`).

- **Recette automatisée sur le jeu de validation (`questions.md`)** :
  ```powershell
  python evaluate.py
  ```
  - **Calibrage par recette** : une première passe avec `Top-K = 5` et `min_score = 0.83` a donné `7 / 13` (0 hallucination sur le hors-corpus, mais trop restrictive sur les questions composées en deux parties). Après recalibrage à **`Top-K = 8`**, **`min_score = 0.79`**, **`num_ctx = 4096`** et ajout de la recherche hybride (sémantique + entités), la recette atteint un score final de **`12 / 13 (92,3 %)`** (temps moyen : **`22,16 s/question`**), tout en maintenant **100 % de rejet (2/2)** sur les questions hors corpus.

### Limites connues et perspectives
- **Formules mathématiques PDF** : `pypdf` extrait parfois les équations LaTeX complexes sous forme de symboles fragmentés ; un parseur orienté mise en page (`Docling` ou `Marker`) améliorerait la fidélité sur les démonstrations.
- **Recherche lexicale BM25 & Décomposition de requêtes** : compléter la recherche vectorielle dense (`multilingual-e5-small`) par un véritable index lexical **BM25** et une décomposition automatique des questions composées (*Multi-Query*) renforcerait encore le rappel sur les questions multi-dates.

## Installation et exécution locale

1. **Activer l'environnement virtuel et installer les dépendances** :
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ollama pull llama3.1:8b-instruct-q4_K_M
   ```

2. **Lancement automatique en un clic (recommandé)** :
   - Double-cliquer sur **`startNeuroLex.bat`** à la racine du dépôt : le script vérifie Ollama, démarre l'API FastAPI (`http://127.0.0.1:8000/docs`) et ouvre directement l'interface Streamlit (`http://localhost:8501`).

3. **Lancement manuel (optionnel, en 2 terminaux)** :
   - **Terminal 1 (API FastAPI)** : `uvicorn src.api:app --reload` *(exécuter `POST /index` sur `/docs` uniquement lors de la première installation)*.
   - **Terminal 2 (Interface Streamlit)** : `streamlit run src/app_ui.py`.