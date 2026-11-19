# NeuroLex RAG — Histoire de l'IA

## Thématique délimitée
L'évolution des réseaux de neurones et des modèles de langage (1950–2024) : des premiers modèles de neurones formels et du perceptron aux architectures modernes basées sur l'attention (Transformers, BERT, GPT) et l'alignement par renforcement (RLHF).

## Structure du dépôt
- `data/raw/` : Corpus local de 21 documents bruts (PDF, HTML, DOCX, TXT) — exclu du versionnement Git via `.gitignore`.
- `data/processed/` : Corpus nettoyé (`corpus_clean.json`), passages découpés (`chunks.json`) et vecteurs (`embeddings.npy`) — exclu de Git via `.gitignore`.
- `data/chroma_db/` : Base de données vectorielle persistante ChromaDB (`chroma.sqlite3` + index HNSW) — exclue de Git via `.gitignore`.
- `src/parse_corpus.py` : Pipeline d'extraction multi-formats, de nettoyage Regex et de normalisation Unicode.
- `src/chunk_and_embed.py` : Découpage récursif, benchmark des tailles de chunks et vectorisation locale.
- `src/rag_engine.py` : Moteur de génération RAG local (client Ollama, double verrou anti-hallucination, formatage du contexte et traçabilité des citations).
- `src/api.py` : API REST FastAPI (`v1.2.0`) avec support CORS exposant l'indexation, la recherche sémantique et la génération RAG.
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
- **`chunk_size=800, overlap=150` (retenu)** $\rightarrow$ **2 849 chunks** (score cosinus Top-1 moyen : **`0.8853`**, taille moyenne : 665 caractères, 3/3 sources exactes retrouvées en Top-1).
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
- `POST /search` : recherche sémantique par similarité cosinus avec filtrage optionnel par format (`pdf`, `html`, `docx`, `txt`).
- `DELETE /reset` : réinitialisation propre de la collection vectorielle.

## Choix techniques — Étape 5 (Moteur de recherche sémantique et pipeline RAG local)

| Brique technique | Options comparées | Choix retenu & Justification |
| :--- | :--- | :--- |
| **Moteur d'inférence local** | `Ollama` vs `llama.cpp` CLI | **`Ollama`** : serveur local léger (`127.0.0.1:11434`) exposant une API REST standardisée (`/api/chat`) permettant de basculer dynamiquement entre plusieurs modèles open-source sans recharger l'API FastAPI. |
| **Modèle LLM local** | `llama3.1:8b-instruct-q4_K_M` vs `qwen2.5:7b` vs `mistral:7b` vs `qwen2.5-coder:14b` | **`llama3.1:8b-instruct-q4_K_M`** (4,9 Go) et **`qwen2.5:7b`** (4,7 Go) : modèles généralistes quantifiés en 4 bits tenant dans les 8 Go de VRAM de la machine (contrairement à `qwen2.5-coder:14b` à 9 Go qui déborde en RAM et est spécialisé dans le code), offrant une excellente compréhension cross-lingue anglais $\rightarrow$ français. |
| **Orchestration RAG** | Python modulaire maison (`src/rag_engine.py` + `httpx`) vs `LangChain` complet | **Architecture modulaire maison** : contrôle total et transparent sur le calcul de similarité cosinus, le filtrage par seuil (`min_score = 0.81`), le prompt système anti-hallucination (`temperature = 0.0`) et la déduplication des citations `[fichier, p. X]`. |

### Sécurisation anti-hallucination et endpoint RAG
- **Double verrou de fiabilité** : court-circuit immédiat (< 0,1 s) si aucun passage n'atteint le seuil de similarité calibré (`min_score = 0.81`), couplé à un prompt système strict imposant le message de repli officiel lorsque l'information est absente du contexte.
- `POST /ask` : orchestre la recherche vectorielle Top-K dans ChromaDB, l'injection des passages dans le prompt structuré, la génération locale via Ollama et le retour JSON de la réponse avec ses sources tracées.

## Installation et exécution locale

1. **Activer l'environnement virtuel et installer les dépendances** :
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt

# NeuroLex RAG — Histoire de l'IA

## Thématique délimitée
L'évolution des réseaux de neurones et des modèles de langage (1950–2024) : des premiers modèles de neurones formels et du perceptron aux architectures modernes basées sur l'attention (Transformers, BERT, GPT) et l'alignement par renforcement (RLHF).

## Structure du dépôt
- `data/raw/` : Corpus local de 21 documents bruts (PDF, HTML, DOCX, TXT) — exclu du versionnement Git via `.gitignore`.
- `data/processed/` : Corpus nettoyé (`corpus_clean.json`), passages découpés (`chunks.json`) et vecteurs (`embeddings.npy`) — exclu de Git via `.gitignore`.
- `data/chroma_db/` : Base de données vectorielle persistante ChromaDB (`chroma.sqlite3` + index HNSW) — exclue de Git via `.gitignore`.
- `src/parse_corpus.py` : Pipeline d'extraction multi-formats, de nettoyage Regex et de normalisation Unicode.
- `src/chunk_and_embed.py` : Découpage récursif, benchmark des tailles de chunks et vectorisation locale.
- `src/rag_engine.py` : Moteur de génération RAG local (client Ollama, double verrou anti-hallucination, formatage du contexte et traçabilité des citations).
- `src/api.py` : API REST FastAPI (`v1.2.0`) avec support CORS exposant l'indexation, la recherche sémantique et la génération RAG.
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
- **`chunk_size=800, overlap=150` (retenu)** $\rightarrow$ **2 849 chunks** (score cosinus Top-1 moyen : **`0.8853`**, taille moyenne : 665 caractères, 3/3 sources exactes retrouvées en Top-1).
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
- `POST /search` : recherche sémantique par similarité cosinus avec filtrage optionnel par format (`pdf`, `html`, `docx`, `txt`).
- `DELETE /reset` : réinitialisation propre de la collection vectorielle.

## Choix techniques — Étape 5 (Moteur de recherche sémantique et pipeline RAG local)

| Brique technique | Options comparées | Choix retenu & Justification |
| :--- | :--- | :--- |
| **Moteur d'inférence local** | `Ollama` vs `llama.cpp` CLI | **`Ollama`** : serveur local léger (`127.0.0.1:11434`) exposant une API REST standardisée (`/api/chat`) permettant de basculer dynamiquement entre plusieurs modèles open-source sans recharger l'API FastAPI. |
| **Modèle LLM local** | `llama3.1:8b-instruct-q4_K_M` vs `qwen2.5:7b` vs `mistral:7b` vs `qwen2.5-coder:14b` | **`llama3.1:8b-instruct-q4_K_M`** (4,9 Go) et **`qwen2.5:7b`** (4,7 Go) : modèles généralistes quantifiés en 4 bits tenant dans les 8 Go de VRAM de la machine (contrairement à `qwen2.5-coder:14b` à 9 Go qui déborde en RAM et est spécialisé dans le code), offrant une excellente compréhension cross-lingue anglais $\rightarrow$ français. |
| **Orchestration RAG** | Python modulaire maison (`src/rag_engine.py` + `httpx`) vs `LangChain` complet | **Architecture modulaire maison** : contrôle total et transparent sur le calcul de similarité cosinus, le filtrage par seuil (`min_score = 0.81`), le prompt système anti-hallucination (`temperature = 0.0`) et la déduplication des citations `[fichier, p. X]`. |

### Sécurisation anti-hallucination et endpoint RAG
- **Double verrou de fiabilité** : court-circuit immédiat (< 0,1 s) si aucun passage n'atteint le seuil de similarité calibré (`min_score = 0.81`), couplé à un prompt système strict imposant le message de repli officiel lorsque l'information est absente du contexte.
- `POST /ask` : orchestre la recherche vectorielle Top-K dans ChromaDB, l'injection des passages dans le prompt structuré, la génération locale via Ollama et le retour JSON de la réponse avec ses sources tracées.

## Installation et exécution locale

1. **Activer l'environnement virtuel et installer les dépendances** :
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. **Télécharger un modèle LLM généraliste dans Ollama** :
   ```powershell
   ollama pull llama3.1:8b-instruct-q4_K_M
   ```

3. **Lancer le serveur API FastAPI** :
   ```powershell
   uvicorn src.api:app --reload
   ```

4. **Accéder à la documentation interactive Swagger UI** : ouvrir `http://127.0.0.1:8000/docs`, exécuter `POST /index` une première fois pour peupler ChromaDB, puis interroger `POST /ask`.