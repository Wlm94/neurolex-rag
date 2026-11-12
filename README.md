# NeuroLex RAG — Histoire de l'IA

## Thématique délimitée
L'évolution des réseaux de neurones et des modèles de langage (1950–2024) : des premiers modèles de neurones formels et du perceptron aux architectures modernes basées sur l'attention (Transformers, BERT, GPT) et l'alignement par renforcement (RLHF).

## Structure du dépôt
- `data/raw/` : Corpus local de 21 documents bruts (PDF, HTML, DOCX, TXT) — exclu du versionnement Git via `.gitignore`.
- `sources.csv` : Inventaire complet des 21 sources avec titres, URLs exactes, dates d'accès et licences.
- `questions.md` : 10 questions de validation ancrées dans les documents du corpus.
- `check_corpus.py` : Script Python de contrôle d'intégrité du corpus (volume, formats, fichiers non vides, cohérence avec `sources.csv`).