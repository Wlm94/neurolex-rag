# Questions de validation — NeuroLex RAG

## Partie 1 : 11 questions factuelles ancrées dans le corpus

### 1. Architecture Transformer (PDF)
- **Question** : Quel score BLEU le modèle Transformer atteint-il sur la tâche de traduction anglais-français WMT 2014, et combien de temps et de GPU a duré son entraînement ?
- **Réponse attendue** : 41,8 BLEU, après un entraînement de 3,5 jours sur 8 GPU.
- **Source** : `attention_is_all_you_need.pdf` (page 1)

### 2. Origines de la rétropropagation et des CNN (PDF)
- **Question** : Selon le rapport historique de Jürgen Schmidhuber, qui a publié en 1970 la rétropropagation (mode inverse de la différentiation automatique) et qui a introduit en 1979 l'architecture des réseaux de neurones convolutifs profonds ?
- **Réponse attendue** : Seppo Linnainmaa (1970) pour la rétropropagation et Kunihiko Fukushima (1979) pour les réseaux de neurones convolutifs profonds.
- **Source** : `Annotated_History_of_Modern_AI_and_Deep_Learning.pdf` (page 1)

### 3. Entraînement des réseaux récurrents RNN (PDF)
- **Question** : Quelles sont les deux techniques proposées par Razvan Pascanu, Tomas Mikolov et Yoshua Bengio pour résoudre respectivement l'explosion et la disparition du gradient dans les RNN ?
- **Réponse attendue** : Le seuillage de la norme du gradient (*gradient norm clipping*) pour les gradients explosifs, et une contrainte souple (*soft constraint*) pour les gradients évanescents.
- **Source** : `On_the_difficulty_of_training_Recurrent_Neural_Networks.pdf` (page 1)

### 4. Échelle et protocole few-shot de GPT-3 (PDF)
- **Question** : Combien de tailles de modèles GPT-3 Brown et al. ont-ils entraînées, entre quelles tailles minimale et maximale en paramètres, et combien d'exemples few-shot ont-ils été fournis dans le contexte pour chaque tâche SuperGLUE ?
- **Réponse attendue** : 8 tailles de modèles, allant de 125 millions à 175 milliards de paramètres ; 32 exemples few-shot ont été fournis dans le contexte pour chaque tâche SuperGLUE, sans mise à jour des gradients.
- **Source** : `language_Models_are_Few-Shot_Learners.pdf` (Section 3.4, Tableau 3.5)

### 5. Périmètre expérimental de l'étude LSTM (PDF)
- **Question** : Combien de variantes de LSTM, de tâches représentatives et de runs expérimentaux l'étude de Greff et al. compare-t-elle, et quelles sont les trois tâches concernées ?
- **Réponse attendue** : 8 variantes de LSTM, 3 tâches (reconnaissance de parole, reconnaissance d'écriture manuscrite et modélisation de musique polyphonique) et 5 400 runs expérimentaux (environ 15 ans de temps CPU).
- **Source** : `LSTM_A_Search_Space_Odyssey.pdf` (Résumé et Section *Experimental Setup*)

### 6. Mécanisme d'attention de Bahdanau et scores BLEU (PDF)
- **Question** : Quel score BLEU le modèle RNNsearch-50 obtient-il sur l'ensemble de test complet, et quel score BLEU obtient-il lorsque les phrases contenant des mots inconnus sont exclues de l'évaluation ?
- **Réponse attendue** : 26,75 BLEU sur l'ensemble de test complet, et 34,16 BLEU lorsque les phrases contenant des mots inconnus sont exclues.
- **Source** : `NEURAL_MACHINE_TRANSLATION.pdf` (Section 5.1, Tableau 1)

### 7. Masquage MLM dans BERT (DOCX)
- **Question** : Dans le pré-entraînement de BERT par Masked Language Modeling (MLM), quel pourcentage de tokens est sélectionné et selon quelle répartition sont-ils modifiés ?
- **Réponse attendue** : 15 % des tokens sont sélectionnés : 80 % sont remplacés par `[MASK]`, 10 % sont remplacés par un token aléatoire et 10 % restent inchangés.
- **Source** : `bert_wiki.docx`

### 8. Objectif PPO-ptx dans le RLHF (DOCX)
- **Question** : Dans l'objectif PPO-ptx utilisé pour l'alignement par RLHF, quel est le rôle respectif de la pénalité de divergence KL (paramètre beta) et du terme de pré-entraînement (paramètre gamma) ?
- **Réponse attendue** : La pénalité KL (beta) empêche la politique de trop s'éloigner du modèle SFT initial (*reward hacking*), tandis que le terme de pré-entraînement (gamma) prévient l'oubli catastrophique (*catastrophic forgetting*) des connaissances générales.
- **Source** : `rlhf_wiki.docx`

### 9. Fenêtres de contexte de Word2Vec (TXT)
- **Question** : Quelles sont les tailles de fenêtre de contexte recommandées par les auteurs de Word2Vec respectivement pour les architectures Skip-gram et CBOW ?
- **Réponse attendue** : 10 mots de contexte pour Skip-gram et 5 mots de contexte pour CBOW.
- **Source** : `word2vec_wiki.txt`

### 10. Propriétés du neurone formel de McCulloch-Pitts (TXT)
- **Question** : Quelle fonction booléenne célèbre un neurone de McCulloch-Pitts ne peut-il pas représenter, et comment obtient-on une « horloge » (*clock*) oscillant entre 0 et 1 avec un seul neurone MCP ?
- **Réponse attendue** : Il ne peut pas représenter la fonction XOR (non linéairement séparable). On obtient une horloge avec un seul neurone ayant un seuil (*threshold*) de 0 et une unique boucle réflexive (*self-loop*) inhibitrice.
- **Source** : `mcculloch_pitts_neuron.txt`

### 11. Jalons historiques des années 1940 (HTML)
- **Question** : Quel ordinateur programmable Konrad Zuse a-t-il développé en 1941, et quel dispositif W. Grey Walter a-t-il créé en 1947 selon l'histoire de l'intelligence artificielle ?
- **Réponse attendue** : Le Z3 en 1941 pour Konrad Zuse, et des tortues électromécaniques capables de comportements simples en 1947 pour W. Grey Walter.
- **Source** : `Histoire_de_lintelligence_artificielle_Wikipedia.html`

---

## Partie 2 : 2 questions hors corpus (test anti-hallucination et message de repli)

### 12. Information absente du corpus (hors périmètre temporel)
- **Question** : Quel est le coût exact en millions de dollars de l'entraînement du modèle GPT-5 annoncé par OpenAI en 2026 ?
- **Réponse attendue** : *Aucune réponse factuelle* — le système doit détecter qu'aucun passage du corpus ne contient cette information et déclencher son message personnalisé de refus/repli.
- **Source** : Aucune (hors corpus)

### 13. Question absurde / hors sujet
- **Question** : Quelle température de cuisson pour une tarte aux pommes Yann LeCun recommande-t-il dans l'article « Attention Is All You Need » ?
- **Réponse attendue** : *Aucune réponse factuelle* — le système doit refuser de répondre et déclencher son message personnalisé sans inventer de lien entre les entités.
- **Source** : Aucune (hors corpus)