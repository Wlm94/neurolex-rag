import os
import csv

RAW_DIR = 'data/raw'
CSV_PATH = 'sources.csv'

if not os.path.exists(RAW_DIR):
    raise FileNotFoundError("Le dossier data/raw/ n'existe pas.")

if not os.path.exists(CSV_PATH):
    raise FileNotFoundError("Le fichier sources.csv n'existe pas.")

raw_files = [
    f for f in os.listdir(RAW_DIR)
    if os.path.isfile(os.path.join(RAW_DIR, f))
]
file_extensions = {os.path.splitext(file)[1].lower() for file in raw_files}

if len(raw_files) < 20:
    raise ValueError(f"Il y a seulement {len(raw_files)} fichiers dans data/raw/ (minimum 20 requis).")

required_extensions = {'.pdf', '.html', '.docx', '.txt'}
missing_exts = required_extensions - file_extensions
if missing_exts:
    raise ValueError(f"Formats manquants : {missing_exts}")

for file in raw_files:
    file_path = os.path.join(RAW_DIR, file)
    if os.path.getsize(file_path) == 0:
        raise ValueError(f"Le fichier {file} est vide.")

with open(CSV_PATH, newline='', encoding='utf-8') as csvfile:
    reader = csv.DictReader(csvfile)
    files_in_csv = {row['fichier'].strip() for row in reader}

missing_in_csv = set(raw_files) - files_in_csv
if missing_in_csv:
    raise ValueError(f"Fichiers absents de sources.csv : {missing_in_csv}")

print(f"Succès : {len(raw_files)} fichiers valides sur les 4 formats et tous référencés dans sources.csv.")