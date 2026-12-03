import re
import time
from pathlib import Path

import httpx

API_ASK_URL = "http://127.0.0.1:8000/ask"
QUESTIONS_MD = Path("questions.md")


def parse_questions_md(path: Path) -> list[dict]:
    """Extrait strictement les questions principales de questions.md."""
    if not path.exists():
        raise FileNotFoundError(f"Fichier introuvable : {path}")

    lines = path.read_text(encoding="utf-8").splitlines()
    has_explicit_tag = any("**question**" in line.lower() for line in lines)

    questions = []
    in_out_of_corpus_section = False

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue

        # Détection d'un titre de section hors corpus
        if line.startswith("#"):
            in_out_of_corpus_section = "hors" in line.lower() or "repli" in line.lower()
            continue

        if has_explicit_tag:
            # Ne prend QUE les lignes explicitement marquées "**Question**"
            if "**question**" not in line.lower():
                continue
            q_text = re.sub(r"^(?:\d+[\.\)]\s*|-\s*|\*\s*)", "", line)
            q_text = re.sub(r"^\*\*Question\*\*\s*:?\s*", "", q_text, flags=re.IGNORECASE).strip()
        else:
            # Sinon, ne prend QUE les listes numérotées principales (1., 2., ...)
            match = re.match(r"^\d+[\.\)]\s+(.+\?)", line)
            if not match:
                continue
            q_text = match.group(1).strip()

        if q_text:
            is_ooc = in_out_of_corpus_section or ("hors corpus" in line.lower())
            questions.append({"question": q_text, "attendu_hors_corpus": is_ooc})

    return questions


def main():
    questions = parse_questions_md(QUESTIONS_MD)
    if not questions:
        print("Aucune question détectée dans questions.md.")
        return

    print(f"================ RECETTE NEUROLEX RAG ({len(questions)} QUESTIONS) ================\n")
    valid_count = 0
    total_time = 0.0

    for idx, item in enumerate(questions, start=1):
        q = item["question"]
        expected_ooc = item["attendu_hors_corpus"]

        t0 = time.time()
        resp = httpx.post(
            API_ASK_URL,
            json={"question": q, "top_k": 8, "min_score": 0.79},
            timeout=180.0,
        )
        resp.raise_for_status()
        data = resp.json()
        elapsed = round(time.time() - t0, 2)
        total_time += elapsed

        hors_corpus = data.get("hors_corpus", False)
        sources = data.get("sources", [])
        reponse = data.get("reponse", "")

        if expected_ooc:
            passed = hors_corpus is True and len(sources) == 0
            label = "HORS-CORPUS"
        else:
            passed = hors_corpus is False and len(sources) >= 1 and len(reponse) > 15
            label = "CORPUS"

        if passed:
            valid_count += 1
            statut = "OK"
        else:
            statut = "ECHEC"

        cited_files = ", ".join(f"{s['fichier']} (p.{s['page']})" for s in sources) or "Aucune (repli)"
        print(f"[{statut:<5}] Q{idx:02d} ({label:<11}) | {elapsed:>5.2f}s | {q}")
        print(f"        Sources : {cited_files}")
        print(f"        Réponse : {reponse[:150]}{'...' if len(reponse) > 150 else ''}\n")

    score_pct = round(100 * valid_count / len(questions), 1)
    avg_time = round(total_time / len(questions), 2)
    print("==========================================================================")
    print(f"SCORE FINAL : {valid_count} / {len(questions)} ({score_pct} %) | Temps moyen : {avg_time} s/question")


if __name__ == "__main__":
    main()