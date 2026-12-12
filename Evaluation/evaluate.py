# %% SETUP
import argparse
import csv
import json
import os
import re

from rouge_score import rouge_scorer

# CONFIGURATION
SUMMARIES_FILE = os.path.join("output", "summaries.json")
OUTPUT_FILE = os.path.join("output", "evaluation.csv")
REFERENCE_DIR = os.path.join("Evaluation", "reference")

# Maps each game key in summaries.json to its reference file.
# Edit here if the reference files are renamed.
REFERENCE_FILES = {
    "clair_obscur": "clair_obscur_ref_summary.txt",
    "overwatch": "overwatch_ref_summary.txt",
    "spacebase_df9": "spacebase_df9_ref_summary.txt",
}

# Method keys in summaries.json, in the order they are reported.
METHODS = {
    "weighted_tfidf": "Weighted TF-IDF Extractive",
    "weighted_full_bart": "Weighted Full BART",
    "weighted_tfidf_bart": "Weighted TF-IDF + BART",
    "weighted_qwen": "Weighted Qwen",
}

ROUGE_TYPES = ["rouge1", "rouge2", "rougeL"]

# BASELINE: what a buyer gets by reading the first reviews on the store page
DATA_DIR = os.path.join("data", "cleaned")
BASELINE_NAME = "Baseline: first reviews"
BASELINE_TARGET_WORDS = 140  # about the length of the reference summaries

# %% LOADING
def load_reference(file_path):
    """Return the reference summary: the text above the first '---' line."""
    with open(file_path, "r", encoding="utf-8-sig") as file:
        text = file.read()

    # Split on a line that contains only dashes (the notes separator)
    summary = re.split(r"^\s*-{3,}\s*$", text, maxsplit=1, flags=re.MULTILINE)[0]
    return summary.strip()


def load_references():
    """Return {game_key: reference_text} for every game in REFERENCE_FILES."""
    references = {}
    for game, filename in REFERENCE_FILES.items():
        path = os.path.join(REFERENCE_DIR, filename)
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Reference for '{game}' not found: {path}. "
                "Update REFERENCE_FILES at the top of this script."
            )
        references[game] = load_reference(path)
    return references


def load_model_summaries():
    """Return the parsed contents of output/summaries.json."""
    if not os.path.exists(SUMMARIES_FILE):
        raise FileNotFoundError(
            f"{SUMMARIES_FILE} not found. Run exec.py from the repo root first."
        )
    with open(SUMMARIES_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


# %% CLEANING
def clean_text(text):
    """
    Remove markdown and normalize whitespace.

    Handles the formatting Qwen produces:
    headings (###), bold/italic (** or *), bullet markers (- or *),
    and numbered list markers (1.). Words are kept unchanged.
    """
    lines = []
    for line in text.splitlines():
        line = re.sub(r"^\s*#+\s*", "", line)          # headings
        line = re.sub(r"^\s*[-*•]\s+", "", line)  # bullet markers
        line = re.sub(r"^\s*\d+\.\s+", "", line)       # numbered list markers
        line = line.replace("**", "").replace("__", "")  # bold
        line = re.sub(r"(?<!\w)\*(?!\s)|(?<!\s)\*(?!\w)", "", line)  # italics
        lines.append(line)

    text = " ".join(lines)
    return re.sub(r"\s+", " ", text).strip()


def word_count(text):
    """Number of whitespace-separated words."""
    return len(text.split())


def first_reviews_baseline(game, target_words=BASELINE_TARGET_WORDS):
    """
    Return (baseline_text, reviews_used) for one game.

    Takes reviews from the start of data/cleaned/<game>.csv, in the
    order they were collected, until the text reaches target_words.
    The last review is cut at target_words (ending with "...") so one
    long review cannot make the baseline much longer than the other
    summaries. Same logic as make_survey_form.py, so the survey shows
    the same text that is scored here.
    """
    path = os.path.join(DATA_DIR, f"{game}.csv")
    words = []
    reviews_used = 0
    with open(path, "r", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            text = clean_text(row["review"])
            if not text:
                continue
            reviews_used += 1
            remaining = target_words - len(words)
            review_words = text.split()
            if len(review_words) > remaining:
                words += review_words[:remaining]
                words[-1] += "..."
                break
            words += review_words
            if len(words) >= target_words:
                break
    return " ".join(words), reviews_used


# %% SCORING
def compute_rouge(candidates, references):
    """
    Return a list of {rouge1, rouge2, rougeL} F1 dicts, one per pair.

    Porter stemming is on, so 'praises' and 'praised' count as a match.
    """
    scorer = rouge_scorer.RougeScorer(ROUGE_TYPES, use_stemmer=True)
    results = []
    for candidate, reference in zip(candidates, references):
        # score(target, prediction): the reference is the target
        scores = scorer.score(reference, candidate)
        results.append({
            rouge_type: scores[rouge_type].fmeasure
            for rouge_type in ROUGE_TYPES
        })
    return results


def compute_bertscore(candidates, references):
    """
    Return (raw_f1_list, rescaled_f1_list).

    Raw BERTScore with roberta-large usually sits in a narrow band
    (~0.83-0.90), which makes differences look small. The rescaled
    version subtracts the official baseline so differences are easier
    to read. The ranking of methods is the same for both.
    """
    from bert_score import score  # imported here so --no-bertscore needs no model

    _, _, raw_f1 = score(candidates, references, lang="en", verbose=False)
    _, _, rescaled_f1 = score(
        candidates, references, lang="en",
        rescale_with_baseline=True, verbose=False
    )
    return raw_f1.tolist(), rescaled_f1.tolist()


# %% MAIN
def main():
    parser = argparse.ArgumentParser(
        description="Score model summaries against reference summaries."
    )
    parser.add_argument(
        "--no-bertscore",
        action="store_true",
        help="Compute ROUGE only (no BERTScore model download).",
    )
    args = parser.parse_args()

    references = load_references()
    model_results = load_model_summaries()

    # Build one row per game x method
    rows = []
    for game, reference_text in references.items():
        if game not in model_results:
            print(f"WARNING: '{game}' is missing from {SUMMARIES_FILE}, skipped.")
            continue

        clean_reference = clean_text(reference_text)

        for method_key, method_name in METHODS.items():
            method = model_results[game].get(method_key)
            if method is None:
                print(f"WARNING: {game} / {method_key} missing, skipped.")
                continue

            candidate = clean_text(method["summary"])
            rows.append({
                "game": game,
                "method": method_name,
                "candidate": candidate,
                "reference": clean_reference,
                "summary_words": word_count(candidate),
                "reference_words": word_count(clean_reference),
                "runtime_seconds": method.get("runtime_seconds"),
                "reviews_used": method.get("reviews_used"),
            })

        # Baseline row (no model, so no runtime)
        baseline_text, baseline_reviews = first_reviews_baseline(game)
        rows.append({
            "game": game,
            "method": BASELINE_NAME,
            "candidate": baseline_text,
            "reference": clean_reference,
            "summary_words": word_count(baseline_text),
            "reference_words": word_count(clean_reference),
            "runtime_seconds": None,
            "reviews_used": baseline_reviews,
        })

    candidates = [row["candidate"] for row in rows]
    reference_texts = [row["reference"] for row in rows]

    # ROUGE
    for row, scores in zip(rows, compute_rouge(candidates, reference_texts)):
        row.update({f"{name}_f1": value for name, value in scores.items()})

    # BERTScore
    if not args.no_bertscore:
        print("Computing BERTScore (first run downloads roberta-large)...")
        raw, rescaled = compute_bertscore(candidates, reference_texts)
        for row, raw_f1, rescaled_f1 in zip(rows, raw, rescaled):
            row["bertscore_f1"] = raw_f1
            row["bertscore_f1_rescaled"] = rescaled_f1

    # SAVE
    score_columns = [f"{name}_f1" for name in ROUGE_TYPES]
    if not args.no_bertscore:
        score_columns += ["bertscore_f1", "bertscore_f1_rescaled"]

    columns = (
        ["game", "method"]
        + score_columns
        + ["summary_words", "reference_words", "runtime_seconds", "reviews_used"]
    )

    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: round(value, 4) if isinstance(value, float) else value
                for key, value in row.items()
            })

    # PRINT: per-row results, then per-method averages
    print(f"\nPer game x method (saved to {OUTPUT_FILE}):")
    header = f"{'game':<15}{'method':<28}" + "".join(f"{c:>23}" for c in score_columns)
    print(header)
    for row in rows:
        print(
            f"{row['game']:<15}{row['method']:<28}"
            + "".join(f"{row[c]:>23.4f}" for c in score_columns)
        )

    print("\nAverage over the 3 games:")
    print(f"{'method':<28}" + "".join(f"{c:>23}" for c in score_columns))
    for method_name in list(METHODS.values()) + [BASELINE_NAME]:
        method_rows = [row for row in rows if row["method"] == method_name]
        if not method_rows:
            continue
        averages = [
            sum(row[c] for row in method_rows) / len(method_rows)
            for c in score_columns
        ]
        print(f"{method_name:<28}" + "".join(f"{a:>23.4f}" for a in averages))


if __name__ == "__main__":
    main()
