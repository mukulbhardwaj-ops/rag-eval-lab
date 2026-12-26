"""Turn saved evaluation results into a Markdown report."""

from collections import Counter
from statistics import median

from rag_lab.evaluate import bootstrap_difference, hit_rate, mrr

BASELINE = "bm25_plain"
TYPES = ("keyword", "paraphrase", "unanswerable")


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return lines + ["| " + " | ".join(row) + " |" for row in rows]


def _of_type(rows: list[dict], kind: str) -> list[dict]:
    return [r for r in rows if r["type"] == kind]


def render(results: dict) -> str:
    retrieval, answers = results["retrieval"], results["answers"]
    count = len(retrieval[BASELINE])
    lines = [
        "# Results", "",
        f"Split: **{results['split']}**. Chat model: `{results['chat_model']}`. "
        f"Embedding model: `{results['embed_model']}`. Passages per answer: {results['top_k']}.",
        "", f"## Retrieval ({count} answerable questions)", "",
    ]  # fmt: skip
    rows = []
    for name, run in retrieval.items():
        change = "baseline"
        if name != BASELINE:
            diff, low, high = bootstrap_difference(retrieval[BASELINE], run)
            change = f"{diff:+.0%} ({low:+.0%} to {high:+.0%})"
        rows.append([
            f"`{name}`", f"{hit_rate(run, 1):.0%}", f"**{hit_rate(run, 5):.0%}**",
            f"{hit_rate(_of_type(run, 'keyword'), 5):.0%}",
            f"{hit_rate(_of_type(run, 'paraphrase'), 5):.0%}",
            f"{mrr(run):.2f}", change, f"{median(r['ms'] for r in run):.1f} ms",
        ])  # fmt: skip
    lines += _table(
        ["Retriever", "Hit@1", "Hit@5", "Hit@5 keyword", "Hit@5 paraphrase", "MRR@10",
         "Hit@5 vs baseline (95% interval)", "Median search time"], rows,
    )  # fmt: skip

    lines += ["", "## Answers", ""]
    rows = []
    for name, run in answers.items():
        good = [r for r in run if r["label"] == "correct"]
        rows.append(
            [f"`{name}`", f"**{len(good) / len(run):.0%}** ({len(good)}/{len(run)})"]
            + [f"{len(_of_type(good, t))}/{len(_of_type(run, t))}" for t in TYPES]
            + [str(sum(r["invalid_citations"] for r in run)),
               f"{median(r['seconds'] for r in run):.1f}s"]
        )  # fmt: skip
    lines += _table(
        ["Retriever", "Correct and cited", *TYPES, "Invented citations", "Median time"], rows
    )

    lines += ["", "## What the model did after each search", ""]
    lines += [
        "Answerable questions only. A search counts as found when a correct document is in the "
        "passages given to the model.", "",
    ]  # fmt: skip
    rows = []
    for name, run in answers.items():
        labels = Counter(r["label"] for r in run if r["type"] != "unanswerable")
        missed = sum(n for label, n in labels.items() if label.startswith("missed_"))
        found = labels.total() - missed
        rows.append([
            f"`{name}`", f"{labels['correct']}/{found}", str(missed),
            str(labels["missed_and_declined"]), str(labels["missed_and_guessed"]),
            str(labels["missed_but_named_it"]),
        ])  # fmt: skip
    lines += _table(
        ["Retriever", "Found: correct and cited", "Missed", "…declined (safe)", "…guessed wrong",
         "…named the right function anyway"], rows,
    )  # fmt: skip

    lines += ["", "## Where answers failed", ""]
    for name, run in answers.items():
        failures = Counter(r["label"] for r in run if r["label"] != "correct").most_common()
        text = ", ".join(f"{label} ×{n}" for label, n in failures) or "no failures"
        lines.append(f"- `{name}`: {text}")

    lines += ["", "## Every question", ""]
    ranks = {name: {r["id"]: r["rank"] for r in run} for name, run in retrieval.items()}
    first = next(iter(answers.values()))
    labels = {name: {r["id"]: r["label"] for r in run} for name, run in answers.items()}
    lines.append(
        "Retriever columns show the rank of the first correct document (– = not in top 10)."
    )
    lines.append("")
    lines += _table(
        ["Id", "Question", *retrieval, *(f"answer: {name}" for name in answers)],
        [
            [r["id"], r["question"]]
            + [str(ranks[n].get(r["id"]) or "–") for n in retrieval]
            + ["✅" if labels[n][r["id"]] == "correct" else labels[n][r["id"]] for n in answers]
            for r in first
        ],
    )
    return "\n".join(lines) + "\n"
