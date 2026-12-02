"""Label uncertainty-selected synthetic examples using a keyboard-only interface."""

import argparse
import csv
from pathlib import Path

import numpy as np
from active import corpus, select
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

NAMES = ("performance", "billing", "account access")
FIELDS = ("record_id", "label", "source")


def session(seed, budget, output, read=input, emit=print):
    if not 1 <= budget <= 100:
        raise ValueError("label budget must be between 1 and 100")
    rows = corpus(seed, 320)
    matrix = TfidfVectorizer().fit_transform([text for _, text, _ in rows])
    initial = [
        next(i for i, _, category in rows if category == label) for label in range(len(NAMES))
    ]
    labels = {i: rows[i][2] for i in initial}
    pool = np.setdiff1d(np.arange(len(rows)), initial)
    rng = np.random.default_rng(seed)
    # Exclusive creation prevents silently overwriting prior annotations.
    with output.open("x", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=FIELDS)
        writer.writeheader()
        for i in initial:
            writer.writerow({"record_id": i, "label": NAMES[labels[i]], "source": "synthetic seed"})
        for _ in range(budget):
            indices = list(labels)
            model = LogisticRegression(random_state=seed).fit(
                matrix[indices], list(labels.values())
            )
            choice = select(
                "uncertainty", rng, model.predict_proba(matrix[pool]), pool, indices, matrix
            )
            emit(f"Example {choice}: {rows[choice][1]}")
            emit("1 Performance, 2 Billing, 3 Account access, S Skip, Q Quit")
            while True:
                value = read("Label: ").strip().casefold()
                if value in {"1", "2", "3", "s", "q"}:
                    break
                emit("Enter 1, 2, 3, S, or Q.")
            if value == "q":
                break
            pool = pool[pool != choice]
            if value == "s":
                continue
            label = int(value) - 1
            labels[choice] = label
            writer.writerow({"record_id": choice, "label": NAMES[label], "source": "human"})
            out.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--budget", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    session(args.seed, args.budget, args.output)
