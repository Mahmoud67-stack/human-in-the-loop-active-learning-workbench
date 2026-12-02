"""Compare active-learning strategies on a fixed synthetic text corpus."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

CATEGORIES = (
    ("latency", "timeout", "lag", "delay"),
    ("invoice", "refund", "payment", "charge"),
    ("login", "password", "verification", "account"),
)
NOISE = ("urgent", "today", "mobile", "desktop", "weekly", "intermittent")
STRATEGIES = ("random", "uncertainty", "diversity")


def corpus(seed, size):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(size):
        label = int(rng.integers(len(CATEGORIES)))
        primary = rng.choice(CATEGORIES[label], size=2)
        distractor = rng.choice(CATEGORIES[(label + 1) % len(CATEGORIES)])
        cues = [primary[0], distractor]
        if rng.random() < 0.75:
            cues.append(primary[1])
        rng.shuffle(cues)
        words = " ".join([*rng.choice(NOISE, size=3), *cues])
        rows.append((i, words, label))
    return rows


def select(strategy, rng, probabilities, pool, labeled, matrix):
    if strategy == "random":
        return int(rng.choice(pool))
    if strategy == "uncertainty":
        entropy = (-probabilities * np.log(np.clip(probabilities, 1e-12, 1))).sum(axis=1)
        return int(pool[np.argmax(entropy)])
    if strategy == "diversity":
        max_similarity = (matrix[pool] @ matrix[labeled].T).toarray().max(axis=1)
        return int(pool[np.argmin(max_similarity)])
    raise ValueError("unknown sampling strategy")


def compare(seed, budget):
    if not 9 <= budget <= 140:
        raise ValueError("budget must be between 9 and 140")
    rows = corpus(seed, 320)
    test = corpus(seed + 1, 240)
    vectorizer = TfidfVectorizer()
    matrix = vectorizer.fit_transform([text for _, text, _ in rows])
    test_matrix = vectorizer.transform([text for _, text, _ in test])
    labels = np.array([label for _, _, label in rows])
    actual = [label for _, _, label in test]
    rng = np.random.default_rng(seed)
    initial = [
        int(i)
        for label in range(len(CATEGORIES))
        for i in rng.choice(np.flatnonzero(labels == label), size=3, replace=False)
    ]
    curves = {}
    annotations = []
    for strategy in STRATEGIES:
        sampler = np.random.default_rng(seed)
        labeled = list(initial)
        pool = np.setdiff1d(np.arange(len(rows)), labeled)
        curve = []
        while True:
            model = LogisticRegression(random_state=seed).fit(matrix[labeled], labels[labeled])
            if len(labeled) in {len(initial), budget} or len(labeled) % 5 == 0:
                score = balanced_accuracy_score(actual, model.predict(test_matrix))
                curve.append({"labels": len(labeled), "balanced_accuracy": float(score)})
            if len(labeled) == budget:
                break
            choice = select(
                strategy, sampler, model.predict_proba(matrix[pool]), pool, labeled, matrix
            )
            labeled.append(choice)
            pool = pool[pool != choice]
        curves[strategy] = curve
        annotations.extend(
            {"strategy": strategy, "order": order, "record_id": i, "label": int(labels[i])}
            for order, i in enumerate(labeled, 1)
        )
    return curves, annotations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--budget", type=int, default=35)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    curves, labels = compare(args.seed, args.budget)
    args.output.with_suffix(".json").write_text(
        json.dumps({"seed": args.seed, "curves": curves}, indent=2) + "\n", encoding="utf-8"
    )
    with args.output.with_suffix(".csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=["strategy", "order", "record_id", "label"])
        writer.writeheader()
        writer.writerows(labels)


if __name__ == "__main__":
    main()
