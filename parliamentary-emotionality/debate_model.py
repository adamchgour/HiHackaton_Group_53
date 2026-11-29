"""Predict official Commons debate formats on held-out sitting dates."""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from hansard_context import CONTROLS, DEPARTMENTAL, PRIME, restore_matches, tokens


ROOT = Path(__file__).resolve().parent
SEED = 53
FORMAT_CUES = re.compile(
    r"\b(?:prime minister(?:['’]s)?(?: questions)?|pmqs?|departmental questions|"
    r"oral answers to questions|(?:mr\.?|madam|deputy)\s+speaker)\b", re.IGNORECASE
)
STAGE_NOTES = re.compile(r"\[[^\]]*\]|\([^()]*\)")


def clean(text):
    return " ".join(tokens(FORMAT_CUES.sub(" ", STAGE_NOTES.sub(" ", text))))


def load_turns(data, manifest):
    rows = restore_matches(data, manifest, include_text=True)
    rows = rows.loc[
        rows["format"].isin([PRIME, DEPARTMENTAL])
        & np.rint(np.expm1(rows.nrc_hit_count_log)).ge(5) & ~rows.chair
    ].copy()
    both = rows.groupby("date")["format"].nunique()
    rows = rows.loc[rows.date.isin(both[both == 2].index)].copy()
    rows = rows.sort_values(["log_n_words", "id"], ascending=[False, True])
    turns = rows.drop_duplicates(["date", "contribution_id"]).copy()
    turns["text"] = turns["clean_text"].fillna("").map(clean)
    turns["label"] = turns["format"].eq(PRIME).astype(int)
    return turns.sort_values(["date", "contribution_id"]).reset_index(drop=True)


def evaluate(turns):
    y = turns["label"].to_numpy()
    controls = turns[CONTROLS]
    date = turns["date"]
    text = turns["text"]
    result = turns[["date", "contribution_id", "label"]].copy()
    for fold, (train, test) in enumerate(GroupKFold(n_splits=6).split(turns, y, groups=date), 1):
        # Exclude exact normalized duplicates of held-out excerpts from training.
        train = train[~text.iloc[train].isin(text.iloc[test]).to_numpy()]
        assert set(date.iloc[train]).isdisjoint(date.iloc[test])
        assert set(text.iloc[train]).isdisjoint(text.iloc[test])
        models = {
            "baseline": (
                make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced")),
                controls,
            ),
            "text": (
                make_pipeline(
                    TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                    LogisticRegression(class_weight="balanced", C=3, max_iter=1_000),
                ),
                text,
            ),
        }
        for name, (model, features) in models.items():
            model.fit(features.iloc[train], y[train])
            result.loc[test, name] = model.predict_proba(features.iloc[test])[:, 1]
        result.loc[test, "fold"] = fold
    assert result[["baseline", "text", "fold"]].notna().all().all()
    result["fold"] = result["fold"].astype(int)
    return result


def summarize(result):
    y = result["label"]
    metrics = {
        name: {
            "balanced_accuracy": float(balanced_accuracy_score(y, result[name].ge(.5))),
            "roc_auc": float(roc_auc_score(y, result[name])),
        }
        for name in ("baseline", "text")
    }
    counts = result.assign(
        baseline_correct=result.baseline.ge(.5).eq(y),
        text_correct=result.text.ge(.5).eq(y),
        n=1,
    ).groupby(["date", "label"])[["baseline_correct", "text_correct", "n"]].sum()
    values = counts.unstack("label").to_numpy().reshape(-1, 3, 2)
    index = np.random.default_rng(SEED).integers(len(values), size=(5_000, len(values)))
    totals = values[index].sum(axis=1)
    gap = ((totals[:, 1] - totals[:, 0]) / totals[:, 2]).mean(axis=1)
    low, high = np.quantile(gap, [.025, .975])
    return {
        "model": "TF-IDF unigram/bigram logistic regression",
        "baseline": "Logistic regression using log word count and NRC coverage",
        "n": len(result), "dates": result.date.nunique(), "folds": result.fold.nunique(),
        "pmqs": int(y.sum()), "departmental": int((1 - y).sum()),
        "metrics": metrics,
        "balanced_accuracy_gain": {
            "value": metrics["text"]["balanced_accuracy"] - metrics["baseline"]["balanced_accuracy"],
            "low": float(low), "high": float(high),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT.parent / "data")
    parser.add_argument("--match-map", type=Path, default=ROOT / "replication/hansard_join.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "output/results")
    args = parser.parse_args()
    result = evaluate(load_turns(args.data, args.match_map))
    report = json.dumps(summarize(result), indent=2, allow_nan=False) + "\n"
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "debate_model.json").write_text(report, encoding="utf-8")
    result.to_csv(args.out / "debate_model_predictions.csv", index=False)
    print(report, end="")


if __name__ == "__main__":
    main()
