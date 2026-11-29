"""Evaluate an arousal model trained and transferred on documented English features."""

import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from check_challenge_arousal import VARIANTS, designs
from emotion_benchmark import read_sample, tokens
from parliamentary_arousal import fit_grouped_ridge, grouped_folds, load_canadian, metrics, scale_scores
from train_submission import read_lexicons

V2_MEMBER = "NRC-VAD-Lexicon-v2.1/Unigrams/unigrams-NRC-VAD-Lexicon-v2.1.txt"
LEXICAL = [
    "nrc_hit_count_log", "nrc_word_coverage", "nrc_V_mean", "nrc_V_std", "nrc_D_mean",
    "nrc_A_mean", "nrc_A_std", "nrc_A_min", "nrc_A_max", "nrc_A_median", "nrc_A_q10", "nrc_A_q90",
    "nrc_A_fraction_below_040", "nrc_A_fraction_above_060", "nrc_A_mean_abs_neutral",
]
CONTEXT = [
    "ctx_negative_high_arousal_fraction", "ctx_positive_high_arousal_fraction", "ctx_valence_std_high_arousal",
    "ctx_arousal_mean_negative", "ctx_arousal_mean_positive", "ctx_arousal_abs_neutral_q90",
    "ctx_lexical_emotional_magnitude_mean", "ctx_valence_abs_adjacent_change", "ctx_arousal_abs_adjacent_change",
]
FEATURES = [*LEXICAL, *CONTEXT, "en_word_bigram_repetition"]
MODEL_FEATURES = {
    "aligned_lexical": LEXICAL,
    "aligned_english": FEATURES,
    "aligned_rates": [
        "nrc_V_mean", "nrc_D_mean", "nrc_A_mean", "nrc_A_fraction_below_040",
        "nrc_A_fraction_above_060", "nrc_A_mean_abs_neutral",
        "ctx_negative_high_arousal_fraction", "ctx_positive_high_arousal_fraction",
    ],
}


def load_english_lexicon(path):
    with ZipFile(path) as archive:
        lines = archive.read(V2_MEMBER).decode("utf-8-sig").splitlines()
    if lines[0].casefold() != "term\tvalence\tarousal\tdominance":
        raise ValueError("Unexpected NRC v2.1 unigram header.")
    return {word: tuple((float(value) + 1) / 2 for value in scores)
            for word, *scores in (line.split("\t") for line in lines[1:])}


def text_features(text, lexicon):
    words = tokens(text)
    hits = [lexicon[word] for word in words if word in lexicon]
    bigrams = list(zip(words, words[1:]))
    repetition = 1 - len(set(bigrams)) / len(bigrams) if len(words) >= 3 else 0.0
    if not hits:
        return [0, 0, .5, 0, .5, .5, 0, .5, .5, .5, .5, .5, 0, 0, 0,
                0, 0, 0, .5, .5, 0, 0, 0, 0, repetition]

    v, a, d = np.asarray(hits).T
    negative, positive, active = v < .4, v > .6, a > .6
    q10, median, q90 = np.quantile(a, (.1, .5, .9))
    return [
        np.log1p(len(a)), len(a) / max(len(words), 1), v.mean(), v.std(), d.mean(),
        a.mean(), a.std(), a.min(), a.max(), median, q10, q90,
        (a < .4).mean(), active.mean(), np.abs(a - .5).mean(),
        (negative & active).mean(), (positive & active).mean(), v[active].std() if active.any() else 0,
        a[negative].mean() if negative.any() else .5, a[positive].mean() if positive.any() else .5,
        np.quantile(np.abs(a - .5), .9), np.hypot(v - .5, a - .5).mean(),
        np.abs(np.diff(v)).mean() if len(v) > 1 else 0,
        np.abs(np.diff(a)).mean() if len(a) > 1 else 0,
        repetition,
    ]


def make_features(texts, lexicon):
    return pd.DataFrame((text_features(text, lexicon) for text in texts), columns=FEATURES)


def feature_agreement(data, lexicon, seed):
    columns = ["id", "source", "clean_text", *FEATURES]
    sample = read_sample(data / "x_test_final.csv", 1_000, columns, seed)
    sample = sample.loc[sample["language"].eq("en")].reset_index(drop=True)
    computed = make_features(sample["clean_text"], lexicon)
    rows = []
    for name in FEATURES:
        error = (computed[name] - sample[name]).abs()
        rows.append({"feature": name, "n": len(error), "mae": error.mean(),
                     "pearson": computed[name].corr(sample[name]),
                     "within_1e_6": error.le(1e-6).mean()})
    return pd.DataFrame(rows)


def evaluate(canadian, english, old_english, old_floor, old_en_nrc, old_floor_nrc, seed):
    y = canadian["text_activation"].to_numpy()
    is_fr = canadian["French"].eq(1).to_numpy()
    aligned_nrc = english["nrc_A_mean"].to_numpy()
    results = []
    for group_column in ("Date", "Speaker"):
        groups = canadian[group_column].to_numpy()
        folds = grouped_folds(groups, 5, seed)
        scores = {}
        for fold in np.unique(folds):
            test = folds == fold
            train = ~test
            originals = train & ~is_fr
            fitted = {
                "aligned_nrc": scale_scores(aligned_nrc[train], y[train], aligned_nrc[test]),
                "direct_nrc": scale_scores(old_en_nrc[originals], y[originals], old_floor_nrc[test]),
            }
            for name, features in MODEL_FEATURES.items():
                values = english[features].to_numpy()
                model, oof = fit_grouped_ridge(values[train], y[train], groups[train], seed + int(fold))
                fitted[name] = scale_scores(oof, y[train], model.predict(values[test]))
            model, oof = fit_grouped_ridge(old_english[originals], y[originals], groups[originals], seed + int(fold))
            fitted["previous_direct_style"] = scale_scores(oof, y[originals], model.predict(old_floor[test]))
            for name, pred in fitted.items():
                if name not in scores:
                    scores[name] = np.empty(len(y))
                scores[name][test] = pred
        for subset, include in [("original_en", ~is_fr), ("original_fr", is_fr)]:
            for model, predicted in scores.items():
                results.append({"group": group_column, "subset": subset, "method": model,
                                "n": int(include.sum()), **metrics(y[include], predicted[include])})
    return pd.DataFrame(results)


def score_challenge(data, models, targets):
    rows = []
    for batch in pd.read_csv(data / "x_test_final.csv", usecols=["id", "source", "log_n_words", *FEATURES],
                             chunksize=50_000):
        result = batch[["id", "source", "log_n_words", "nrc_A_mean"]].copy()
        for name, (model, oof) in models.items():
            result[name] = scale_scores(oof, targets, model.predict(batch[MODEL_FEATURES[name]].to_numpy()))
        rows.append(result)
    result = pd.concat(rows, ignore_index=True)
    template = pd.read_csv(data / "y_test_zero.csv", usecols=["id"])
    if not result.id.is_unique or len(result) != len(template) or not template.id.isin(result.id).all():
        raise ValueError("Challenge rows and template IDs differ.")
    return result.set_index("id").loc[template.id].reset_index()


def summarize(frame):
    rows = []
    for source, group in [("all", frame), *frame.groupby("source")]:
        for name in MODEL_FEATURES:
            scores = group[name]
            rows.append({"source": source, "method": name, "n": len(group),
                         "nrc_mean": group.nrc_A_mean.mean(), "nrc_sd": group.nrc_A_mean.std(),
                         "mean": scores.mean(), "sd": scores.std(),
                         "rank_with_nrc": scores.rank().corr(group.nrc_A_mean.rank()),
                         "rank_with_length": scores.rank().corr(group.log_n_words.rank())})
    return pd.DataFrame(rows)


def run(data, output, seed):
    external = data / "external"
    v2 = load_english_lexicon(external / "NRC-VAD-Lexicon-v2.1.zip")
    audit = feature_agreement(data, v2, seed)
    print(audit.round(4).to_string(index=False), flush=True)
    canadian = load_canadian(external / "canadian")
    english = make_features(canadian["english"], v2)
    is_fr = canadian["French"].eq(1).to_numpy()
    v1 = read_lexicons(external / "NRC-VAD-Lexicon.zip", external / "Lexique383.tsv")
    old_en_nrc, old_en = designs(canadian["english"], ["en"] * len(canadian), v1)
    old_floor_nrc, old_floor = designs(canadian["floor"], np.where(is_fr, "fr", "en"), v1)
    method = VARIANTS[1]
    evaluation = evaluate(canadian, english, old_en[method], old_floor[method], old_en_nrc, old_floor_nrc, seed)

    target = canadian["text_activation"].to_numpy()
    dates = canadian["Date"].to_numpy()
    models = {name: fit_grouped_ridge(english[features].to_numpy(), target, dates, seed)
              for name, features in MODEL_FEATURES.items()}
    scores = score_challenge(data, models, target)
    diagnostics = summarize(scores)
    output.mkdir(parents=True, exist_ok=True)
    audit.to_csv(output / "feature_agreement.csv", index=False)
    evaluation.to_csv(output / "heldout_metrics.csv", index=False)
    diagnostics.to_csv(output / "source_diagnostics.csv", index=False)
    scores.to_csv(output / "offline_predictions.csv", index=False)
    print(evaluation.pivot(index=["group", "subset"], columns="method", values="ccc").round(3).to_string())
    print(diagnostics.round(3).to_string(index=False))
    print(f"Reports saved to {output.resolve()}")


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=root / "data")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=54)
    args = parser.parse_args()
    run(args.data, args.output or args.data / "aligned_english_arousal", args.seed)


if __name__ == "__main__":
    main()
