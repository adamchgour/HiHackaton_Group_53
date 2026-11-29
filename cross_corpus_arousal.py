"""Test whether English-derived arousal features transfer across rating datasets."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from aligned_english_arousal import FEATURES, load_english_lexicon, make_features
from emotion_benchmark import tokens
from parliamentary_arousal import grouped_folds, load_canadian, metrics
from train_submission import load_emobank

INPUTS = [feature for feature in FEATURES if feature != "nrc_hit_count_log"]
METHODS = ["nrc_mean", "nrc_mean_q90", "shared_ridge", "length_controlled_ridge"]


def length_residual(values, log_length):
    """Remove smooth trends with length without using any reference ratings at inference."""
    knots = np.log1p([5, 15, 40, 100, 250])
    length = np.asarray(log_length)
    basis = np.column_stack((np.ones(len(length)), length, np.maximum(length[:, None] - knots, 0)))
    penalty = np.diag([0.0] + [0.1] * (basis.shape[1] - 1))
    coef = np.linalg.solve(basis.T @ basis + penalty, basis.T @ values)
    return values - basis @ coef


def feature_view(frame, control):
    values = frame[INPUTS].to_numpy()
    return length_residual(values, frame["log_words"]) if control else values


def fit(corpora, control):
    """Give each rating corpus equal total weight and center the labels within corpus."""
    observations, targets, weights = [], [], []
    for frame in corpora:
        x = feature_view(frame, control)
        y = frame["rating"].to_numpy()
        if control:
            y = length_residual(y, frame["log_words"])
        observations.append(x - x.mean(axis=0))
        targets.append((y - y.mean()) / max(y.std(), 1e-6))
        weights.append(np.full(len(y), 1 / (len(corpora) * len(y))))
    x, y, weight = np.concatenate(observations), np.concatenate(targets), np.concatenate(weights)
    scale = np.maximum(np.sqrt(np.sum(weight[:, None] * x ** 2, axis=0)), 1e-6)
    z = x / scale
    gram = z.T @ (weight[:, None] * z)
    coef = np.linalg.solve(gram + 0.10 * np.eye(gram.shape[0]), z.T @ (weight * y))
    return scale, coef


def raw_prediction(frame, model, control):
    scale, coef = model
    x = feature_view(frame, control)
    return np.clip((x - x.mean(axis=0)) / scale, -6, 6) @ coef


def match_nrc_scale(values, original):
    values, original = np.asarray(values), np.asarray(original)
    if values.std() < 1e-8:
        return np.full(len(values), original.mean())
    return np.clip(original.mean() + (values - values.mean()) * original.std() / values.std(), 0, 1)


def base_predictions(frame):
    nrc = frame["nrc_A_mean"].to_numpy()
    return {
        "nrc_mean": nrc,
        "nrc_mean_q90": match_nrc_scale(.65 * nrc + .35 * frame["nrc_A_q90"].to_numpy(), nrc),
    }


def predict(train, test):
    nrc = test["nrc_A_mean"].to_numpy()
    predictions = base_predictions(test)
    for method, control in [("shared_ridge", False), ("length_controlled_ridge", True)]:
        model = fit(train, control)
        predictions[method] = match_nrc_scale(raw_prediction(test, model, control), nrc)
    return predictions


def featurize(texts, ratings, groups, lexicon):
    frame = make_features(texts, lexicon)
    frame["log_words"] = [np.log1p(len(tokens(text))) for text in texts]
    frame["rating"] = np.asarray(ratings)
    frame["group"] = np.asarray(groups)
    return frame


def read_corpora(external, lexicon):
    canada = load_canadian(external / "canadian")
    emobank = load_emobank(external)
    documents = emobank["id"].str.replace(r"_\d+_\d+$", "", regex=True)
    idest = pd.read_csv(external / "IDEST_Database.csv", sep=";", encoding="cp1252")
    idest = idest.loc[idest["language"].str.casefold().eq("french")].dropna(
        subset=["text_english", "arousal_mean_original"]
    )
    y = (pd.to_numeric(idest.arousal_mean_original.astype(str).str.replace(",", ".")) - 1) / 8
    return {
        "canadian": featurize(canada.english, canada.text_activation, canada.Date, lexicon),
        "emobank": featurize(emobank.text, emobank.A, documents, lexicon),
    }, featurize(idest.text_english, y, idest.code, lexicon)


def record(output, dataset, scheme, frame, predictions):
    for method, values in predictions.items():
        output.append({
            "training_scheme": scheme, "test_dataset": dataset, "method": method, "n": len(frame),
            **metrics(frame["rating"].to_numpy(), values),
            "spearman_length": pd.Series(values).rank().corr(frame["log_words"].reset_index(drop=True).rank()),
        })


def evaluate(corpora, french, seed):
    rows = []
    folds = {name: grouped_folds(frame["group"].to_numpy(), 5, seed) for name, frame in corpora.items()}
    for name, frame in corpora.items():
        combined = {method: np.empty(len(frame)) for method in METHODS}
        for fold in range(5):
            train = [part.loc[folds[key] != fold] for key, part in corpora.items()]
            test = folds[name] == fold
            for method, result in predict(train, frame.loc[test]).items():
                combined[method][test] = result
        record(rows, name, "both_group_holdout", frame, combined)
        other = [part for key, part in corpora.items() if key != name]
        record(rows, name, "other_corpus_only", frame, predict(other, frame))
    record(rows, "idest_original_french", "both_corpora", french, predict(list(corpora.values()), french))
    for name, frame in corpora.items():
        record(rows, "idest_original_french", f"{name}_only", french, predict([frame], french))
    return pd.DataFrame(rows)


def score_challenge(data, corpora):
    # The organizers' NRC hit count divided by coverage gives the English word count.
    frame = pd.read_csv(data / "x_test_final.csv", usecols=["id", "source", "log_n_words", *FEATURES])
    coverage = frame["nrc_word_coverage"]
    hits = np.expm1(frame["nrc_hit_count_log"]).round()
    english_length = hits.div(coverage.where(coverage.gt(0)))
    frame["log_words"] = np.log1p(english_length).fillna(frame["log_n_words"])
    template = pd.read_csv(data / "y_test_zero.csv", usecols=["id"])
    if not frame.id.is_unique or len(frame) != len(template) or not template.id.isin(frame.id).all():
        raise ValueError("Challenge test IDs differ from the template.")
    frame = frame.set_index("id").loc[template.id].reset_index()
    scores = frame[["id", "source", "log_n_words", "log_words"]].copy()
    for _, group in frame.groupby("source"):
        for name, predicted in predict(list(corpora.values()), group).items():
            scores.loc[group.index, name] = predicted
    return scores


def source_diagnostics(scores):
    rows = []
    for source, group in [("all", scores), *scores.groupby("source")]:
        baseline = group["nrc_mean"]
        for method in METHODS:
            pred = group[method]
            rows.append({"source": source, "method": method, "n": len(group), "mean": pred.mean(), "sd": pred.std(),
                         "rank_with_nrc": pred.rank().corr(baseline.rank()),
                         "rank_with_length": pred.rank().corr(group["log_n_words"].rank()),
                         "mean_abs_change": (pred - baseline).abs().mean()})
    return pd.DataFrame(rows)


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=root / "data")
    parser.add_argument("--seed", type=int, default=53)
    args = parser.parse_args()
    external = args.data / "external"
    lexicon = load_english_lexicon(external / "NRC-VAD-Lexicon-v2.1.zip")
    corpora, french = read_corpora(external, lexicon)
    print("Evaluation cohorts:", {name: len(frame) for name, frame in {**corpora, "idest_fr": french}.items()},
          flush=True)
    validation = evaluate(corpora, french, args.seed)
    scores = score_challenge(args.data, corpora)
    diagnostics = source_diagnostics(scores)
    output = args.data / "cross_corpus_arousal"
    output.mkdir(parents=True, exist_ok=True)
    validation.to_csv(output / "transfer_metrics.csv", index=False)
    diagnostics.to_csv(output / "source_diagnostics.csv", index=False)
    scores.to_csv(output / "offline_predictions.csv", index=False)
    print(validation.pivot(index=["training_scheme", "test_dataset"], columns="method", values="ccc").round(3))
    print(diagnostics.round(3).to_string(index=False))
    print(f"Reports written to {output.resolve()}")


if __name__ == "__main__":
    main()
