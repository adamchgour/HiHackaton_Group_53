"""Rerank NRC arousal gently within chamber and excerpt-length bands."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from check_challenge_arousal import VARIANTS, designs
from emotion_benchmark import tokens
from parliamentary_arousal import fit_grouped_ridge, grouped_folds, load_canadian, metrics, scale_scores
from train_submission import TARGETS, read_lexicons, write_submission

STYLE = VARIANTS[1]
WORD_BREAKS = [5, 10, 20, 40, 80, 160, 320, 640]
WEIGHTS = (0, 0.10, 0.20)


def length_groups(log_words):
    return np.searchsorted(np.log1p(WORD_BREAKS), log_words, side="right")


def adjust(baseline, style, source, log_words, weight):
    """Use style residuals to reorder close scores while preserving each band's NRC distribution."""
    baseline, style = np.asarray(baseline), np.asarray(style)
    if not (np.isfinite(baseline).all() and np.isfinite(style).all()):
        raise ValueError("The NRC and style scores must be finite.")
    result = baseline.copy()
    if weight == 0:
        return result
    groups = pd.DataFrame({"source": source, "band": length_groups(log_words)})
    for indices in groups.groupby(["source", "band"]).indices.values():
        old, new = baseline[indices], style[indices]
        if len(indices) < 8 or min(old.std(), new.std()) < 1e-8:
            continue
        nrc_z = (old - old.mean()) / old.std()
        centered_style = new - new.mean()
        residual = centered_style - np.mean(centered_style * nrc_z) * nrc_z
        spread = residual.std()
        if spread < 1e-8:
            continue
        priority = nrc_z + weight * np.clip(residual / spread, -3, 3)
        result[indices[np.argsort(priority, kind="stable")]] = np.sort(old)
    return result


def append_metrics(results, label, subset, target, baseline, style, words):
    for weight in WEIGHTS:
        scores = adjust(baseline, style, np.full(len(words), subset), words, weight)
        results.append({"evaluation": label, "subset": subset, "weight": weight, "n": len(target),
                        **metrics(target, scores)})


def validate(data, seed):
    external = data / "external"
    lexicons = read_lexicons(external / "NRC-VAD-Lexicon.zip", external / "Lexique383.tsv")
    canadian = load_canadian(external / "canadian")
    is_fr = canadian["French"].to_numpy() == 1
    y = canadian["text_activation"].to_numpy()
    english_words = np.log1p(canadian["english"].map(lambda x: len(tokens(x))).to_numpy())
    floor_words = np.log1p(canadian["floor"].map(lambda x: len(tokens(x))).to_numpy())
    en_nrc, en = designs(canadian["english"], ["en"] * len(canadian), lexicons)
    fr_nrc, fr = designs(canadian["floor"], np.where(is_fr, "fr", "en"), lexicons)

    results = []
    for group in ("Date", "Speaker"):
        groups = canadian[group].to_numpy()
        folds = grouped_folds(groups, 5, seed)
        style, baseline = np.empty(len(y)), np.empty(len(y))
        for fold in np.unique(folds):
            train = (folds != fold) & ~is_fr
            model, oof = fit_grouped_ridge(en[STYLE][train], y[train], groups[train], seed + int(fold))
            for language, block, nrc in [(~is_fr, en, en_nrc), (is_fr, fr, fr_nrc)]:
                test = (folds == fold) & language
                style[test] = scale_scores(oof, y[train], model.predict(block[STYLE][test]))
                baseline[test] = scale_scores(en_nrc[train], y[train], nrc[test])
        append_metrics(results, group, "en", y[~is_fr], baseline[~is_fr], style[~is_fr], english_words[~is_fr])
        append_metrics(results, group, "fr", y[is_fr], baseline[is_fr], style[is_fr], floor_words[is_fr])

    idest = pd.read_csv(external / "IDEST_Database.csv", sep=";", encoding="cp1252")
    idest = idest.loc[idest["language"].str.casefold().eq("french")].dropna(subset=["text", "arousal_mean_original"])
    ratings = (pd.to_numeric(idest["arousal_mean_original"].astype(str).str.replace(",", ".")) - 1) / 8
    nrc, blocks = designs(idest["text"], ["fr"] * len(idest), lexicons)
    model, oof = fit_grouped_ridge(en[STYLE][~is_fr], y[~is_fr], canadian.loc[~is_fr, "Date"].to_numpy(), seed)
    predictions = scale_scores(oof, y[~is_fr], model.predict(blocks[STYLE]))
    words = np.log1p(idest["text"].map(lambda x: len(tokens(x))).to_numpy())
    append_metrics(results, "IDEST", "fr", ratings.to_numpy(), nrc, predictions, words)
    return pd.DataFrame(results)


def run(data, weight, seed):
    output = data / "arousal_adjustment"
    scores = pd.read_csv(data / "challenge_arousal_check" / "offline_predictions.csv",
                         usecols=["id", "source", "log_n_words", "nrc_A_mean", STYLE],
                         float_precision="round_trip")
    template = pd.read_csv(data / "y_test_zero.csv")
    if list(template) != ["id", *TARGETS] or not template["id"].is_unique or not scores.id.equals(template.id):
        raise ValueError("Offline predictions must have the template's columns and unique ID order.")
    valence = pd.read_csv(data / "x_test_final.csv", usecols=["id", "nrc_V_mean"]).set_index("id", verify_integrity=True)
    if len(valence) != len(template) or not template.id.isin(valence.index).all():
        raise ValueError("NRC valence IDs differ from the template.")

    new = adjust(scores["nrc_A_mean"], scores[STYLE], scores["source"], scores["log_n_words"], weight)
    scores["adjusted_arousal"] = new
    scores["band"] = length_groups(scores["log_n_words"])
    for _, group in scores.groupby(["source", "band"]):
        if not np.array_equal(np.sort(group["nrc_A_mean"]), np.sort(group["adjusted_arousal"])):
            raise ValueError("Adjustment changed the NRC score distribution within a chamber and length band.")

    diagnostics = []
    for source, group in [("all", scores), *scores.groupby("source")]:
        old, adjusted = group["nrc_A_mean"], group["adjusted_arousal"]
        diagnostics.append({
            "source": source, "weight": weight, "n": len(group),
            "nrc_rank_agreement": old.rank().corr(adjusted.rank()),
            "nrc_pearson": old.corr(adjusted),
            "mean_abs_change": (adjusted - old).abs().mean(),
            "nrc_length_rank_correlation": old.rank().corr(group["log_n_words"].rank()),
            "adjusted_length_rank_correlation": adjusted.rank().corr(group["log_n_words"].rank()),
            "nrc_mean": old.mean(), "adjusted_mean": adjusted.mean(),
            "nrc_sd": old.std(), "adjusted_sd": adjusted.std(),
        })
    diagnostics = pd.DataFrame(diagnostics)
    validation = validate(data, seed)
    output.mkdir(parents=True, exist_ok=True)
    validation.to_csv(output / "external_validation.csv", index=False)
    diagnostics.to_csv(output / f"source_diagnostics_{weight:.2f}.csv", index=False)
    predictions = valence.loc[template.id].rename(columns={"nrc_V_mean": TARGETS[0]})
    predictions[TARGETS[1]] = new
    write_submission(output / f"submission_arousal_style_{weight:.2f}.csv", template, predictions, float_format=None)
    print(validation.round(4).to_string(index=False))
    print(diagnostics.round(4).to_string(index=False))


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=root / "data")
    parser.add_argument("--weight", type=float, choices=WEIGHTS[1:], default=WEIGHTS[2])
    parser.add_argument("--seed", type=int, default=53)
    args = parser.parse_args()
    run(args.data, args.weight, args.seed)


if __name__ == "__main__":
    main()
