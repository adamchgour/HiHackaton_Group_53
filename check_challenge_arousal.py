"""Score the challenge offline and inspect transfer, score scale, and source effects."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from emotion_benchmark import SOURCES
from parliamentary_arousal import arousal_feature_blocks, fit_grouped_ridge, grouped_folds, load_canadian, metrics, scale_scores
from train_submission import read_lexicons

VARIANTS = ("style_no_question", "style_no_question_exclamation_length")


def designs(text, language, lexicons):
    nrc, basic, style = arousal_feature_blocks(text, language, lexicons)
    # Basic features 8 and 11 are exclamation count and word count. The last style feature is question presence.
    return nrc, {
        VARIANTS[0]: np.column_stack((basic, style[:, :-1])),
        VARIANTS[1]: np.column_stack((basic[:, [*range(8), 9, 10]], style[:, :-1])),
    }


def validate(canadian, english, french, basic_en, basic_fr, seed):
    outputs = []
    is_fr = canadian["French"].to_numpy() == 1
    y = canadian["text_activation"].to_numpy()
    for group in ("Date", "Speaker"):
        groups = canadian[group].to_numpy()
        folds = grouped_folds(groups, 5, seed)
        baseline = np.empty(len(canadian))
        estimates = {name: np.empty(len(canadian)) for name in VARIANTS}
        for fold in np.unique(folds):
            train = (folds != fold) & ~is_fr
            test_en = (folds == fold) & ~is_fr
            test_fr = (folds == fold) & is_fr
            for test, design, raw in [(test_en, english, basic_en), (test_fr, french, basic_fr)]:
                baseline[test] = scale_scores(basic_en[train], y[train], raw[test])
                for name in VARIANTS:
                    model, oof = fit_grouped_ridge(english[name][train], y[train], groups[train], seed + int(fold))
                    estimates[name][test] = scale_scores(oof, y[train], model.predict(design[name][test]))
        for lang, test in [("en", ~is_fr), ("fr", is_fr)]:
            for name, pred in {"calibrated_nrc": baseline, **estimates}.items():
                outputs.append({"group": group, "language": lang, "method": name, "n": int(test.sum()),
                                **metrics(y[test], pred[test])})
    return pd.DataFrame(outputs)


def score_test(data, lexicons, models, y):
    columns = ["id", "source", "clean_text", "nrc_A_mean", "log_n_words", "exclamation_present", "question_present"]
    results = []
    for batch in pd.read_csv(data / "x_test_final.csv", usecols=columns, chunksize=10_000):
        languages = batch["source"].map(SOURCES)
        if languages.isna().any():
            raise ValueError("Unknown source in the challenge test file.")
        _, features = designs(batch.pop("clean_text").fillna(""), languages, lexicons)
        for name, (model, oof) in models.items():
            batch[name] = scale_scores(oof, y, model.predict(features[name]))
        results.append(batch)
        if len(results) % 5 == 0:
            print(f"Scored {len(results) * 10_000:,} excerpts", flush=True)
    frame = pd.concat(results, ignore_index=True)
    template = pd.read_csv(data / "y_test_zero.csv", usecols=["id"])
    if not frame["id"].is_unique or len(frame) != len(template) or not template.id.isin(frame.id).all():
        raise ValueError("Test IDs differ from the template.")
    return frame.set_index("id").loc[template.id].reset_index()


def summarize(frame):
    rows = []
    for source, group in [("all", frame), *frame.groupby("source")]:
        for name in ("nrc_A_mean", *VARIANTS):
            values = group[name]
            anchored = group[name + "_nrc_scale"] if name in VARIANTS else values
            ranks = values.rank()
            rows.append({
                "source": source, "method": name, "n": len(group),
                "mean": values.mean(), "sd": values.std(),
                "q05": values.quantile(.05), "q95": values.quantile(.95),
                "spearman_with_nrc": ranks.corr(group["nrc_A_mean"].rank()),
                "spearman_with_length": ranks.corr(group["log_n_words"].rank()),
                "spearman_with_exclamation": ranks.corr(group["exclamation_present"].rank()),
                "spearman_with_question": ranks.corr(group["question_present"].rank()),
                "nrc_scale_mean": anchored.mean(), "nrc_scale_sd": anchored.std(),
                "mean_abs_change_from_nrc_scale": (anchored - group["nrc_A_mean"]).abs().mean(),
            })
    return pd.DataFrame(rows)


def run(data, output, seed):
    external = data / "external"
    lexicons = read_lexicons(external / "NRC-VAD-Lexicon.zip", external / "Lexique383.tsv")
    canadian = load_canadian(external / "canadian")
    is_fr = canadian["French"].to_numpy() == 1
    en_mean, english = designs(canadian["english"], ["en"] * len(canadian), lexicons)
    fr_mean, french = designs(canadian["floor"], np.where(is_fr, "fr", "en"), lexicons)
    validation = validate(canadian, english, french, en_mean, fr_mean, seed)

    y = canadian.loc[~is_fr, "text_activation"].to_numpy()
    dates = canadian.loc[~is_fr, "Date"].to_numpy()
    models = {name: fit_grouped_ridge(features[~is_fr], y, dates, seed) for name, features in english.items()}
    frame = score_test(data, lexicons, models, y)
    for name in VARIANTS:
        frame[name + "_nrc_scale"] = scale_scores(frame[name].to_numpy(), frame["nrc_A_mean"].to_numpy(),
                                                  frame[name].to_numpy())

    summary = summarize(frame)
    output.mkdir(parents=True, exist_ok=True)
    validation.to_csv(output / "external_validation.csv", index=False)
    summary.to_csv(output / "source_diagnostics.csv", index=False)
    frame.to_csv(output / "offline_predictions.csv", index=False)
    print(validation.round(3).to_string(index=False))
    print(summary.round(3).to_string(index=False))
    print(f"Offline reports written to {output.resolve()}")


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=root / "data")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=53)
    args = parser.parse_args()
    run(args.data, args.output or args.data / "challenge_arousal_check", args.seed)


if __name__ == "__main__":
    main()
