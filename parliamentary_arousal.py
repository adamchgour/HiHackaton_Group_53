"""Evaluate text-only parliamentary arousal and the value of speech-style clusters."""

import argparse
from pathlib import Path
import re

import numpy as np
import pandas as pd

from emotion_benchmark import read_sample, tokens
from train_submission import DOWNLOADS, Ridge, concordance, fetch_inputs, featurize, read_lexicons

CANADIAN = "https://raw.githubusercontent.com/ccochrane/emotionTranscripts/master/"
CANADIAN_FILES = {
    name: CANADIAN + name
    for name in ("hansardExtractedVideoTranscripts.csv", "fullCodingData.csv")
}
IDEST_FILES = {"IDEST_Database.csv": "https://osf.io/download/xh4kv/"}
STYLE_NAMES = ["procedure", "address", "obligation", "first_person", "negation", "repetition", "questions"]
PHRASES = {
    "en": {
        "procedure": r"\b(?:the house will|the sitting is|order paper|the motion is|i call upon|i move that|the question is|leave to introduce)\b",
        "address": r"\b(?:mr\.? speaker|madam speaker|honou?rable member|my colleague|the chair)\b",
        "obligation": r"\b(?:must|should|have to|need to|required)\b",
        "first_person": r"\b(?:i|we|my|our)\b",
        "negation": r"\b(?:not|never|neither|cannot)\b|n['’]t\b",
        "urgency": r"\b(?:urgent(?:ly)?|immediate(?:ly)?|right now|without delay|critical|crisis)\b",
        "intensifiers": r"\b(?:utterly|absolutely|extremely|deeply|totally|incredibly|exceptionally)\b",
    },
    "fr": {
        "procedure": r"\b(?:la séance est|ordre du jour|la parole est|je donne la parole|la motion est|mis aux voix|je mets aux voix)\b",
        "address": r"\b(?:monsieur le président|madame la présidente|cher collègue|chers collègues|mes chers collègues)\b",
        "obligation": r"\b(?:doit|doivent|devons|devrait|il faut|obligatoire)\b",
        "first_person": r"\b(?:je|nous|mon|notre)\b|\bj['’]",
        "negation": r"\b(?:pas|jamais|nullement|guère)\b",
        "urgency": r"\b(?:urgent(?:e|es|s)?|urgence|immédiatement|dès maintenant|sans délai|critique|crise)\b",
        "intensifiers": r"\b(?:absolument|extrêmement|profondément|totalement|incroyablement|exceptionnellement)\b",
    },
}
PATTERNS = {lang: {name: re.compile(pattern, re.IGNORECASE) for name, pattern in group.items()}
            for lang, group in PHRASES.items()}
METHODS = ["nrc_mean", "nrc_calibrated", "arousal_ridge", "arousal_style", "arousal_style_clusters"]


def load_canadian(directory):
    excerpts = pd.read_csv(directory / "hansardExtractedVideoTranscripts.csv")
    ratings = pd.read_csv(directory / "fullCodingData.csv")
    rows = excerpts.merge(ratings, left_on="ID_main", right_on="Video", validate="one_to_one")
    if len(rows) != len(excerpts) or len(rows) != len(ratings):
        raise ValueError("Canadian excerpts and ratings do not have matching clip IDs.")
    coder_columns = [f"t{i}ActAvg" for i in (1, 2, 3)]
    rows["text_activation"] = rows[coder_columns].mean(axis=1) / 10
    rows["video_activation"] = rows[[f"v{i}ActAvg" for i in (1, 2, 3)]].mean(axis=1) / 10
    if not rows["text_activation"].between(0, 1).all():
        raise ValueError("Unexpected text activation ratings.")
    # Keep exact repeat texts in the same split by retaining one canonical excerpt.
    canonical = rows["english"].str.casefold().str.replace(r"\s+", " ", regex=True).str.strip()
    rows = rows.loc[~canonical.duplicated()].reset_index(drop=True)
    if rows[["Date", "Speaker", "english", "floor", "French"]].isna().any().any():
        raise ValueError("Missing required Canadian excerpt fields.")
    print(f"Joined {len(excerpts):,} clips by ID. Kept {len(rows):,} unique texts.", flush=True)
    return rows


def speech_features(texts, languages):
    style, intensity = [], []
    for text, language in zip(texts, languages, strict=True):
        words = tokens(text)
        length = max(len(words), 1)
        patterns = PATTERNS[language]
        pairs = list(zip(words, words[1:]))
        repetition = (len(pairs) - len(set(pairs))) / max(len(pairs), 1)
        style.append([
            len(patterns["procedure"].findall(text)) / length,
            len(patterns["address"].findall(text)) / length,
            len(patterns["obligation"].findall(text)) / length,
            len(patterns["first_person"].findall(text)) / length,
            len(patterns["negation"].findall(text)) / length,
            repetition,
            int("?" in text),
        ])
        intensity.append([
            np.log1p(text.count("!")),
            len(patterns["urgency"].findall(text)) / length,
            len(patterns["intensifiers"].findall(text)) / length,
            np.log1p(len(words)),
        ])
    return np.asarray(style), np.asarray(intensity)


def squared_distances(matrix, centers):
    return np.sum((matrix[:, None, :] - centers[None, :, :]) ** 2, axis=2)


def fit_kmeans(matrix, n_clusters, seed):
    rng = np.random.default_rng(seed)
    best_inertia, best = np.inf, None
    for _ in range(8):
        centers = matrix[rng.choice(len(matrix), n_clusters, replace=False)].copy()
        for _ in range(50):
            labels = squared_distances(matrix, centers).argmin(axis=1)
            update = np.stack([
                matrix[labels == k].mean(axis=0) if (labels == k).any() else matrix[rng.integers(len(matrix))]
                for k in range(n_clusters)
            ])
            if np.allclose(centers, update):
                break
            centers = update
        inertia = squared_distances(matrix, centers).min(axis=1).sum()
        if inertia < best_inertia:
            best_inertia, best = inertia, centers
    return best


def adjusted_rand(first, second):
    counts = pd.crosstab(first, second).to_numpy()
    choose2 = lambda n: n * (n - 1) / 2
    shared = choose2(counts).sum()
    a, b = choose2(counts.sum(axis=0)).sum(), choose2(counts.sum(axis=1)).sum()
    expected = a * b / choose2(counts.sum())
    maximum = (a + b) / 2
    return (shared - expected) / (maximum - expected) if maximum != expected else 1.0


class StyleClusters:
    def fit(self, style, languages, n_clusters, seed):
        self.scales = {}
        for language in ("en", "fr"):
            local = style[languages == language]
            self.scales[language] = (local.mean(axis=0), np.maximum(local.std(axis=0), 1e-6))
        scaled = self.transform(style, languages)
        self.centers = fit_kmeans(scaled, n_clusters, seed)
        alternative = fit_kmeans(scaled, n_clusters, seed + 1)
        labels = squared_distances(scaled, self.centers).argmin(axis=1)
        other_labels = squared_distances(scaled, alternative).argmin(axis=1)
        self.stability = adjusted_rand(labels, other_labels)
        self.temperature = max(float(np.median(squared_distances(scaled, self.centers).min(axis=1))), 0.1)
        return self

    def transform(self, style, languages):
        scaled = np.empty_like(style)
        for language, (mean, scale) in self.scales.items():
            mask = languages == language
            scaled[mask] = np.clip((style[mask] - mean) / scale, -3, 3)
        return scaled

    def membership(self, style, languages):
        distances = squared_distances(self.transform(style, languages), self.centers)
        weights = np.exp(-(distances - distances.min(axis=1, keepdims=True)) / self.temperature)
        return weights / weights.sum(axis=1, keepdims=True)


def arousal_feature_blocks(texts, languages, lexicons):
    lexical, _ = featurize(texts, languages, lexicons)
    style, intensity = speech_features(texts, languages)
    # Select the arousal mean, spread, extrema, coverage, tails, and valence magnitude.
    basic = np.column_stack((lexical[:, [1, 4, 7, 10, 12, 14, 15, 18]], intensity))
    return lexical[:, 1], basic, style


def build_features(texts, languages, lexicons, clusters):
    nrc, basic, style = arousal_feature_blocks(texts, languages, lexicons)
    with_style = np.column_stack((basic, style))
    memberships = clusters.membership(style, languages)
    return {
        "nrc_mean": nrc,
        "arousal_ridge": basic,
        "arousal_style": with_style,
        "arousal_style_clusters": np.column_stack((with_style, memberships)),
        "cluster": memberships.argmax(axis=1),
    }


def grouped_folds(groups, n_splits, seed):
    """Assign complete groups to folds while balancing the number of excerpts."""
    groups = np.asarray(groups)
    ids, counts = np.unique(groups, return_counts=True)
    if len(ids) < n_splits:
        raise ValueError(f"Need at least {n_splits} different groups.")
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(ids))
    indices = indices[np.argsort(-counts[indices], kind="stable")]
    sizes = np.zeros(n_splits, dtype=int)
    assignments = {}
    for index in indices:
        fold = sizes.argmin()
        assignments[ids[index]] = fold
        sizes[fold] += counts[index]
    return np.asarray([assignments[group] for group in groups])


def scale_scores(reference_scores, reference_y, score):
    spread = reference_scores.std()
    if spread < 1e-8:
        return np.full(len(score), reference_y.mean())
    return np.clip(reference_y.mean() + (score - reference_scores.mean()) * reference_y.std() / spread, 0, 1)


def fit_grouped_ridge(x, y, groups, seed):
    inner = grouped_folds(groups, 4, seed)
    best = (-np.inf, None, None)
    for penalty in (10, 50, 200):
        oof = np.empty(len(y))
        for fold in np.unique(inner):
            valid = inner == fold
            oof[valid] = Ridge().fit(x[~valid], y[~valid], penalty).predict(x[valid])
        candidate = concordance(y, scale_scores(oof, y, oof))
        if candidate > best[0]:
            best = candidate, penalty, oof
    _, penalty, oof = best
    return Ridge().fit(x, y, penalty), oof


def predict_models(train, test, y, groups, seed):
    predictions = {
        "nrc_mean": test["nrc_mean"],
        "nrc_calibrated": scale_scores(train["nrc_mean"], y, test["nrc_mean"]),
    }
    for method in METHODS[2:]:
        model, oof = fit_grouped_ridge(train[method], y, groups, seed)
        estimates = model.predict(test[method])
        predictions[method] = scale_scores(oof, y, estimates)
    return predictions


def select(features, rows):
    return {name: values[rows] for name, values in features.items()}


def cross_validate(rows, english, french, group_column, seed):
    groups = rows[group_column].to_numpy()
    labels = rows["text_activation"].to_numpy()
    is_french = rows["French"].to_numpy() == 1
    folds = grouped_folds(groups, 5, seed)
    outputs = []
    for fold in np.unique(folds):
        valid = folds == fold
        original_en = valid & ~is_french
        original_fr = valid & is_french
        for name, target, features, fit in [
            ("all_english_rendering", valid, english, ~valid),
            ("original_english", original_en, english, ~valid & ~is_french),
            ("french_floor_transfer", original_fr, french, ~valid & ~is_french),
        ]:
            estimates = predict_models(select(english, fit), select(features, target),
                                       labels[fit], groups[fit], seed + int(fold))
            output = rows.loc[target, ["ID_main", "Date", "Speaker", "French", "text_activation", "video_activation"]].copy()
            output.insert(0, "evaluation", group_column.lower())
            output.insert(1, "subset", name)
            output["fold"] = fold
            output["style_cluster"] = features["cluster"][target]
            text_column = "floor" if name == "french_floor_transfer" else "english"
            output["contains_question"] = rows.loc[target, text_column].str.contains("?", regex=False)
            outputs.append(output.assign(**estimates))
    return pd.concat(outputs, ignore_index=True)


def metrics(y, p):
    correlation = np.corrcoef(y, p)[0, 1] if min(y.std(), p.std()) > 1e-8 else np.nan
    return {"ccc": concordance(y, p), "pearson": correlation, "rmse": np.sqrt(np.mean((y - p) ** 2))}


def metric_table(oof, idest):
    rows = []
    for (evaluation, subset), group in oof.groupby(["evaluation", "subset"]):
        for method in METHODS:
            rows.append({"evaluation": evaluation, "subset": subset, "method": method, "n": len(group),
                         **metrics(group["text_activation"].to_numpy(), group[method].to_numpy())})
    for method in METHODS:
        rows.append({"evaluation": "external", "subset": "idest_original_french", "method": method, "n": len(idest),
                     **metrics(idest["text_activation"].to_numpy(), idest[method].to_numpy())})
    return pd.DataFrame(rows)


def bootstrap_deltas(oof, seed):
    rng = np.random.default_rng(seed)
    output = []
    for (evaluation, subset), group in oof.groupby(["evaluation", "subset"]):
        column = "Date" if evaluation == "date" else "Speaker"
        blocks = [block for _, block in group.groupby(column).indices.items()]
        y = group["text_activation"].to_numpy()
        for method, baseline in [
            ("arousal_ridge", "nrc_calibrated"),
            ("arousal_style", "arousal_ridge"),
            ("arousal_style_clusters", "arousal_style"),
            ("arousal_style_clusters", "nrc_calibrated"),
        ]:
            a, b = group[method].to_numpy(), group[baseline].to_numpy()
            samples = []
            for _ in range(600):
                chosen = rng.integers(len(blocks), size=len(blocks))
                ix = np.concatenate([blocks[index] for index in chosen])
                samples.append(concordance(y[ix], a[ix]) - concordance(y[ix], b[ix]))
            low, high = np.quantile(samples, [0.025, 0.975])
            output.append({"evaluation": evaluation, "subset": subset, "method": method, "baseline": baseline,
                           "delta_ccc": concordance(y, a) - concordance(y, b), "lower_95": low, "upper_95": high})
    return pd.DataFrame(output)


def question_breakdown(oof):
    rows = []
    date_holdout = oof.loc[oof["evaluation"].eq("date")]
    for (subset, question), group in date_holdout.groupby(["subset", "contains_question"]):
        for method in METHODS:
            rows.append({"subset": subset, "contains_question": question, "method": method, "n": len(group),
                         **metrics(group["text_activation"].to_numpy(), group[method].to_numpy())})
    return pd.DataFrame(rows)


def run(args):
    external = args.data / "external"
    lexicons = {name: url for name, url in DOWNLOADS.items()
                if name in ("NRC-VAD-Lexicon.zip", "Lexique383.tsv")}
    fetch_inputs(external, args.download, {**lexicons, **IDEST_FILES})
    fetch_inputs(external / "canadian", args.download, CANADIAN_FILES)
    lexicon = read_lexicons(external / "NRC-VAD-Lexicon.zip", external / "Lexique383.tsv")
    canadian = load_canadian(external / "canadian")
    french = canadian["French"].map({0: "en", 1: "fr"}).to_numpy()
    english = np.full(len(canadian), "en")

    print("Sampling the four unlabeled parliamentary sources and fitting style clusters.", flush=True)
    unlabeled = read_sample(args.data / "x_train_final.csv", args.sample_per_source,
                            ["id", "source", "clean_text", "nrc_A_mean"], args.seed)
    language = unlabeled["language"].to_numpy()
    style, _ = speech_features(unlabeled["clean_text"], language)
    clusters = StyleClusters().fit(style, language, args.clusters, args.seed)
    unlabeled["cluster"] = clusters.membership(style, language).argmax(axis=1)
    unlabeled["words"] = unlabeled["clean_text"].map(lambda text: len(tokens(text)))
    unlabeled["exclamation"] = unlabeled["clean_text"].str.contains("!", regex=False)
    profile = unlabeled.groupby(["cluster", "source"], as_index=False).agg(
        cases=("id", "size"), median_words=("words", "median"), nrc_mean=("nrc_A_mean", "mean"),
        exclamation_rate=("exclamation", "mean"),
    )
    style_profile = pd.DataFrame(clusters.centers, columns=STYLE_NAMES).rename_axis("cluster").reset_index()

    print("Running nested held-out-date and held-out-speaker evaluations.", flush=True)
    en_features = build_features(canadian["english"], english, lexicon, clusters)
    floor_features = build_features(canadian["floor"], french, lexicon, clusters)
    oof = pd.concat([cross_validate(canadian, en_features, floor_features, group, args.seed)
                     for group in ("Date", "Speaker")], ignore_index=True)

    idest = pd.read_csv(external / "IDEST_Database.csv", sep=";", encoding="cp1252")
    idest = idest.loc[idest["language"].astype(str).str.strip().str.casefold().eq("french")].copy()
    idest["text_activation"] = (pd.to_numeric(idest["arousal_mean_original"].astype(str).str.replace(",", "."),
                                             errors="coerce") - 1) / 8
    idest = idest.dropna(subset=["text", "text_activation"])
    if idest.empty or not idest["text_activation"].between(0, 1).all():
        raise ValueError("Expected original French IDEST arousal ratings on a 1–9 scale.")
    features = build_features(idest["text"], np.full(len(idest), "fr"), lexicon, clusters)
    original_en = canadian["French"].eq(0).to_numpy()
    fitted = predict_models(select(en_features, original_en), features,
                            canadian.loc[original_en, "text_activation"].to_numpy(),
                            canadian.loc[original_en, "Date"].to_numpy(), args.seed)
    idest = idest[["code", "text_activation"]].assign(**fitted)

    summary = metric_table(oof, idest)
    deltas = bootstrap_deltas(oof, args.seed)
    residuals = oof.loc[oof["evaluation"].eq("date") & oof["subset"].eq("all_english_rendering")].copy()
    for method in METHODS:
        residuals[method] = (residuals[method] - residuals["text_activation"]).abs()
    by_style = residuals.groupby("style_cluster")[METHODS].mean().join(
        residuals.groupby("style_cluster").size().rename("n")
    )
    rated = canadian.dropna(subset=["video_activation"])
    agreement = metrics(rated["text_activation"].to_numpy(), rated["video_activation"].to_numpy())
    args.output.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output / "metrics.csv", index=False)
    deltas.to_csv(args.output / "paired_ccc_deltas.csv", index=False)
    question_breakdown(oof).to_csv(args.output / "question_breakdown.csv", index=False)
    oof.to_csv(args.output / "canadian_oof.csv", index=False)
    idest.to_csv(args.output / "idest_french_predictions.csv", index=False)
    profile.to_csv(args.output / "cluster_profiles.csv", index=False)
    style_profile.to_csv(args.output / "cluster_centers.csv", index=False)
    by_style.to_csv(args.output / "cluster_error.csv")
    pd.DataFrame([{"n": len(rated), **agreement}]).to_csv(args.output / "text_video_agreement.csv", index=False)
    pd.DataFrame([{"n": len(unlabeled), "clusters": args.clusters, "restart_adjusted_rand": clusters.stability}]).to_csv(
        args.output / "cluster_stability.csv", index=False
    )
    print(summary.pivot(index=["evaluation", "subset"], columns="method", values="ccc").round(3).to_string())
    print(f"Cluster restart adjusted Rand index: {clusters.stability:.3f}")
    print(f"Text/video arousal Pearson on {len(rated)} clips: {agreement['pearson']:.3f}")
    print(f"Reports: {args.output.resolve()}")


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=root / "data")
    parser.add_argument("--output", type=Path, help="Default: <data>/parliamentary_arousal")
    parser.add_argument("--download", action="store_true", help="Fetch missing datasets")
    parser.add_argument("--sample-per-source", type=int, default=2500)
    parser.add_argument("--clusters", type=int, default=6)
    parser.add_argument("--seed", type=int, default=53)
    args = parser.parse_args()
    args.output = args.output or args.data / "parliamentary_arousal"
    if args.sample_per_source < 2 or not 2 <= args.clusters <= 4 * args.sample_per_source:
        parser.error("Choose at least two rows per source and a feasible cluster count.")
    run(args)


if __name__ == "__main__":
    main()
