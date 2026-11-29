"""Learn a weakly supervised arousal ranking from unlabeled parliamentary text."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from emotion_benchmark import SOURCES, behavioral_pairs, read_sample, tokens
from parliamentary_arousal import load_canadian, metrics, speech_features
from train_submission import TARGETS, featurize, read_lexicons, write_submission


RULES = {
    "en": {
        "urgency": r"\b(?:urgent(?:ly)?|immediat\w*|without delay|right now|at once|no time to lose)\b",
        "demand": r"\b(?:must|need to|have to|demand\w*|insist\w*|call on|call upon)\b",
        "emphasis": r"\b(?:utterly|absolutely|extremely|deeply|totally|incredibly|exceptionally|wholly)\b",
        "praise": r"\b(?:delight\w*|thrill\w*|magnificent|remarkable|excellent|congratulat\w*|triumph\w*)\b",
        "criticism": r"\b(?:outrage\w*|disgrace\w*|appall\w*|unacceptable|disastr\w*|condemn\w*)\b",
        "procedure": r"\b(?:the sitting is|the house will|i move that|order paper|the motion is|the question is|leave to introduce)\b",
        "hedging": r"\b(?:perhaps|may wish|might consider|could consider|i suggest|we could|it may be)\b",
    },
    "fr": {
        "urgency": r"\b(?:urgent\w*|urgence|immédiat\w*|sans délai|dès maintenant|au plus vite|il y a urgence)\b",
        "demand": r"\b(?:il faut|nous devons|doivent|exige\w*|réclam\w*|j['’]insiste|nous insistons)\b",
        "emphasis": r"\b(?:absolument|extrêmement|profondément|totalement|incroyablement|exceptionnellement|complètement)\b",
        "praise": r"\b(?:réjoui\w*|formidable|magnifique|remarquable|excellent\w*|félicit\w*|triomphe\w*)\b",
        "criticism": r"\b(?:scandal\w*|indign\w*|honte\w*|inadmissible|inacceptable|désastre\w*|condamn\w*)\b",
        "procedure": r"\b(?:la séance est|ordre du jour|la parole est|je donne la parole|mis aux voix|je mets aux voix)\b",
        "hedging": r"\b(?:peut-être|pourrait|pourrions|je suggère|il serait possible|il me semble|il conviendrait)\b",
    },
}
PATTERNS = {
    lang: {name: re.compile(rule, re.IGNORECASE) for name, rule in rules.items()}
    for lang, rules in RULES.items()
}
MASKS = {lang: re.compile("|".join(rules.values()), re.IGNORECASE) for lang, rules in RULES.items()}
FAMILIES = ("urgent_demand", "emphatic_praise", "emphatic_criticism", "repeated_demand")
METHODS = ["nrc_mean", "chunk_lexical", "pairwise_full", "pairwise_masked"]
FEATURE_NAMES = [
    "arousal_mean", "arousal_std", "arousal_max", "arousal_min", "coverage",
    "high_arousal_fraction", "low_arousal_fraction", "procedure", "address", "obligation",
    "first_person", "negation", "repetition", "urgency", "intensifiers",
]
MIN_TOPIC_SIM = 0.08


def rule_signals(text, language):
    hits = {name: len(pat.findall(text)) for name, pat in PATTERNS[language].items()}
    flags = (
        hits["urgency"] and hits["demand"],
        hits["emphasis"] and hits["praise"],
        hits["emphasis"] and hits["criticism"],
        hits["demand"] >= 2 and (hits["emphasis"] or hits["urgency"]),
    )
    high = next((name for name, flag in zip(FAMILIES, flags, strict=True) if flag), "")
    low = next((name for name in ("procedure", "hedging") if hits[name]), "")
    if any(hits[name] for name in ("urgency", "emphasis", "demand", "praise", "criticism")):
        low = ""
    return high, low


def mask_triggers(text, language):
    return MASKS[language].sub(" ", text)


def topic_vectors(documents):
    counts = [Counter(word for word in tokens(text) if len(word) >= 4) for text in documents]
    frequencies = Counter(term for row in counts for term in row)
    size = len(counts)
    vectors = []
    for row in counts:
        weights = {
            term: (1 + np.log(count)) * np.log((1 + size) / (1 + frequencies[term]))
            for term, count in row.items() if 3 <= frequencies[term] <= 0.35 * size
        }
        norm = np.sqrt(sum(value ** 2 for value in weights.values()))
        vectors.append({term: value / norm for term, value in weights.items()} if norm else {})
    return vectors


def match_pairs(frame, masked_text, seed):
    rng = np.random.default_rng(seed)
    results = []
    for source, rows in frame.groupby("source", sort=True):
        positions = rows.index.to_numpy()
        vectors = topic_vectors(masked_text[positions])
        length = frame.loc[positions, "words"].to_numpy()
        valence = frame.loc[positions, "nrc_V_mean"].to_numpy()
        high_groups = frame.loc[positions, "high_rule"].to_numpy()
        low_groups = frame.loc[positions, "low_rule"].to_numpy()
        lows = defaultdict(list)
        for low in np.flatnonzero(low_groups != ""):
            for term, weight in vectors[low].items():
                lows[term].append((low, weight))
        used = Counter()
        for high in rng.permutation(np.flatnonzero(high_groups != "")):
            v = vectors[high]
            similarities = defaultdict(float)
            for term in sorted(v, key=v.get, reverse=True)[:16]:
                for low, weight in lows[term]:
                    if used[low] < 4 and abs(np.log(length[high] / length[low])) <= np.log(2.0):
                        if abs(valence[high] - valence[low]) <= 0.10:
                            similarities[low] += v[term] * weight
            # Recompute full cosine for the strongest candidates from the inverted index.
            ranked = sorted(similarities, key=similarities.get, reverse=True)[:40]
            scores = {low: sum(weight * vectors[low].get(term, 0) for term, weight in v.items())
                      for low in ranked}
            if not scores:
                continue
            low = max(scores, key=scores.get)
            if scores[low] >= MIN_TOPIC_SIM:
                used[low] += 1
                results.append({
                    "high_row": positions[high], "low_row": positions[low], "source": source,
                    "rule_family": high_groups[high], "low_rule": low_groups[low],
                    "topic_cosine": scores[low], "high_words": length[high], "low_words": length[low],
                    "high_nrc_valence": valence[high], "low_nrc_valence": valence[low],
                })
    if not results:
        raise ValueError("No eligible pairs. Increase --sample-per-source.")
    return pd.DataFrame(results)


def model_features(texts, languages, lexicons):
    lexical, _ = featurize(texts, languages, lexicons)
    style, intensity = speech_features(texts, languages)
    # Omit punctuation, document length, and signed valence from the ranker.
    features = np.column_stack((lexical[:, [1, 4, 7, 10, 12, 14, 15]],
                                style[:, :-1], intensity[:, [1, 2]]))
    return features, lexical[:, 1], 0.65 * lexical[:, 1] + 0.35 * lexical[:, 7]


class PairwiseRanker:
    """Fit a regularized logistic model on high-minus-low feature vectors."""

    def fit(self, features, pairs):
        high, low = pairs["high_row"].to_numpy(), pairs["low_row"].to_numpy()
        seen = features[np.unique(np.concatenate([high, low]))]
        self.center = seen.mean(axis=0)
        self.scale = np.maximum(seen.std(axis=0), 1e-5)
        standardized = self.transform(features)
        differences = standardized[high] - standardized[low]
        # Give each chamber and rule family equal weight where represented.
        groups = pairs.groupby(["source", "rule_family"])["source"].transform("size").to_numpy()
        weights = 1 / groups
        weights /= weights.sum()
        penalty = 0.10
        self.coef = np.zeros(differences.shape[1])
        gram = differences.T @ (weights[:, None] * differences)
        step = 1 / (0.25 * np.linalg.norm(gram, ord=2) + penalty)
        for _ in range(400):
            margin = differences @ self.coef
            error = np.exp(-np.logaddexp(0, margin))
            gradient = differences.T @ (weights * error) - penalty * self.coef
            if np.linalg.norm(gradient) < 1e-7:
                break
            self.coef += step * gradient
        return self

    def transform(self, features):
        return np.clip((features - self.center) / self.scale, -6, 6)

    def predict(self, features):
        return self.transform(features) @ self.coef


def pair_accuracy(scores, pairs):
    margins = scores[pairs["high_row"].to_numpy()] - scores[pairs["low_row"].to_numpy()]
    return np.mean((margins > 1e-8) + 0.5 * (np.abs(margins) <= 1e-8))


def fit_rankers(features, pairs):
    if pairs.empty:
        raise ValueError("Cannot train a ranker without pairs.")
    return {name: PairwiseRanker().fit(features[name], pairs) for name in METHODS[2:]}


def validate_pairs(features, baselines, pairs):
    summary = []
    for group in ("source", "rule_family"):
        for held_out, test in pairs.groupby(group, sort=True):
            held_ids = np.unique(test[["high_row", "low_row"]].to_numpy())
            clean = ~pairs["high_row"].isin(held_ids) & ~pairs["low_row"].isin(held_ids)
            train = pairs.loc[pairs[group].ne(held_out) & clean]
            predictions = dict(baselines)
            if not train.empty:
                predictions.update({name: model.predict(features[name])
                                    for name, model in fit_rankers(features, train).items()})
            for name in METHODS:
                summary.append({
                    "split": group, "held_out": held_out, "method": name,
                    "training_pairs": len(train), "test_pairs": len(test),
                    "accuracy": pair_accuracy(predictions[name], test) if name in predictions else np.nan,
                })
    return pd.DataFrame(summary)


def make_inputs(texts, languages, lexicons):
    full, nrc, chunk = model_features(texts, languages, lexicons)
    masked = [mask_triggers(text, lang) for text, lang in zip(texts, languages, strict=True)]
    blind, _, _ = model_features(masked, languages, lexicons)
    return {"pairwise_full": full, "pairwise_masked": blind}, {"nrc_mean": nrc, "chunk_lexical": chunk}


def calibration(features, baselines, models):
    reference = baselines["nrc_mean"]
    mapping = {}
    methods = {**baselines, **{name: model.predict(features[name]) for name, model in models.items()}}
    for name in METHODS[1:]:
        values = methods[name]
        scale = reference.std() / max(values.std(), 1e-8)
        mapping[name] = (reference.mean() - scale * values.mean(), scale)
    return mapping


def predict_text(texts, languages, lexicons, models, mapping):
    features, scores = make_inputs(texts, languages, lexicons)
    scores.update({name: model.predict(features[name]) for name, model in models.items()})
    for name, (intercept, scale) in mapping.items():
        scores[name] = np.clip(intercept + scale * scores[name], 0, 1)
    return scores


def evaluate_external(external, lexicons, models, mapping):
    tables = []
    canadian = external / "canadian"
    required = ["hansardExtractedVideoTranscripts.csv", "fullCodingData.csv"]
    if all((canadian / name).is_file() for name in required):
        data = load_canadian(canadian)
        for is_french, name, column, lang in [
            (False, "canadian_original_english", "english", "en"),
            (True, "canadian_french_floor", "floor", "fr"),
        ]:
            subset = data.loc[data["French"].eq(int(is_french))]
            scores = predict_text(subset[column], [lang] * len(subset), lexicons, models, mapping)
            tables.append((name, subset["text_activation"].to_numpy(), scores))
    path = external / "IDEST_Database.csv"
    if path.is_file():
        data = pd.read_csv(path, sep=";", encoding="cp1252")
        data = data.loc[data["language"].str.casefold().eq("french")].dropna(subset=["text", "arousal_mean_original"])
        actual = (pd.to_numeric(data["arousal_mean_original"].astype(str).str.replace(",", ".")) - 1) / 8
        scores = predict_text(data["text"], ["fr"] * len(data), lexicons, models, mapping)
        tables.append(("idest_original_french", actual.to_numpy(), scores))
    return pd.DataFrame([
        {"dataset": name, "method": method, "n": len(actual), **metrics(actual, scores[method])}
        for name, actual, scores in tables for method in METHODS
    ], columns=["dataset", "method", "n", "ccc", "pearson", "rmse"])


def evaluate_behavior(lexicons, models, mapping):
    results = []
    for language in ("en", "fr"):
        pairs = behavioral_pairs(language)
        pairs = pairs.loc[pairs["test"].isin(["arousal_negative", "arousal_positive", "speaker_header"])
                          & pairs["dimension"].eq("arousal")]
        lang = [language] * len(pairs)
        before = predict_text(pairs["before"], lang, lexicons, models, mapping)
        after = predict_text(pairs["after"], lang, lexicons, models, mapping)
        for method in METHODS:
            change = after[method] - before[method]
            passed = np.where(pairs["test"].eq("speaker_header"), np.abs(change) <= 0.01, change > 0.001)
            results.append(pairs[["test"]].assign(language=language, method=method, passed=passed))
    return pd.concat(results).groupby(["language", "test", "method"], as_index=False).agg(
        passed=("passed", "sum"), cases=("passed", "size")
    )


def run(args):
    external = args.data / "external"
    lexicons = read_lexicons(external / "NRC-VAD-Lexicon.zip", external / "Lexique383.tsv")
    frame = read_sample(args.data / "x_train_final.csv", args.sample_per_source,
                        ["id", "source", "clean_text", "nrc_V_mean"], args.seed)
    frame["words"] = frame["clean_text"].map(lambda text: len(tokens(text)))
    frame = frame.loc[frame["words"].ge(12) & frame["nrc_V_mean"].notna()].reset_index(drop=True)
    frame[["high_rule", "low_rule"]] = [
        rule_signals(text, lang) for text, lang in zip(frame["clean_text"], frame["language"], strict=True)
    ]
    masked = np.asarray([mask_triggers(text, lang)
                         for text, lang in zip(frame["clean_text"], frame["language"], strict=True)])
    pairs = match_pairs(frame, masked, args.seed)
    print(f"Matched {len(pairs):,} preference pairs from {len(frame):,} eligible excerpts.", flush=True)
    print(pairs.groupby(["source", "rule_family"]).size().unstack(fill_value=0).to_string(), flush=True)

    features, baselines = make_inputs(frame["clean_text"], frame["language"], lexicons)
    validation = validate_pairs(features, baselines, pairs)
    models = fit_rankers(features, pairs)
    mapping = calibration(features, baselines, models)
    external_metrics = evaluate_external(external, lexicons, models, mapping)
    behavior = evaluate_behavior(lexicons, models, mapping)

    args.output.mkdir(parents=True, exist_ok=True)
    pairs["high_id"] = frame["id"].to_numpy()[pairs["high_row"]]
    pairs["low_id"] = frame["id"].to_numpy()[pairs["low_row"]]
    pairs.drop(columns=["high_row", "low_row"]).to_csv(args.output / "training_pairs.csv", index=False)
    validation.to_csv(args.output / "pair_validation.csv", index=False)
    external_metrics.to_csv(args.output / "external_metrics.csv", index=False)
    behavior.to_csv(args.output / "behavior.csv", index=False)
    model_data = {
        "features": FEATURE_NAMES, "calibration": mapping,
        "models": {name: {"center": model.center.tolist(), "scale": model.scale.tolist(),
                          "coefficients": model.coef.tolist()} for name, model in models.items()},
    }
    (args.output / "models.json").write_text(json.dumps(model_data, indent=2) + "\n")
    print("\nHeld-out weak-pair accuracy")
    print(validation.pivot(index=["split", "held_out"], columns="method", values="accuracy").round(3).to_string())
    if not external_metrics.empty:
        print("\nIndependent external arousal results")
        print(external_metrics.round(3).to_string(index=False))
    print(f"\nReports: {args.output.resolve()}")


def export_submission(data, model_path):
    stored = json.loads(model_path.read_text())
    if stored["features"] != FEATURE_NAMES:
        raise ValueError("Saved model features differ from the current code. Rerun training.")
    parameters = stored["models"]["pairwise_full"]
    ranker = PairwiseRanker()
    ranker.center = np.asarray(parameters["center"])
    ranker.scale = np.asarray(parameters["scale"])
    ranker.coef = np.asarray(parameters["coefficients"])
    offset, multiplier = stored["calibration"]["pairwise_full"]
    template = pd.read_csv(data / "y_test_zero.csv")
    if list(template.columns) != ["id", *TARGETS] or not template["id"].is_unique or template["id"].isna().any():
        raise ValueError("Unexpected submission template columns or IDs.")

    external = data / "external"
    lexicons = read_lexicons(external / "NRC-VAD-Lexicon.zip", external / "Lexique383.tsv")
    columns = ["id", "source", "clean_text", "nrc_V_mean"]
    parts = []
    for batch in pd.read_csv(data / "x_test_final.csv", usecols=columns, chunksize=10_000):
        languages = batch["source"].map(SOURCES)
        if languages.isna().any():
            raise ValueError(f"Unexpected sources: {batch.loc[languages.isna(), 'source'].unique()}")
        features, _, _ = model_features(batch["clean_text"].fillna(""), languages, lexicons)
        arousal = np.clip(offset + multiplier * ranker.predict(features), 0, 1)
        parts.append(pd.DataFrame({
            TARGETS[0]: batch["nrc_V_mean"].to_numpy(),
            TARGETS[1]: arousal,
        }, index=batch["id"]))
        if len(parts) % 5 == 0:
            print(f"Scored {len(parts) * 10_000:,} of {len(template):,} test excerpts", flush=True)

    scores = pd.concat(parts, verify_integrity=True)
    if len(scores) != len(template) or not template["id"].isin(scores.index).all():
        raise ValueError("Test and template IDs differ.")
    write_submission(data / "submission_pairwise_arousal.csv", template, scores.loc[template["id"]],
                     float_format=None)


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=root / "data")
    parser.add_argument("--output", type=Path, help="Default: <data>/pairwise_arousal")
    parser.add_argument("--sample-per-source", type=int, default=15_000)
    parser.add_argument("--seed", type=int, default=53)
    parser.add_argument("--submission", action="store_true", help="Export predictions from the saved full ranker")
    args = parser.parse_args()
    args.output = args.output or args.data / "pairwise_arousal"
    if args.sample_per_source < 1:
        parser.error("--sample-per-source must be positive.")
    model_path = args.output / "models.json"
    if not args.submission or not model_path.is_file():
        run(args)
    if args.submission:
        export_submission(args.data, model_path)


if __name__ == "__main__":
    main()
