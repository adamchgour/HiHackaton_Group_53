"""Train valence and arousal regressors from public ratings and write a submission."""

import argparse
from collections import defaultdict
from io import TextIOWrapper
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd

from emotion_benchmark import NRC_COLUMNS, SENTENCES, SOURCES, behavioral_pairs, evaluate_pairs, tokens


EMOBANK = "https://raw.githubusercontent.com/JULIELab/EmoBank/master/corpus/"
DOWNLOADS = {
    "emobank.csv": EMOBANK + "emobank.csv",
    "individual_writer_ratings.csv": EMOBANK + "individual_writer_ratings.csv",
    "NRC-VAD-Lexicon.zip": "https://saifmohammad.com/WebDocs/Lexicons/NRC-VAD-Lexicon.zip",
    "Lexique383.tsv": "https://www.lexique.org/databases/Lexique383/Lexique383.tsv",
}
NRC_FILES = {
    "en": "NRC-VAD-Lexicon/NRC-VAD-Lexicon.txt",
    "fr": "NRC-VAD-Lexicon/OneFilePerLanguage/French-NRC-VAD-Lexicon.txt",
}
TARGETS = ["valence_chunks_weighted_mean", "arousal_chunks_weighted_mean"]
MAX_CHUNK_WORDS = 48
NEUTRAL = np.full(3, 0.5)
NO_RATINGS = np.empty((0, 3))
EMPTY_FEATURES = np.array([*NEUTRAL, 0, 0, 0, *NEUTRAL, *NEUTRAL, 0, 0.5, *([0] * 8)])
NEGATIONS = {
    "en": {"not", "never", "no", "cannot", "neither", "nor"},
    "fr": {"pas", "jamais", "nullement", "guère"},
}
SCOPE_BREAKS = {
    "en": {"but", "however", "although", "yet"},
    "fr": {"mais", "pourtant", "cependant", "toutefois"},
}
CONTRACTIONS = re.compile(r"n['’]t\b", re.IGNORECASE)


def fetch_inputs(directory, download, files=DOWNLOADS):
    directory.mkdir(parents=True, exist_ok=True)
    for name, url in files.items():
        path = directory / name
        if path.is_file():
            continue
        if not download:
            raise FileNotFoundError(f"Missing {path}. Run with --download to fetch the public inputs.")
        print(f"Downloading {name}", flush=True)
        with NamedTemporaryFile(dir=directory, delete=False) as temporary:
            temporary_path = Path(temporary.name)
            try:
                with urlopen(url, timeout=60) as response:
                    while block := response.read(1024 * 1024):
                        temporary.write(block)
                temporary.close()
                temporary_path.replace(path)
            finally:
                temporary_path.unlink(missing_ok=True)


def read_lexicons(path, french_forms):
    lexicons = {}
    with ZipFile(path) as archive:
        for language, member in NRC_FILES.items():
            entries = defaultdict(list)
            with TextIOWrapper(archive.open(member), encoding="utf-8-sig") as lines:
                for line in lines:
                    fields = line.rstrip("\r\n").split("\t")
                    if len(fields) < 4 or fields[1] == "Valence":
                        continue
                    term = tokens(fields[0] if language == "en" else fields[-1])
                    if len(term) == 1:
                        entries[term[0]].append(tuple(map(float, fields[1:4])))
            # Several English terms can map to the same French word.
            lexicon = {term: tuple(np.mean(values, axis=0)) for term, values in entries.items()}
            if len(lexicon) < 1_000:
                raise ValueError(f"Expected a full NRC lexicon for {language} in {path}")
            lexicons[language] = lexicon
    french = lexicons["fr"]
    forms = pd.read_csv(french_forms, sep="\t", usecols=["ortho", "lemme", "freqfilms2"])
    forms = forms.dropna(subset=["ortho", "lemme"])
    rated = forms.loc[forms["lemme"].isin(french)].sort_values("freqfilms2", ascending=False, kind="stable")
    for form, lemma in rated[["ortho", "lemme"]].itertuples(index=False, name=None):
        french.setdefault(form, french[lemma])
    return lexicons


def segments(text):
    """Pack sentences into bounded groups and split occasional long sentences."""
    group = []
    for sentence in SENTENCES.split(CONTRACTIONS.sub(" not", text)):
        words = tokens(sentence)
        if not words:
            continue
        if group and len(group) + len(words) > MAX_CHUNK_WORDS:
            yield group
            group = []
        while len(words) > MAX_CHUNK_WORDS:
            yield [(words[:MAX_CHUNK_WORDS], 0, 0)]
            words = words[MAX_CHUNK_WORDS:]
        group.append((words, sentence.count("!"), sentence.count("?")))
    if group:
        yield group


def text_features(text, language, lexicon):
    """Return pooled chunk features and the number of lexicon matches."""
    combined = None
    all_matches = 0
    all_words = 0
    for group in segments(text):
        raw = []
        adjusted_valence = []
        word_count = exclamations = questions = negations = 0
        for words, exclamation_count, question_count in group:
            word_count += len(words)
            exclamations += exclamation_count
            questions += question_count
            scope = 0
            sentence_ratings = []
            for index, word in enumerate(words):
                if word in SCOPE_BREAKS[language]:
                    scope = 0
                if word in NEGATIONS[language]:
                    negations += 1
                    scope = 3
                    if language == "fr":
                        for position, rating_index in sentence_ratings[-2:]:
                            if index - position <= 2:
                                adjusted_valence[rating_index] = 0.75 - 0.5 * raw[rating_index][0]
                    continue
                score = lexicon.get(word)
                if score is None and len(word) > 4 and word.endswith("s"):
                    score = lexicon.get(word[:-1])
                if score is not None:
                    raw.append(score)
                    adjusted_valence.append(0.75 - 0.5 * score[0] if scope else score[0])
                    sentence_ratings.append((index, len(raw) - 1))
                scope = max(scope - 1, 0)
        count = len(raw)
        ratings = np.asarray(raw) if count else NO_RATINGS
        all_matches += count
        all_words += word_count
        means = ratings.mean(axis=0) if count else NEUTRAL
        deviations = ratings.std(axis=0) if count else np.zeros(3)
        high = ratings.max(axis=0) if count else NEUTRAL
        low = ratings.min(axis=0) if count else NEUTRAL
        hot = (ratings[:, 1] > 0.6).mean() if count else 0
        cold = (ratings[:, 1] < 0.4).mean() if count else 0
        negative = (ratings[:, 0] < 0.4).mean() if count else 0
        positive = (ratings[:, 0] > 0.6).mean() if count else 0
        feature = np.array([
            *means, *deviations, *high, *low, count / word_count,
            np.mean(adjusted_valence) if count else 0.5,
            hot, cold, negative, positive, abs(means[0] - 0.5),
            negations / word_count, np.log1p(exclamations), np.log1p(questions),
        ])
        weighted = word_count * feature
        combined = weighted if combined is None else combined + weighted
    if combined is None:
        return EMPTY_FEATURES, 0
    return combined / all_words, all_matches


def featurize(texts, languages, lexicons):
    rows = [text_features(text, language, lexicons[language]) for text, language in zip(texts, languages, strict=True)]
    features, matches = zip(*rows)
    return np.stack(features), np.asarray(matches)


def load_emobank(directory):
    sentences = pd.read_csv(directory / "emobank.csv", usecols=["id", "text"])
    ratings = pd.read_csv(directory / "individual_writer_ratings.csv", usecols=["id", "V", "A"])
    writer = ratings.groupby("id")[["V", "A"]].mean()
    labels = sentences.join(writer, on="id", validate="one_to_one").dropna()
    labels[["V", "A"]] = (labels[["V", "A"]] - 1) / 4
    if not labels[["V", "A"]].apply(lambda col: col.between(0, 1).all()).all():
        raise ValueError("Unexpected EmoBank writer rating scale.")
    return labels


def split_documents(ids, seed):
    """The last two numeric ID fields are sentence offsets within the document."""
    documents = ids.str.replace(r"_\d+_\d+$", "", regex=True)
    unique = np.random.default_rng(seed).permutation(documents.unique())
    first = int(0.70 * len(unique))
    second = int(0.85 * len(unique))
    return tuple(documents.isin(group).to_numpy() for group in (unique[:first], unique[first:second], unique[second:]))


class Ridge:
    def fit(self, features, labels, penalty):
        self.location = features.mean(axis=0)
        self.scale = np.maximum(features.std(axis=0), 1e-6)
        self.intercept = labels.mean()
        standardized = (features - self.location) / self.scale
        gram = standardized.T @ standardized
        gram.flat[::len(gram) + 1] += penalty
        self.coef = np.linalg.solve(gram, standardized.T @ (labels - self.intercept))
        return self

    def predict(self, features):
        # Clip standardized inputs to limit extrapolation under corpus shift.
        return np.clip((features - self.location) / self.scale, -6, 6) @ self.coef + self.intercept


def concordance(actual, predicted):
    centered_actual = actual - actual.mean()
    centered_predicted = predicted - predicted.mean()
    denominator = np.mean(centered_actual ** 2 + centered_predicted ** 2) + (actual.mean() - predicted.mean()) ** 2
    return 2 * np.mean(centered_actual * centered_predicted) / denominator if denominator > 0 else 0.0


def blend(features, matches, model, dimension, weight):
    # Keep a lexicon anchor and trust the trained score less on very short matches.
    effective = weight * np.minimum(matches / 3, 1)
    return np.clip(features[:, dimension] + effective * (model.predict(features) - features[:, dimension]), 0, 1)


def train(external, lexicons, seed, max_weight):
    corpus = load_emobank(external)
    features, matches = featurize(corpus["text"], ["en"] * len(corpus), lexicons)
    labels = corpus[["V", "A"]].to_numpy()
    fit, dev, test = split_documents(corpus["id"], seed)
    print(f"EmoBank document split, rows: train={fit.sum()}, dev={dev.sum()}, held-out={test.sum()}", flush=True)

    models = []
    for dimension, target in enumerate(("valence", "arousal")):
        best = (-np.inf, 0, 0)
        for penalty in (10, 100, 1_000):
            model = Ridge().fit(features[fit], labels[fit, dimension], penalty)
            for weight in np.linspace(0, max_weight, 4):
                estimates = blend(features[dev], matches[dev], model, dimension, weight)
                candidate = concordance(labels[dev, dimension], estimates)
                if candidate > best[0]:
                    best = (candidate, penalty, weight)
        dev_ccc, penalty, weight = best
        model = Ridge().fit(features[fit | dev], labels[fit | dev, dimension], penalty)
        estimates = blend(features[test], matches[test], model, dimension, weight)
        baseline = concordance(labels[test, dimension], features[test, dimension])
        test_ccc = concordance(labels[test, dimension], estimates)
        print(f"{target}: penalty={penalty}, maximum model weight={weight:.2f}, "
              f"dev CCC={dev_ccc:.3f}, held-out CCC={test_ccc:.3f}, local lexicon CCC={baseline:.3f}", flush=True)
        models.append((model, weight))
    return models


def score(texts, languages, lexicons, models):
    features, matches = featurize(texts, languages, lexicons)
    predictions = np.column_stack([
        blend(features, matches, model, dimension, weight)
        for dimension, (model, weight) in enumerate(models)
    ])
    return predictions, matches


def predict(data, template, lexicons, models):
    parts = []
    columns = ["id", "source", "clean_text", *NRC_COLUMNS]
    fallback_count = 0
    rows_seen = 0
    for batch in pd.read_csv(data / "x_test_final.csv", usecols=columns, chunksize=10_000):
        languages = batch["source"].map(SOURCES)
        if languages.isna().any():
            unknown = batch.loc[languages.isna(), "source"].unique()
            raise ValueError(f"Unknown parliamentary source: {unknown}")
        estimated, matches = score(batch["clean_text"].fillna(""), languages, lexicons, models)
        fallback = matches == 0
        provided = batch[NRC_COLUMNS].to_numpy()
        estimated[fallback] = np.where(np.isfinite(provided[fallback]), provided[fallback], 0.5)
        fallback_count += fallback.sum()
        results = pd.DataFrame(estimated, columns=TARGETS, index=batch["id"])
        results["language"] = languages.to_numpy()
        parts.append(results)
        rows_seen += len(batch)
        if rows_seen % 50_000 == 0:
            print(f"Scored {rows_seen:,} of {len(template):,} excerpts", flush=True)
    scores = pd.concat(parts, verify_integrity=True)
    if len(scores) != len(template) or not template["id"].isin(scores.index).all():
        raise ValueError("Test IDs and template IDs differ.")
    print(f"Rows using the provided NRC fallback: {fallback_count:,}", flush=True)
    return scores.loc[template["id"]]


def print_behavior(scores, lexicons, models):
    for language, heldout in scores.groupby("language"):
        pairs = behavioral_pairs(language)
        before, _ = score(pairs["before"], [language] * len(pairs), lexicons, models)
        after, _ = score(pairs["after"], [language] * len(pairs), lexicons, models)
        report = evaluate_pairs(pairs, before, after, heldout[TARGETS].to_numpy())
        totals = report.groupby(["dimension", "test"])["pass"].agg(["sum", "size"])
        print(f"\n{language.upper()} behavioral checks, passed / total")
        for (dimension, test), result in totals.iterrows():
            print(f"  {dimension} / {test}: {result['sum']}/{result['size']}")


def write_submission(output, template, scores, *, float_format="%.8f"):
    submission = scores.loc[:, TARGETS].reset_index()
    if not submission["id"].equals(template["id"]):
        raise ValueError("Submission IDs are out of order.")
    values = submission[TARGETS].to_numpy()
    if not np.isfinite(values).all() or not ((0 <= values) & (values <= 1)).all():
        raise ValueError("Expected finite predictions between 0 and 1.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=output.parent, delete=False, encoding="utf-8", newline="") as file:
        temporary_path = Path(file.name)
        try:
            submission.to_csv(file, index=False, float_format=float_format)
            file.close()
            temporary_path.replace(output)
        finally:
            temporary_path.unlink(missing_ok=True)
    print(f"\nWrote {len(submission):,} predictions to {output.resolve()}", flush=True)


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=root / "data")
    parser.add_argument("--external", type=Path, help="Default: <data>/external")
    parser.add_argument("--output", type=Path, help="Default: <data>/submission.csv")
    parser.add_argument("--download", action="store_true", help="Fetch missing public datasets")
    parser.add_argument("--seed", type=int, default=53)
    parser.add_argument("--max-model-weight", type=float, default=0.75,
                        help="Maximum fitted-model share when choosing the blend on EmoBank dev")
    args = parser.parse_args()
    if not 0 <= args.max_model_weight <= 1:
        parser.error("--max-model-weight must be between 0 and 1.")
    external = args.external or args.data / "external"
    output = args.output or args.data / "submission.csv"
    protected = [args.data / name for name in ["x_train_final.csv", "x_test_final.csv", "y_test_zero.csv",
                                               "x_Italia.csv", "sample_x_test.csv", "sample_x_test.xlsx"]]
    protected.extend(external / name for name in DOWNLOADS)
    if output.resolve() in {path.resolve() for path in protected}:
        parser.error("--output cannot overwrite an input dataset.")
    template = pd.read_csv(args.data / "y_test_zero.csv")
    if list(template.columns) != ["id", *TARGETS] or not template["id"].is_unique or template["id"].isna().any():
        raise ValueError("Unexpected submission template columns or non-unique IDs.")
    fetch_inputs(external, args.download)
    lexicons = read_lexicons(external / "NRC-VAD-Lexicon.zip", external / "Lexique383.tsv")
    models = train(external, lexicons, args.seed, args.max_model_weight)
    scores = predict(args.data, template, lexicons, models)
    print_behavior(scores, lexicons, models)
    write_submission(output, template, scores)


if __name__ == "__main__":
    main()
