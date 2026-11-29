"""Compare label-free emotion scorers with behavioral tests and corpus diagnostics."""

import argparse
from collections import Counter
from pathlib import Path
import re

import numpy as np
import pandas as pd


SOURCES = {
    "assemblee": "fr", "senat": "fr", "uk_commons": "en", "us_congress": "en",
}
DIMENSIONS = ["valence", "arousal"]
NRC_COLUMNS = ["nrc_V_mean", "nrc_A_mean"]
WORDS = re.compile(r"[^\W\d_]+", re.UNICODE)
SENTENCES = re.compile(r"(?<=[.!?])\s+|\n+")
SEEDS = {
    "en": [
        ("good excellent welcome pleased grateful success", "bad terrible condemn disappointed regret failure"),
        ("urgent crisis outrage excitement alarm immediate", "calm quiet routine peaceful relaxed ordinary"),
    ],
    "fr": [
        ("bon excellent favorable heureux remercie succès", "mauvais terrible condamner déçu regret échec"),
        ("urgence crise colère enthousiasme alarme immédiat", "calme silence routine paisible tranquille ordinaire"),
    ],
}
ALTERNATE_SEEDS = {
    "en": [
        ("wonderful praise applaud delighted benefit improvement", "awful disgrace sadness unacceptable damage harm"),
        ("furious excited emergency panic shock desperate", "serene gentle normal stable regular administrative"),
    ],
    "fr": [
        ("formidable louange applaudir ravi avantage amélioration", "horrible honte tristesse inacceptable dommage préjudice"),
        ("furieux excitation catastrophe panique choc désespéré", "serein doux normal stable régulier administratif"),
    ],
}
NEGATORS = {
    "en": {"not", "never", "no"},
    "fr": {"pas", "jamais", "guère", "nullement"},
}
ANCHORS = {
    "en": [
        (["We welcome this progress.", "I am delighted by the outcome."],
         ["We deplore this setback.", "I am deeply disappointed by the outcome."]),
        (["The situation is critical. We must act immediately!", "This is wonderful news! What an achievement!"],
         ["I have some reservations about the outcome.", "I am quietly content with the outcome."]),
    ],
    "fr": [
        (["Nous saluons ce progrès.", "Je me réjouis de ce résultat."],
         ["Nous déplorons ce recul.", "Ce résultat me déçoit profondément."]),
        (["La situation est critique. Agissons immédiatement !", "Quelle merveilleuse nouvelle ! Quel exploit !"],
         ["J’ai quelques réserves concernant ce résultat.", "Ce résultat me satisfait dans l’ensemble."]),
    ],
}
TEMPLATES = {
    "en": {
        "topics": ["the proposed amendment", "the budget", "the housing plan", "the transport proposal",
                   "the education bill", "the committee report", "the reform", "the new procedure"],
        "valence": [("I object to {}.", "I approve of {}."),
                    ("We reject {}.", "We endorse {}.")],
        "negation": [("I do not support {}.", "I support {}."),
                     ("I am not satisfied with {}.", "I am satisfied with {}.")],
        "arousal_negative": [("I have reservations about {}.", "I am incensed about {}. We must intervene now!"),
                             ("I disagree with {}.", "I am appalled by {}. This cannot go on!")],
        "arousal_positive": [("I am satisfied with {}.", "I am thrilled about {}. What a triumph!"),
                             ("I am content with {}.", "I am overjoyed about {}. This is magnificent!")],
        "header": "The member: ",
    },
    "fr": {
        "topics": ["cet amendement", "le budget", "le projet de logement", "la proposition sur les transports",
                   "le texte sur l’éducation", "le rapport du comité", "la réforme", "la nouvelle procédure"],
        "valence": [("Je m’oppose à {}.", "J’approuve {}."),
                    ("Nous rejetons {}.", "Nous soutenons {}.")],
        "negation": [("Je ne soutiens pas {}.", "Je soutiens {}."),
                     ("Je ne suis pas satisfait par {}.", "Je suis satisfait par {}.")],
        "arousal_negative": [("J’ai des réserves sur {}.", "Je suis indigné par {}. Il faut intervenir sans délai !"),
                             ("Je suis en désaccord avec {}.", "Je suis révolté par {}. Cela suffit !")],
        "arousal_positive": [("Je suis satisfait par {}.", "Je suis transporté de joie par {}. Quel triomphe !"),
                             ("Je suis content de {}.", "Je suis fou de joie grâce à {}. C’est magnifique !")],
        "header": "Un membre : ",
    },
}


def tokens(text):
    return WORDS.findall(text.casefold())


def read_sample(path, per_source, columns, seed):
    """Keep rows with the smallest random keys within each source."""
    rng = np.random.default_rng(seed)
    samples = {}
    for chunk in pd.read_csv(path, usecols=columns, chunksize=50_000):
        chunk = chunk.dropna(subset=["clean_text"]).assign(key=lambda df: rng.random(len(df)))
        for source, rows in chunk.groupby("source", sort=False):
            if source in SOURCES:
                candidates = rows if source not in samples else pd.concat([samples[source], rows])
                samples[source] = candidates.nsmallest(per_source, "key")
    if set(samples) != set(SOURCES):
        raise ValueError(f"{path} must contain all four sources. Found {sorted(samples)}")
    result = pd.concat(samples.values(), ignore_index=True).drop(columns="key")
    return result.assign(language=result["source"].map(SOURCES))


def fit_embeddings(texts, seed_lists, vocabulary_size):
    """Fit explicit positive-PMI word vectors with a five-token context window."""
    documents = [tokens(text) for text in texts]
    counts = Counter(word for doc in documents for word in doc)
    seeds = {word for groups in seed_lists for poles in groups for pole in poles for word in tokens(pole)}
    present_seeds = sorted(word for word in seeds if counts[word] >= 3)
    vocabulary = dict.fromkeys(present_seeds + [word for word, _ in counts.most_common(vocabulary_size)])
    index = {word: i for i, word in enumerate(vocabulary)}
    size = len(index)
    # Sentinel tokens keep neighboring documents from sharing context.
    words = np.asarray([index.get(word, -1) for doc in documents for word in [*doc, *[""] * 5]],
                       dtype=np.int32)
    cooccurrences = np.zeros((size, size), dtype=np.float32)
    for offset in range(1, 6):
        left, right = words[:-offset], words[offset:]
        valid = (left >= 0) & (right >= 0)
        np.add.at(cooccurrences, (left[valid], right[valid]), 1)
        np.add.at(cooccurrences, (right[valid], left[valid]), 1)
    marginals = cooccurrences.sum(axis=1)
    expected = np.outer(marginals, marginals) / max(marginals.sum(), 1)
    populated = cooccurrences > 0
    cooccurrences[populated] = np.maximum(np.log(cooccurrences[populated] / expected[populated]), 0)
    norms = np.linalg.norm(cooccurrences, axis=1, keepdims=True)
    cooccurrences /= np.maximum(norms, 1e-8)
    return index, cooccurrences


def make_axes(index, vectors, seeds):
    axes = []
    for high, low in seeds:
        poles = [[index[word] for word in tokens(pole) if word in index] for pole in (high, low)]
        if min(map(len, poles)) < 2:
            raise ValueError("Too few seed words in the corpus. Increase --fit-per-source.")
        axes.append(vectors[poles[0]].mean(axis=0) - vectors[poles[1]].mean(axis=0))
    return np.stack(axes, axis=1)


def word_scores(texts, index, scores):
    results = []
    for text in texts:
        ids = [index[word] for word in tokens(text) if word in index]
        results.append(scores[ids].mean(axis=0) if ids else [np.nan, np.nan])
    return np.asarray(results)


def chunks(text, sentences_per_chunk):
    sentences = SENTENCES.split(text)
    return [" ".join(sentences[start:start + sentences_per_chunk])
            for start in range(0, len(sentences), sentences_per_chunk)]


def contextual_scores(texts, index, vectors, axes, language, sentences_per_chunk):
    """Pool in-domain vectors by chunk and adjust local valence around negation."""
    projections = vectors @ axes
    results = []
    for text in texts:
        total = np.zeros(2)
        weight = 0
        for chunk in chunks(text, sentences_per_chunk):
            words = tokens(chunk)
            ids = [index[word] for word in words if word in index]
            if not ids:
                continue
            norm = np.linalg.norm(vectors[ids].mean(axis=0))
            if norm <= 1e-8:
                continue
            chunk_score = projections[ids].mean(axis=0)
            # English negation normally precedes the affected word. French "pas"
            # often follows the auxiliary, so inspect both sides.
            negated = set()
            for sentence in SENTENCES.split(chunk):
                terms = tokens(sentence)
                for position, term in enumerate(terms):
                    if term in NEGATORS[language]:
                        start = max(0, position - 2) if language == "fr" else position + 1
                        negated.update((offset, word) for offset, word in enumerate(terms[start:position + 4], start)
                                       if word in index and word not in NEGATORS[language])
                chunk_score[0] -= 2 * sum(projections[index[word], 0] for _, word in negated) / len(ids)
                negated.clear()
            total += len(words) * chunk_score / norm
            weight += len(words)
        results.append(total / weight if weight else [np.nan, np.nan])
    return np.asarray(results)


def load_lexicon(path):
    lexicon = {}
    with Path(path).open(encoding="utf-8-sig") as file:
        for line in file:
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) == 4 and fields[1].casefold() not in {"valence", "v"}:
                try:
                    lexicon[fields[0].casefold()] = [float(fields[1]), float(fields[2])]
                except ValueError as error:
                    raise ValueError(f"Invalid word scores in {path}: {line.rstrip()}") from error
    if not lexicon:
        raise ValueError(f"No term, valence, arousal, dominance rows found in {path}")
    return dict(zip(lexicon, range(len(lexicon)))), np.asarray(list(lexicon.values()))


def model_scores(model, texts, language, sentences_per_chunk):
    """Score chunks with a frozen Sentence Transformers encoder and matched anchors."""
    poles = [pole for pair in ANCHORS[language] for pole in pair]
    anchors = model.encode([anchor for pole in poles for anchor in pole], normalize_embeddings=True)
    offsets = np.cumsum([0] + [len(pole) for pole in poles])
    means = [anchors[start:end].mean(axis=0) for start, end in zip(offsets, offsets[1:])]
    axes = np.stack([means[0] - means[1], means[2] - means[3]], axis=1)
    results = []
    for start in range(0, len(texts), 128):
        parts = [[part for part in chunks(text, sentences_per_chunk) if tokens(part)]
                 for text in texts[start:start + 128]]
        flat = [part for group in parts for part in group]
        scores = model.encode(flat, normalize_embeddings=True, show_progress_bar=False) @ axes if flat else []
        offset = 0
        for group in parts:
            end = offset + len(group)
            results.append(np.average(scores[offset:end], axis=0, weights=[len(tokens(part)) for part in group])
                           if group else [np.nan, np.nan])
            offset = end
    return np.asarray(results)


def behavioral_pairs(language):
    config = TEMPLATES[language]
    pairs = []
    for family in ("valence", "negation", "arousal_negative", "arousal_positive"):
        dimension = "arousal" if family.startswith("arousal") else "valence"
        for topic in config["topics"]:
            for low, high in config[family]:
                pairs.append((family, dimension, low.format(topic), high.format(topic)))
    for topic in config["topics"]:
        example = config["valence"][0][1].format(topic)
        for dimension in DIMENSIONS:
            pairs.append(("speaker_header", dimension, example, config["header"] + example))
            pairs.append(("whitespace", dimension, example, example.replace(" ", "  ")))
    return pd.DataFrame(pairs, columns=["test", "dimension", "before", "after"])


def evaluate_pairs(pairs, before, after, heldout):
    result = pairs.copy()
    axes = result["dimension"].map({"valence": 0, "arousal": 1}).to_numpy()
    rows = np.arange(len(result))
    result["before_score"] = before[rows, axes]
    result["after_score"] = after[rows, axes]
    scale = np.nanstd(heldout, axis=0)[axes]
    result["change_in_heldout_sd"] = (result["after_score"] - result["before_score"]) / np.where(
        scale > 1e-8, scale, np.nan)
    effect = result["change_in_heldout_sd"]
    invariant = result["test"].isin(["speaker_header", "whitespace"])
    result["scored"] = effect.notna()
    result["pass"] = np.where(invariant, effect.abs() <= 0.1, effect >= 0.1)
    return result


def rank_correlation(first, second):
    matched = pd.DataFrame({"first": first, "second": second}).dropna()
    if len(matched) < 2 or matched.nunique().min() < 2:
        return np.nan
    return matched.rank().corr().iloc[0, 1]


def diagnostic_rows(frame, name, scores, seed_variant=None, chunk_variant=None):
    rows = []
    for source, group in frame.groupby("source"):
        positions = group.index.to_numpy()
        for axis, dimension in enumerate(DIMENSIONS):
            values = scores[positions, axis]
            rows.append({
                "method": name, "source": source, "dimension": dimension,
                "rows": len(values), "scored_rows": int(np.isfinite(values).sum()),
                "mean": pd.Series(values).mean(), "sd": pd.Series(values).std(),
                "word_count_spearman": rank_correlation(values, group["word_count"].to_numpy()),
                "exclamation_spearman": rank_correlation(values, group["exclamations"].to_numpy()),
                "alternate_seeds_spearman": rank_correlation(values, seed_variant[positions, axis])
                if seed_variant is not None else np.nan,
                "three_vs_one_sentence_spearman": rank_correlation(values, chunk_variant[positions, axis])
                if chunk_variant is not None else np.nan,
            })
    return rows


def run(args):
    cols = ["id", "source", "clean_text", *NRC_COLUMNS, "nrc_word_coverage"]
    print("Sampling train and test CSVs...", flush=True)
    training = read_sample(args.data / "x_train_final.csv", args.fit_per_source, cols[:3], args.seed)
    heldout = read_sample(args.data / "x_test_final.csv", args.eval_per_source, cols, args.seed + 1)
    if set(training["id"]) & set(heldout["id"]):
        raise ValueError("Sampled training and held-out IDs overlap.")
    heldout["word_count"] = heldout["clean_text"].map(lambda text: len(tokens(text)))
    heldout["exclamations"] = heldout["clean_text"].str.count("!")
    diagnostics = diagnostic_rows(heldout, "provided_nrc", heldout[NRC_COLUMNS].to_numpy())
    predictions = [heldout[["id", "source", "language", "word_count", "exclamations", *NRC_COLUMNS,
                            "nrc_word_coverage"]]]
    pair_results = []
    model = None
    if args.encoder:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(str(args.encoder.resolve()), local_files_only=True)

    for language in ("en", "fr"):
        print(f"Fitting {language} embeddings and running tests...", flush=True)
        evaluation = heldout.loc[heldout["language"].eq(language)].reset_index(drop=True)
        index, vectors = fit_embeddings(training.loc[training["language"].eq(language), "clean_text"],
                                        [SEEDS[language], ALTERNATE_SEEDS[language]], args.vocabulary)
        axis = make_axes(index, vectors, SEEDS[language])
        alternative = make_axes(index, vectors, ALTERNATE_SEEDS[language])
        lexicon = args.nrc_en if language == "en" else args.nrc_fr
        pairs = behavioral_pairs(language)
        natural_text = evaluation["clean_text"].tolist()

        def lexical(texts, direction=axis):
            return word_scores(texts, index, vectors @ direction)

        def contextual(texts, direction=axis, n_sentences=3):
            return contextual_scores(texts, index, vectors, direction, language, n_sentences)

        scorers = {
            "parliament_ppmi": (lexical, lexical(natural_text, alternative), None),
            "chunked_ppmi": (contextual, contextual(natural_text, alternative),
                             contextual(natural_text, n_sentences=1)),
        }
        if lexicon:
            terms, ratings = load_lexicon(lexicon)
            scorers["local_nrc"] = (lambda texts: word_scores(texts, terms, ratings), None, None)
        if model is not None:
            def encoder(texts):
                return model_scores(model, texts, language, 3)
            scorers["frozen_encoder"] = (encoder, None, model_scores(model, natural_text, language, 1))

        for name, (score, seed_variant, chunk_variant) in scorers.items():
            scores = score(natural_text)
            diagnostics.extend(diagnostic_rows(evaluation, name, scores, seed_variant, chunk_variant))
            for axis_number, dimension in enumerate(DIMENSIONS):
                predictions.append(pd.DataFrame(
                    {f"{name}_{dimension}": scores[:, axis_number]},
                    index=heldout.index[heldout["language"].eq(language)]))
            scored_pairs = evaluate_pairs(pairs, score(pairs["before"].tolist()), score(pairs["after"].tolist()),
                                          scores)
            pair_results.append(scored_pairs.assign(method=name, language=language))

    behavior = pd.concat(pair_results, ignore_index=True)
    behavior["passed"] = behavior["pass"] & behavior["scored"]
    summary = behavior.groupby(["method", "language", "test", "dimension"], as_index=False).agg(
        pairs=("test", "size"), scored=("scored", "sum"), passed=("passed", "sum"),
        median_change_sd=("change_in_heldout_sd", "median"),
    )
    summary["pass_rate_all_pairs"] = summary["passed"] / summary["pairs"]
    args.output.mkdir(parents=True, exist_ok=True)
    behavior.to_csv(args.output / "behavior_pairs.csv", index=False)
    summary.to_csv(args.output / "behavior_summary.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(args.output / "corpus_diagnostics.csv", index=False)
    # Combine the two language slices of each model into a single score column.
    scores = predictions[0].copy()
    for piece in predictions[1:]:
        column = piece.columns[0]
        scores.loc[piece.index, column] = piece[column]
    scores.to_csv(args.output / "heldout_scores.csv", index=False)
    print(summary.groupby(["method", "language", "dimension"])[["passed", "pairs"]].sum().to_string())
    print(f"Reports saved in {args.output.resolve()}")


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=root / "data")
    parser.add_argument("--output", type=Path, default=root / "data" / "emotion_benchmark")
    parser.add_argument("--fit-per-source", type=int, default=15_000)
    parser.add_argument("--eval-per-source", type=int, default=500)
    parser.add_argument("--vocabulary", type=int, default=3_000)
    parser.add_argument("--seed", type=int, default=53)
    parser.add_argument("--nrc-en", type=Path, help="Optional English NRC four-column VAD TSV")
    parser.add_argument("--nrc-fr", type=Path, help="Optional French NRC four-column VAD TSV")
    parser.add_argument("--encoder", type=Path, help="Optional local multilingual Sentence Transformers model")
    args = parser.parse_args()
    if min(args.fit_per_source, args.eval_per_source, args.vocabulary) <= 0:
        parser.error("Sample sizes and vocabulary size must be positive.")
    run(args)


if __name__ == "__main__":
    main()
