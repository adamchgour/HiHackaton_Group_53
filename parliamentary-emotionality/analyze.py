"""Reproduce the Hi!ckathon transcript comparison using only local inputs."""

import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from openpyxl import load_workbook


ROOT = Path(__file__).resolve().parent
LANGUAGES = {"assemblee": "fr", "senat": "fr", "uk_commons": "en", "us_congress": "en", "italia": "it"}
SOURCES = tuple(LANGUAGES)
PAIRS = {"fr": ("assemblee", "senat"), "en": ("us_congress", "uk_commons"), "it": ("italia", "us_congress")}
ITALIAN_TOPICS = {"immigration": "04", "finance": "02"}
METRICS = {
    "valence": "nrc_V_mean",
    "arousal": "nrc_A_mean",
    "tail": "nrc_A_q90",
    "dominance": "nrc_D_mean",
    "arousal_spread": "nrc_A_std",
    "sentence_words": "mean_words_per_sentence",
    "sentence_spread": "std_words_per_sentence",
    "period_density": "period_density",
    "comma_density": "comma_density",
    "quotation_density": "quotation_density",
    "exclamation_density": "exclamation_density",
    "question_density": "question_density",
    "first_singular": "en_pronoun_i_density",
    "first_plural": "en_pronoun_we_density",
    "negative_after_negation": "ctx_negation_scope_negative_fraction",
    "emotional_open": "ctx_emotional_word_density_first_third",
    "emotional_close": "ctx_emotional_word_density_last_third",
    "emotional_shift": "ctx_emotional_first_last_gap",
    "emotional_run": "ctx_emotional_run_mean",
    "extremity": "nrc_V_mean_abs_neutral",
    "positive": "ctx_positive_high_arousal_fraction",
    "negative": "ctx_negative_high_arousal_fraction",
    "question": "question_present",
    "exclamation": "exclamation_present",
    "applause": "native_applause_cue",
    "negation": "ctx_negation_scope_hit_fraction",
    "intensifier": "ctx_intensifier_scope_hit_fraction",
    "confrontation": "en_confrontation_density",
    "cooperation": "en_cooperation_density",
    "address": "native_address_density",
}
EXTRA_METRICS = ("score_v2", "score_mask", "score_no_titles", "formal_address", "native_v1_a")
STRATA = ["year", "length", "coverage"]
START_YEAR, END_YEAR = 2008, 2018
MIN_WORDS, MIN_HITS = 10, 5
MIN_DISCOVERY, MIN_VALIDATION = 20, 5
SEED = 53
WORDS = re.compile(r"[^\W\d_]+", re.UNICODE)
TOPIC_WORDS = re.compile(r"[^\W_]+", re.UNICODE)
SPACE = re.compile(r"\s+")
ADDRESS = re.compile(
    r"\b(?:mr\.?|madam|madame|mister|deputy)\s+(?:speaker|president)\b"
    r"|\bspeaker\s+pro\s+tempore\b",
    re.IGNORECASE,
)
V2_MEMBER = "NRC-VAD-Lexicon-v2.1/Unigrams/unigrams-NRC-VAD-Lexicon-v2.1.txt"


def normal(text):
    return SPACE.sub(" ", unicodedata.normalize("NFKC", text).casefold()).strip()


def validation_date(day):
    """Assign dates globally, so every excerpt from a date stays in the same partition."""
    return hashlib.blake2b(f"team53-date-v1|{day}".encode(), digest_size=8).digest()[0] < 64


def topic_dictionaries(path):
    lookup = {language: defaultdict(dict) for language in ("fr", "en", "it")}
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        for sheet in workbook.worksheets:
            label = sheet.title
            for _, french, english, italian, _, ambiguous, *_ in sheet.iter_rows(min_row=3, values_only=True):
                if str(ambiguous).strip().casefold() == "oui":
                    continue
                for language, term in (("fr", french), ("en", english), ("it", italian)):
                    if not term:
                        continue
                    for form in re.split(r"\s+/\s+", term):
                        words = tuple(TOPIC_WORDS.findall(normal(form)))
                        if words:
                            lookup[language][words[0]].setdefault(words[1:], set()).add(label)
        return lookup
    finally:
        workbook.close()


def topic_label(text, lookup):
    words = TOPIC_WORDS.findall(text)
    topics = set()
    for index, word in enumerate(words):
        for rest, labels in lookup.get(word, {}).items():
            if not rest or tuple(words[index + 1:index + 1 + len(rest)]) == rest:
                topics.update(labels)
        if len(topics) > 1:
            return "Mixed"
    return next(iter(topics), "Unmatched")


def load_v2(path):
    with ZipFile(path) as archive:
        lines = archive.read(V2_MEMBER).decode("utf-8-sig").splitlines()
    if lines[0].casefold() != "term\tvalence\tarousal\tdominance":
        raise ValueError("Unexpected NRC v2.1 header")
    return {
        word: ((float(valence) + 1) / 2, (float(arousal) + 1) / 2)
        for word, valence, arousal, _ in (line.split("\t") for line in lines[1:])
    }


def load_native_lexicon(path, language):
    """Use NRC v1's translated entries to score original-language wording."""
    member = f"NRC-VAD-Lexicon/OneFilePerLanguage/{language}-NRC-VAD-Lexicon.txt"
    with ZipFile(path) as archive:
        lines = archive.read(member).decode("utf-8-sig").splitlines()
    chosen = defaultdict(list)
    for line in lines[1:]:
        cells = line.split("\t")
        if len(cells) == 5 and cells[4]:
            word = normal(cells[4])
            if WORDS.fullmatch(word):
                chosen[word].append(float(cells[2]))
    if len(chosen) < 1000 or not all(0 <= value <= 1 for items in chosen.values() for value in items):
        raise ValueError(f"Unexpected NRC {language} lexicon layout or units")
    return {word: float(np.mean(values)) for word, values in chosen.items()}


def english_score(text, vocabulary, active):
    hits = [word for word in WORDS.findall(text) if word in vocabulary]
    if not hits:
        return (np.nan,) * 4
    positive = sum(word in active for word in hits)
    title_count = sum(word in ("speaker", "president") for word in hits)
    masked = sum(1 for _ in ADDRESS.finditer(text))
    if not 0 <= masked <= title_count <= positive:
        raise ValueError("Formal-address mask removed a title outside the scoring rule")
    return (
        positive / len(hits),
        (positive - masked) / max(1, len(hits) - masked),
        (positive - title_count) / max(1, len(hits) - title_count),
        float(masked > 0),
    )


def prepare(raw, lookups, vocab, active, native):
    dates = pd.to_datetime(raw["date"], format="%Y-%m-%d", errors="coerce")
    years = dates.dt.year
    words = np.rint(np.expm1(raw["log_n_words"]))
    hits = np.rint(np.expm1(raw["nrc_hit_count_log"]))
    keep = years.between(START_YEAR, END_YEAR) & (words >= MIN_WORDS) & (hits >= MIN_HITS)
    frame = raw.loc[keep, ["id", "date", "source", *METRICS.values()]].rename(
        columns={feature: metric for metric, feature in METRICS.items()}
    ).copy()
    frame["year"] = years.loc[keep].astype(int)
    frame["month"] = dates.loc[keep].dt.to_period("M").astype(str)
    frame["length"] = np.digitize(words.loc[keep], [20, 40, 80, 160, 320])
    frame["coverage"] = np.digitize(raw.loc[keep, "nrc_word_coverage"], [.5, .8], right=True)
    day_types = {day: validation_date(day) for day in frame["date"].unique()}
    frame["phase"] = np.where(frame["date"].map(day_types), "validation", "discovery")
    frame["n"] = 1

    text = raw.loc[keep, "clean_text"].fillna("").map(normal)
    frame["text_key"] = pd.util.hash_pandas_object(text, index=False).to_numpy()
    languages = frame["source"].map(LANGUAGES)
    is_english = languages.eq("en")
    frame.loc[languages.eq("it"), ["applause", "address"]] = np.nan
    frame["topic"] = [
        topic_label(line, lookups[language]) for line, language in zip(text, languages)
    ]
    for name in EXTRA_METRICS:
        frame[name] = np.nan
    reconstructed = [english_score(line, vocab, active) for line in text.loc[is_english]]
    if reconstructed:
        frame.loc[is_english, list(EXTRA_METRICS[:4])] = np.asarray(reconstructed)
    for language, lexicon in native.items():
        selected = languages.eq(language)
        scores = []
        for line in text.loc[selected]:
            found = [lexicon[word] for word in WORDS.findall(line) if word in lexicon]
            scores.append(float(np.mean(found)) if len(found) >= MIN_HITS else np.nan)
        frame.loc[selected, "native_v1_a"] = scores
    return frame


def scan(data):
    external = data / "external"
    lookup = topic_dictionaries(data / "dictionnaire_thematiques_parlement.xlsx")
    vocab = load_v2(external / "NRC-VAD-Lexicon-v2.1.zip")
    active = {term for term, (valence, arousal) in vocab.items() if valence > .6 and arousal > .6}
    assert {"speaker", "president"} <= active
    v1_path = external / "NRC-VAD-Lexicon.zip"
    native = {
        key: load_native_lexicon(v1_path, language)
        for key, language in (("fr", "French"), ("it", "Italian"))
    } if v1_path.exists() else {}
    wanted = ["id", "date", "source", "clean_text", "log_n_words", "nrc_hit_count_log",
              "nrc_word_coverage", *METRICS.values()]
    audit, pieces = {}, []
    files = {"train": "x_train_final.csv", "test": "x_test_final.csv", "italy": "x_Italia.csv"}
    for split, name in files.items():
        counts = Counter()
        bad_dates = Counter()
        dates_by_source = defaultdict(set)
        totals = defaultdict(Counter)
        cols = [column for column in wanted if column not in ("source", "id")] if split == "italy" else wanted
        for raw in pd.read_csv(data / name, usecols=cols, chunksize=25_000):
            if split == "italy":
                raw = raw.assign(source="italia", id=-1 - raw.index)
                totals["italia"]["italian_applause_word"] += int(
                    raw["clean_text"].str.contains(r"\bapplausi\b", case=False, na=False).sum()
                )
                totals["italia"]["supplied_applause_flag"] += int(raw["native_applause_cue"].eq(1).sum())
            parsed = pd.to_datetime(raw["date"], format="%Y-%m-%d", errors="coerce")
            counts.update(raw["source"])
            bad_dates.update(raw.loc[parsed.isna(), "source"])
            for source, rows in raw.groupby("source", sort=False):
                dates_by_source[source].update(parsed.loc[rows.index].dropna().dt.date.astype(str))
                for field in ("nrc_V_mean", "nrc_A_mean", "nrc_A_q90", "nrc_word_coverage"):
                    totals[source][field] += float(rows[field].sum())
                totals[source]["zero_hits"] += int((rows["nrc_hit_count_log"] == 0).sum())
            pieces.append(prepare(raw, lookup, vocab, active, native))
        audit[split] = {
            source: {
                "n": counts[source],
                "invalid_dates": bad_dates[source],
                "first_date": min(dates_by_source[source]),
                "last_date": max(dates_by_source[source]),
                "sitting_dates": len(dates_by_source[source]),
                **({"applause_mentions": totals[source]["italian_applause_word"]} if split == "italy" else {}),
                **{name: value / counts[source] for name, value in totals[source].items()
                   if name != "italian_applause_word"},
            }
            for source in SOURCES if counts[source]
        }
        print(f"Scanned {split}: {sum(counts.values()):,} excerpts", flush=True)
    frame = pd.concat(pieces, ignore_index=True)
    assert frame["id"].is_unique
    assert not (set(frame.loc[frame.phase == "discovery", "date"]) &
                set(frame.loc[frame.phase == "validation", "date"]))
    return frame, audit


def select_common_support(frame, sources=SOURCES, strata=STRATA):
    count = frame.groupby(strata + ["source", "phase"]).size().unstack(["source", "phase"]).fillna(0)
    columns = pd.MultiIndex.from_product([sources, ("discovery", "validation")])
    count = count.reindex(columns=columns, fill_value=0)
    keep = ((count.xs("discovery", axis=1, level=1) >= MIN_DISCOVERY).all(axis=1) &
            (count.xs("validation", axis=1, level=1) >= MIN_VALIDATION).all(axis=1))
    discovery = count.loc[keep].xs("discovery", axis=1, level=1)
    if discovery.empty:
        raise ValueError("No common-support cell meets the sample thresholds")
    weights = discovery.div(discovery.sum()).mean(axis=1)
    mask = pd.MultiIndex.from_frame(frame[strata]).isin(weights.index)
    return frame.loc[mask].copy(), weights


def point_interval(value, draws):
    low, high = np.nanquantile(draws, [.025, .975])
    return {"value": float(value), "low": float(low), "high": float(high)}


def standardized(frame, weights, draws, sources=SOURCES, pairs=PAIRS, strata=STRATA, outcomes=None):
    metrics = [name for name in (outcomes or (*METRICS, *EXTRA_METRICS)) if frame[name].notna().any()]
    idx = ["month", "source", *strata]
    grouped = frame.groupby(idx, sort=True)[metrics].agg(["sum", "count"]).unstack(["source", *strata])
    columns = pd.MultiIndex.from_tuples([
        (metric, stat, source, *cell)
        for stat in ("sum", "count")
        for source in sources
        for metric in metrics
        for cell in weights.index
    ])
    values = grouped.reindex(columns=columns).fillna(0).to_numpy()
    matrices = np.random.default_rng(SEED).exponential(size=(draws, len(values))) @ values
    samples = np.vstack([values.sum(axis=0), matrices]).reshape(
        draws + 1, 2, len(sources), len(metrics), len(weights)
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        by_cell = samples[:, 0] / samples[:, 1]
    observed = np.isfinite(by_cell)
    weighted = weights.to_numpy()[None, None, None, :] * observed
    with np.errstate(divide="ignore", invalid="ignore"):
        scores = (np.nan_to_num(by_cell, nan=0.) * weighted).sum(axis=3) / weighted.sum(axis=3)
    estimates = {}
    for order, source in enumerate(sources):
        estimates[source] = {
            metric: point_interval(scores[0, order, i], scores[1:, order, i])
            for i, metric in enumerate(metrics) if np.isfinite(scores[0, order, i])
        }
    contrasts = {}
    for pair, (first, second) in pairs.items():
        delta = scores[:, sources.index(first), :] - scores[:, sources.index(second), :]
        contrasts[pair] = {
            metric: point_interval(delta[0, i], delta[1:, i])
            for i, metric in enumerate(metrics) if np.isfinite(delta[0, i])
        }
    return estimates, contrasts


def point_sensitivity(frame, weights):
    outcomes = ["valence", "arousal", "tail", "dominance", "emotional_shift", "emotional_run",
                "positive", "negative", "score_v2", "score_mask", "score_no_titles", "native_v1_a"]

    def contrast(rows):
        averages = rows.groupby(STRATA + ["source"])[outcomes].mean().unstack("source")
        weights_here = weights.reindex(averages.index)
        denom = averages.notna().mul(weights_here, axis=0).sum()
        by_source = averages.mul(weights_here, axis=0).sum() / denom
        return {
            pair: {
                metric: float(by_source[metric, a] - by_source[metric, b])
                for metric in outcomes if pd.notna(by_source[metric, a] - by_source[metric, b])
            }
            for pair, (a, b) in PAIRS.items()
        }

    dedup = frame.drop_duplicates(subset=["source", "date", "text_key"])
    per_day = frame.groupby(["source", "date", *STRATA], as_index=False)[outcomes].mean()
    return {
        "deduplicated": contrast(dedup),
        "equal_sittings_within_stratum": contrast(per_day),
        "deduplicated_n": len(dedup),
    }


def question_context(frame):
    outcomes = ("valence", "arousal", "positive", "negative")
    result = {}
    for phase, rows in frame.groupby("phase"):
        result[phase] = {}
        for source, sample in rows.groupby("source"):
            counts = sample.groupby(STRATA + ["question"]).size().unstack("question").fillna(0)
            if not {0, 1} <= set(counts):
                continue
            counts = counts.loc[(counts[[0, 1]] >= 5).all(axis=1), [0, 1]]
            w = counts.div(counts.sum()).mean(axis=1)
            y = sample.groupby(STRATA + ["question"])[list(outcomes)].mean().unstack("question")
            deltas = {
                name: float(((y[name][1] - y[name][0]).reindex(w.index) * w).sum())
                for name in outcomes
            }
            result[phase][source] = {"marked": int(counts[1].sum()), "unmarked": int(counts[0].sum()), **deltas}
    return result


def topic_decomposition(frame):
    """Decompose each support-restricted pair gap into mix and within-label terms."""
    outcomes = ["valence", "arousal", "tail", "positive", "negative", "question"]
    rows = frame.assign(period=(frame["year"] - START_YEAR) // 4,
                        broad_length=frame["length"] // 2)
    base = ["period", "broad_length", "coverage"]
    out = {}
    for pair in ("fr", "en"):
        a, b = PAIRS[pair]
        group = rows.loc[rows.source.isin([a, b])].groupby(base + ["topic", "source"])
        n = group.size().unstack("source").reindex(columns=[a, b]).dropna()
        n = n.loc[(n >= 20).all(axis=1)]
        y = group[outcomes].mean().unstack("source").reindex(n.index)
        counts = n.groupby(level=base).sum()
        weights = counts.div(counts.sum()).mean(axis=1)
        topic_share = n / counts.reindex(n.index.droplevel("topic")).set_axis(n.index)
        pair_result = {"n": {key: int(value) for key, value in n.sum().items()}}
        for outcome in outcomes:
            p, q = topic_share[a], topic_share[b]
            mu_a, mu_b = y[outcome][a], y[outcome][b]
            mix = float((((p - q) * (mu_a + mu_b) / 2).groupby(level=base).sum() * weights).sum())
            within = float((((p + q) * (mu_a - mu_b) / 2).groupby(level=base).sum() * weights).sum())
            pair_result[outcome] = {"mix": mix, "within": within, "total": mix + within}
        out[pair] = pair_result
    return out


def italian_topic_contrast(frame, draws):
    """Compare two themes inside Italy using original-language dictionary matches."""
    italy = frame.loc[frame.source.eq("italia")].copy()
    topic_groups = {prefix: key for key, prefix in ITALIAN_TOPICS.items()}
    italy["source"] = italy["topic"].str[:2].map(topic_groups)
    italy = italy.dropna(subset=["source"])
    italy["period"] = (italy["year"] - START_YEAR) // 4
    italy["broad_length"] = italy["length"] // 2
    strata = ["period", "broad_length", "coverage"]
    sources = tuple(ITALIAN_TOPICS)
    rows, weights = select_common_support(italy, sources, strata)
    result = {}
    for phase in ("discovery", "validation", "all"):
        subset = rows if phase == "all" else rows.loc[rows.phase.eq(phase)]
        estimates, contrasts = standardized(
            subset, weights, draws, sources, {"immigration_minus_finance": sources}, strata,
            ("valence", "arousal", "tail", "dominance", "emotional_shift", "emotional_run",
             "positive", "negative", "native_v1_a"),
        )
        result[phase] = {
            "n": {key: int(value) for key, value in subset.groupby("source").size().items()},
            "estimates": estimates,
            "contrast": contrasts["immigration_minus_finance"],
        }
    return {"cells": len(weights), "phases": result}


def run(data, output, draws):
    eligible, audit = scan(data)
    frame, weights = select_common_support(eligible)
    phases = {"discovery": frame.loc[frame.phase == "discovery"],
              "validation": frame.loc[frame.phase == "validation"], "all": frame}
    estimates, contrasts, n, dates = {}, {}, {}, {}
    for phase, subset in phases.items():
        estimates[phase], contrasts[phase] = standardized(subset, weights, draws)
        n[phase] = {key: int(value) for key, value in subset.groupby("source").size().items()}
        dates[phase] = int(subset.date.nunique())
    result = {
        "version": 2,
        "design": {
            "start_year": START_YEAR, "end_year": END_YEAR,
            "min_words": MIN_WORDS, "min_hits": MIN_HITS, "common_cells": len(weights),
            "min_discovery_per_source": MIN_DISCOVERY, "min_validation_per_source": MIN_VALIDATION,
            "bootstrap_draws": draws, "bootstrap_unit": "calendar month",
            "discovery_weights": "mean of source-normalized discovery cell frequencies",
            "sitting_split": "BLAKE2b date hash, first byte < 64 assigns validation",
        },
        "audit": audit,
        "eligible": {key: int(value) for key, value in eligible.groupby("source").size().items()},
        "eligible_means": eligible.groupby("source")[["valence", "arousal", "tail"]].mean().to_dict("index"),
        "n": n,
        "dates": dates,
        "estimates": estimates,
        "contrasts": contrasts,
        "sensitivity": point_sensitivity(frame, weights),
        "questions": question_context(frame),
        "topics": topic_decomposition(frame),
        "italian_topics": italian_topic_contrast(frame, draws),
        "unmatched_topics": {key: float(value) for key, value in
                             frame.assign(unmatched=frame.topic == "Unmatched").groupby("source").unmatched.mean().items()},
        "native_v1_coverage": {key: float(value) for key, value in
                               frame.assign(scored=frame.native_v1_a.notna()).groupby("source").scored.mean().items()},
    }
    output.mkdir(exist_ok=True, parents=True)
    (output / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for key in ("estimates", "contrasts"):
        records = [
            {"phase": phase, "group": group, "metric": metric, **stats}
            for phase, groups in result[key].items()
            for group, scores in groups.items()
            for metric, stats in scores.items()
        ]
        pd.DataFrame(records).to_csv(output / f"{key}.csv", index=False)
    weights.rename("reference_weight").to_csv(output / "strata.csv")
    print(f"Standardized {len(frame):,} excerpts across {len(weights)} common cells", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT.parent / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "output" / "results")
    parser.add_argument("--draws", type=int, default=1_200)
    args = parser.parse_args()
    if args.draws < 100:
        parser.error("--draws must be at least 100")
    run(args.data, args.output, args.draws)
