"""Link Hi!ckathon Commons excerpts to 2018 official Hansard question sections."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
import html
import json
from pathlib import Path
import re
import unicodedata
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

API = "https://hansard-api.parliament.uk"
ORAL = "Oral Answers to Questions"
DEPARTMENTAL = "Departmental questions"
PRIME = "PMQs"
OTHER = "Other floor business"
WORDS = re.compile(r"[^\W_]+")
CHAIR = re.compile(r"^(?:(?:mr|madam) )?(?:deputy )?speaker\b", re.I)
MEASURES = [
    "nrc_V_mean", "nrc_A_mean", "nrc_A_q90",
    "ctx_positive_high_arousal_fraction", "ctx_negative_high_arousal_fraction", "question_present",
]
CONTROLS = ["log_n_words", "nrc_word_coverage"]
KEYS = ["split", "id", "date"]
COLUMNS = ["id", "date", "source", "nrc_hit_count_log", *CONTROLS, *MEASURES]
SPLITS = ("train", "test")


def request(route, **query):
    url = API + route + ("?" + urlencode(query) if query else "")
    req = Request(url, headers={"User-Agent": "HiHackathon Group 53 public research"})
    with urlopen(req, timeout=15) as response:
        return json.load(response)


def download(cache):
    """Cache publicly available Commons Chamber JSON locally."""
    cache.mkdir(parents=True, exist_ok=True)

    def fetch(day):
        path = cache / f"{day}.json"
        if path.is_file():
            return
        tree = request(
            "/overview/sectiontrees.json", date=day, house="Commons",
            section="Debate", groupByOwner="false",
        )
        items = [item for section in tree for item in section["SectionTreeItems"]]
        if not any(item["Title"] == ORAL for item in items):
            return
        root = next(item for item in items if item["ParentId"] is None and item["Title"] == "Commons Chamber")
        response = request(f"/debates/debate/{root['ExternalId']}.json")
        if not response or not response.get("ChildDebates"):
            raise ValueError(f"Bad response for {day}")
        path.write_text(json.dumps(response, ensure_ascii=False), encoding="utf-8")

    dates = [date(2018, 1, 3) + timedelta(weeks=index) for index in range(52)]
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(fetch, dates))


def tokens(text):
    return tuple(WORDS.findall(unicodedata.normalize("NFKC", text).casefold()))


def contributions(node, labels=()):
    labels += (node["Overview"]["Title"],)
    if ORAL in labels and len(labels) > labels.index(ORAL) + 1:
        department = labels[labels.index(ORAL) + 1]
        format_name = PRIME if department == "Prime Minister" else DEPARTMENTAL
    else:
        department, format_name = "", OTHER
    for item in node["Items"]:
        if item["ItemType"] == "Contribution" and item["MemberId"] and item["Value"]:
            yield {
                "department": department, "format": format_name,
                "contribution_id": item["ItemId"], "contribution_external_id": item["ExternalId"],
                "chair": bool(CHAIR.match(item.get("AttributedTo") or "")),
                "tokens": tokens(html.unescape(re.sub(r"<[^>]+>", " ", item["Value"]))),
            }
    for child in node["ChildDebates"]:
        yield from contributions(child, labels)


def build_index(path):
    response = json.loads(path.read_text(encoding="utf-8"))
    turns = list(contributions(response))
    index = defaultdict(list)
    for turn in turns:
        words = turn.pop("tokens")
        turn["text"] = " " + " ".join(words) + " "
        turn["hansard_root_id"] = response["Overview"]["ExtId"]
        for start in range(len(words) - 7):
            index[words[start:start + 8]].append(turn)
    return index


def match(text, index):
    words = tokens(text)
    if len(words) < 10:
        return None, "fewer than 10 normalized words"
    query = " " + " ".join(words) + " "
    hits = {turn["contribution_id"]: turn for turn in index.get(words[:8], ()) if query in turn["text"]}
    if len(hits) != 1:
        return None, "ambiguous" if hits else "unmatched"
    turn = next(iter(hits.values()))
    return {key: value for key, value in turn.items() if key != "text"}, "unique"


def source_rows(data, dates, include_text=False):
    cols = [*COLUMNS, "clean_text"] if include_text else COLUMNS
    for split in SPLITS:
        for df in pd.read_csv(data / f"x_{split}_final.csv", usecols=cols, chunksize=25_000):
            yield df.loc[df.source.eq("uk_commons") & df.date.isin(dates)].assign(split=split)


def find_matches(data, cache):
    lookup = {p.stem: build_index(p) for p in sorted(cache.glob("2018-*.json"))}
    if not lookup:
        raise ValueError(f"No Hansard JSON files found at {cache}")
    rows, statuses = [], []
    for df in source_rows(data, lookup, include_text=True):
        for excerpt in df.to_dict("records"):
            found, status = match(excerpt.pop("clean_text"), lookup[excerpt["date"]])
            statuses.append({key: excerpt[key] for key in KEYS} | {"status": status})
            if found:
                rows.append(excerpt | found)
    counts = pd.DataFrame(statuses).value_counts(["date", "split", "status"]).rename("n").reset_index()
    return pd.DataFrame(rows), counts


def restore_matches(data, match_map, include_text=False):
    manifest = pd.read_csv(match_map)
    eligible = pd.concat(source_rows(data, manifest.date.unique(), include_text), ignore_index=True)
    joined = manifest.merge(eligible, on=KEYS, how="left", validate="one_to_one", indicator=True)
    if not joined["_merge"].eq("both").all():
        raise ValueError("Match manifest contains IDs absent from the supplied files")
    return joined.drop(columns="_merge")


def summarize(matches, out):
    eligible = matches[
        matches.format.ne(OTHER) & np.rint(np.expm1(matches.nrc_hit_count_log)).ge(5) & ~matches.chair
    ]
    dates = eligible.groupby(["date", "format"]).size().unstack().dropna().index
    turns = (
        eligible[eligible.date.isin(dates)]
        .groupby(["date", "format", "contribution_id"], as_index=False)[[*CONTROLS, *MEASURES]].mean()
    )
    counts = turns.groupby(["date", "format"]).size().rename("n")
    by_day = turns.groupby(["date", "format"])[[*CONTROLS, *MEASURES]].mean().join(counts)
    by_day.to_csv(out / "hansard_by_day.csv")
    wide = by_day[MEASURES].unstack()
    gaps = wide.xs(PRIME, axis=1, level="format") - wide.xs(DEPARTMENTAL, axis=1, level="format")
    draws = np.random.default_rng(53).integers(0, len(gaps), size=(5_000, len(gaps)))
    raw = gaps.to_numpy()
    raw_ci = np.quantile(raw[draws].mean(axis=1), [0.025, 0.975], axis=0)

    # Frisch-Waugh-Lovell demeaning for date fixed effects. Reweight complete days in each draw.
    data = turns.assign(pmq=turns.format.eq(PRIME).astype(float))
    features = ["pmq", *CONTROLS]
    columns = [*features, *MEASURES]
    within = data[columns] - data.groupby("date")[columns].transform("mean")
    products = []
    for _, frame in within.groupby(data.date):
        x, y = frame[features].to_numpy(), frame[MEASURES].to_numpy()
        products.append((x.T @ x, x.T @ y))
    gram, moments = (np.array(parts) for parts in zip(*products))

    def coefficient(lhs, rhs):
        return np.linalg.lstsq(lhs, rhs, rcond=None)[0][0]

    adjusted = coefficient(gram.sum(axis=0), moments.sum(axis=0))
    adjusted_draws = [coefficient(gram[draw].sum(axis=0), moments[draw].sum(axis=0)) for draw in draws]
    adjusted_ci = np.quantile(adjusted_draws, [0.025, 0.975], axis=0)
    estimates = []
    for method, estimate, interval in [
        ("day_paired", raw.mean(axis=0), raw_ci), ("length_coverage_adjusted", adjusted, adjusted_ci)
    ]:
        estimates.append(pd.DataFrame({
            "method": method, "measure": MEASURES, "estimate": estimate,
            "lower": interval[0], "upper": interval[1], "sittings": len(gaps),
            "pmqs_n": turns.format.eq(PRIME).sum(), "departmental_n": turns.format.eq(DEPARTMENTAL).sum(),
        }))
    result = pd.concat(estimates, ignore_index=True)
    result.to_csv(out / "hansard_estimates.csv", index=False)
    print(result.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--cache", type=Path, help="Directory of official JSON responses")
    parser.add_argument("--fetch", action="store_true", help="Download missing public official responses to --cache")
    parser.add_argument("--match-map", type=Path, help="Restore vetted exact matches without network access")
    args = parser.parse_args()
    if not args.match_map and not args.cache:
        parser.error("Provide --match-map or --cache")
    if args.fetch and (not args.cache or args.match_map):
        parser.error("--fetch requires --cache and excludes --match-map")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.match_map:
        matches = restore_matches(args.data, args.match_map)
    else:
        if args.fetch:
            download(args.cache)
        matches, counts = find_matches(args.data, args.cache)
        counts.to_csv(args.out / "hansard_matching_counts.csv", index=False)
        manifest = [*KEYS, "department", "format", "contribution_id", "contribution_external_id", "chair", "hansard_root_id"]
        matches[manifest].to_csv(args.out / "hansard_join.csv", index=False)
    summarize(matches, args.out)


if __name__ == "__main__":
    main()
