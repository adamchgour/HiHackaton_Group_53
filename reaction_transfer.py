"""Predict transcript reactions from speech alone. Run from the repository root."""
import csv
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

SEED = 53
OUT = Path("data/reaction_transfer")
NOTE = re.compile(r"\([^()]*\)|\[[^\[\]]*\]")
EVENTS = {k: re.compile(v, re.I) for k, v in {
    "applause": r"\bapplaudissements?\b",
    "protest": r"\bprotestations?\b",
    "exclamation": r"\bexclamations?\b",
}.items()}
OTHER = re.compile(r"\b(rires?|huées?|interruptions?|murmures?|tumulte|brouhaha)\b", re.I)
CEREMONY = re.compile(r"\b(remerci\w*|merci|saluer|hommage|félicit\w*|bienvenue|la séance est|la parole est à)\b", re.I)
HEADER = re.compile(r"^(?:M\.|Mme|Monsieur le président de séance)\s+[^.!?]{1,65}?(?:\.\s*[–—-]|\s+[–—-]|\s*:)\s*", re.I)
SENT = re.compile(r'[^.!?…]+(?:[.!?…]+[»”"]?|$)')
WORD = re.compile(r"\b\w+\b")


def extract():
    rows, counts, seen = [], Counter(), set()
    with open("data/x_train_final.csv", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["source"] != "assemblee":
                continue
            counts["speeches"] += 1
            text = HEADER.sub("", row["clean_text"]).strip()
            notes = list(NOTE.finditer(text))
            if not notes:
                continue
            clean = NOTE.sub(lambda m: " " * len(m[0]), text)
            sentences = [(m.start() + len(m[0]) - len(m[0].lstrip()), m.end(), m[0].strip())
                         for m in SENT.finditer(clean) if WORD.search(m[0])]
            positions = {}
            for note in notes:
                labels = {k for k, pat in EVENTS.items() if pat.search(note[0])}
                counts.update(labels)
                if not labels and not OTHER.search(note[0]):
                    continue
                # Bind only to adjacent completed speech, skipping ambiguous mid-sentence notes.
                indices = [i for i, (_, end, _) in enumerate(sentences)
                           if end <= note.start() and not clean[end:note.start()].strip()]
                if indices:
                    positions.setdefault(indices[-1], set()).update(labels or {"other"})
                    if OTHER.search(note[0]):
                        positions[indices[-1]].add("other")
            lengths = [len(WORD.findall(s)) for _, _, s in sentences]
            for i, labels in positions.items():
                if labels not in ({"applause"}, {"protest"}) or lengths[i] < 4:
                    continue
                options = [j for j in range(len(sentences)) if j not in positions and lengths[j] >= 4
                           and .65 <= lengths[j] / lengths[i] <= 1.55]
                if not options:
                    continue
                j = min(options, key=lambda j: abs(np.log(lengths[j] / lengths[i])) +
                        abs(i-j) / max(1,len(sentences)-1))
                pos, neg = sentences[i][2], sentences[j][2]
                keys = [" ".join(WORD.findall(s.casefold())) for s in (pos, neg)]
                if keys[0] == keys[1] or any(k in seen for k in keys):
                    continue
                seen.update(keys)
                rows.append((row["id"],row["date"],next(iter(labels)),pos,neg,
                             bool(CEREMONY.search(pos+" "+neg)),i < len(sentences)-1))
    return pd.DataFrame(rows, columns=["id","date","event","positive","control","ceremony","interior"]), counts


def run():
    OUT.mkdir(exist_ok=True)
    pairs, counts = extract()
    pd.Series(counts).to_csv(OUT/"counts.csv", header=["count"])
    pairs.to_csv(OUT/"pairs.csv", index=False)
    results = []
    rng = np.random.default_rng(SEED)
    for fold,(train_idx,test_idx) in enumerate(GroupKFold(5).split(pairs,groups=pairs.date)):
        for source,target in [("applause","protest"),("protest","applause")]:
            train, test = pairs.iloc[train_idx], pairs.iloc[test_idx]
            train = train[(train.event == source) & ~train.ceremony]
            test = test[(test.event == target) & ~test.ceremony]
            enc = FeatureUnion([("word",TfidfVectorizer(ngram_range=(1,2),min_df=2)),
                                ("char",TfidfVectorizer(analyzer="char_wb",ngram_range=(3,5),min_df=3))])
            enc.fit(pd.concat([train.positive, train.control]))
            x = enc.transform(train.positive) - enc.transform(train.control)
            z = enc.transform(test.positive) - enc.transform(test.control)
            for shuffled in [False,True]:
                # Permute the event location within each two-sentence matched set.
                sign = rng.choice([-1,1],len(train)) if shuffled else np.ones(len(train))
                orient = rng.choice([-1,1],len(train))
                model = LogisticRegression(fit_intercept=False,random_state=SEED)
                model.fit(x.multiply(orient[:,None]), orient*sign)
                scores = model.decision_function(z)
                if shuffled:
                    scores *= rng.choice([-1,1],len(test))
                results.append(test.assign(fold=fold,train_event=source,shuffled=shuffled,
                                           credit=(scores>0)+0.5*(scores==0)))
    pred = pd.concat(results)
    summary = []
    for (source,shuffle), frame in pred.groupby(["train_event","shuffled"]):
        for subset, data in [("all",frame),("interior",frame[frame.interior])]:
            daily = data.groupby("date").credit.agg(["sum","count"]).to_numpy()
            samples = daily[rng.integers(len(daily),size=(4000,len(daily)))].sum(axis=1)
            lo,hi=np.quantile(samples[:,0]/samples[:,1],[.025,.975])
            summary.append((source,subset,shuffle,len(data),len(daily),data.credit.mean(),lo,hi))
    table = pd.DataFrame(summary,columns=["train_event","subset","shuffled","pairs","dates","accuracy","low","high"])
    table.to_csv(OUT/"metrics.csv",index=False)
    print(counts, pairs.groupby(["event","ceremony"]).size(),table.to_string(index=False),sep="\n",flush=True)


if __name__ == "__main__":
    run()
