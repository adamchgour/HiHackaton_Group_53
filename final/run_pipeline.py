from __future__ import annotations

import argparse
import gc
import os
import pickle
import re
import shutil
import time
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from gensim.models import FastText
from scipy.sparse import hstack
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import normalize
from torch.utils.data import DataLoader, Dataset, TensorDataset

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
FINAL_DIR = Path(__file__).resolve().parent
DATA_DIR = FINAL_DIR / "data"
ARTIFACT_DIR = FINAL_DIR / "artifacts"

# Target Valence calibration
TARGET_VALENCE_MEAN = 0.5
TARGET_VALENCE_SD = 0.1
# Target Arousal calibration
TARGET_AROUSAL_MEAN = 0.5
TARGET_AROUSAL_SD = 0.1

EN_STOP = {
    "the", "of", "and", "to", "in", "a", "is", "that", "for", "it", "as", "was", "with", "on", "be", "by", "this",
    "have", "from", "or", "an", "are", "at", "which", "not", "we", "i", "you", "he", "she", "they", "my", "our",
    "your", "his", "her", "their", "its", "has", "had", "will", "would", "can", "could", "should", "may", "might",
    "must", "shall", "been", "were", "being", "do", "does", "did", "what", "who", "whom", "whose", "where", "when",
    "why", "how", "all", "any", "both", "each", "more", "most", "other", "some", "such", "no", "nor", "only", "own",
    "same", "so", "than", "too", "very", "just", "but", "if", "because", "while", "there", "here", "then", "also",
    "mr", "mrs", "ms", "hon", "member", "speaker", "house", "committee", "minister", "government", "bill", "amendment",
}
FR_STOP = {
    "le", "la", "les", "un", "une", "des", "de", "du", "au", "aux", "et", "ou", "en", "dans", "pour", "par", "avec",
    "sur", "sous", "entre", "vers", "chez", "sans", "est", "sont", "était", "étaient", "être", "avoir", "a", "ont",
    "avait", "ce", "cet", "cette", "ces", "il", "elle", "ils", "elles", "on", "nous", "vous", "je", "tu", "me", "te",
    "se", "lui", "leur", "mon", "ma", "mes", "ton", "ta", "tes", "son", "sa", "ses", "notre", "nos", "votre", "vos",
    "qui", "que", "quoi", "dont", "où", "si", "comme", "quand", "plus", "moins", "très", "bien", "ne", "pas", "ni",
    "mais", "donc", "or", "car", "y", "monsieur", "madame", "président", "présidente", "ministre", "article",
    "amendement", "projet", "loi", "rapporteur", "collègues",
}

NEG_EN = {
    "not", "no", "never", "neither", "nor", "nothing", "hardly", "barely", "without", "rarely", "none", "cannot",
    "don't", "won't", "isn't", "aren't", "wasn't", "weren't", "didn't", "doesn't", "couldn't", "shouldn't",
    "wouldn't", "can't", "didn", "doesn", "isn", "wasn", "weren", "don", "won", "couldn", "shouldn", "wouldn",
}
NEG_FR = {
    "ne", "n", "pas", "jamais", "aucun", "aucune", "aucuns", "aucunes", "rien", "ni", "sans", "guère", "non",
    "nullement", "personne", "plus",
}
BOOST_EN = {
    "very", "extremely", "deeply", "strongly", "utterly", "really", "truly", "absolutely", "completely", "totally",
    "incredibly", "especially", "highly", "so", "too", "profoundly", "terribly",
}
BOOST_FR = {
    "très", "tres", "extrêmement", "extremement", "vraiment", "tellement", "fortement", "profondément",
    "profondement", "absolument", "totalement", "complètement", "incroyablement", "terriblement",
}
DOWN_EN = {"slightly", "somewhat", "relatively", "partially", "barely", "little", "fairly", "rather", "perhaps", "maybe"}
DOWN_FR = {"peu", "légèrement", "assez", "plutôt", "quelque", "peut-être", "probablement", "apparemment"}
PIVOT_EN = {"but", "however", "nevertheless", "yet", "although", "though", "despite", "whereas", "nonetheless"}
PIVOT_FR = {"mais", "cependant", "pourtant", "toutefois", "néanmoins", "malgré", "quoique"}

SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
UNI_TOK_RE = re.compile(r"[^\W\d_]+|[!?.,;:]", re.UNICODE)
EN_TOK_RE = re.compile(r"[A-Za-z']+|[!?.,;:]")
EN_W2V_RE = re.compile(r"[A-Za-z']+|[!?]")
FR_W2V_RE = re.compile(r"[^\W\d_]+|[!?]", re.UNICODE)


# ---------------------------------------------------------------------------
# Utilities & Calibration
# ---------------------------------------------------------------------------
def lin_ccc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    cov = np.mean((y_true - y_true.mean()) * (y_pred - y_pred.mean()))
    denom = y_true.var() + y_pred.var() + (y_true.mean() - y_pred.mean()) ** 2
    return float(2.0 * cov / denom) if denom > 0 else 0.0


def zscore_vec(x: np.ndarray) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    sd = x64.std(ddof=0)
    if sd < 1e-8:
        return np.zeros_like(x64, dtype=np.float32)
    return ((x64 - x64.mean()) / sd).astype(np.float32)


def calibrate_ccc(x: np.ndarray, target_mean: float, target_sd: float) -> np.ndarray:
    """Affine calibration y = target_mean + target_sd * (x - mean(x)) / sd(x), clipped to [0, 1]."""
    x64 = np.asarray(x, dtype=np.float64)
    sd = x64.std(ddof=0)
    if sd < 1e-8:
        return np.full(len(x64), target_mean, dtype=np.float32)
    y = target_mean + target_sd * (x64 - x64.mean()) / sd
    return np.clip(y, 0.0, 1.0).astype(np.float32)


def tok_en(text: str) -> list[str]:
    return [t.lower() for t in EN_W2V_RE.findall(str(text))]


def tok_fr(text: str) -> list[str]:
    return [t.lower() for t in FR_W2V_RE.findall(str(text))]


def split_chunks_no_trunc(text: str, max_words_per_chunk: int = 58, max_chunks: int | None = None) -> list[str]:
    sents = [c.strip() for c in SENT_SPLIT.split(str(text)) if c.strip()]
    if not sents:
        return [str(text)]
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for s in sents:
        sw = s.split()
        if len(sw) > max_words_per_chunk:
            if cur:
                chunks.append(" ".join(cur))
                cur, cur_len = [], 0
            for j in range(0, len(sw), max_words_per_chunk):
                chunks.append(" ".join(sw[j : j + max_words_per_chunk]))
        elif cur_len + len(sw) > max_words_per_chunk and cur:
            chunks.append(" ".join(cur))
            cur, cur_len = [s], len(sw)
        else:
            cur.append(s)
            cur_len += len(sw)
    if cur:
        chunks.append(" ".join(cur))
    if max_chunks is not None and len(chunks) > max_chunks:
        groups = np.array_split(np.arange(len(chunks)), max_chunks)
        chunks = [" ".join(chunks[g[0] : g[-1] + 1]) for g in groups]
    return chunks


# ---------------------------------------------------------------------------
# Local Data Loader (with automatic download fallback into final/data)
# ---------------------------------------------------------------------------
def ensure_open_datasets() -> dict[str, pd.DataFrame]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # 1. EmoBank
    eb_p = DATA_DIR / "emobank.csv"
    if not eb_p.exists():
        urllib.request.urlretrieve("https://raw.githubusercontent.com/JULIELab/EmoBank/master/corpus/emobank.csv", eb_p)
    eb = pd.read_csv(eb_p)
    eb["V_true"] = (eb["V"] - 1.0) / 4.0
    eb["A_true"] = (eb["A"] - 1.0) / 4.0
    eb["D_true"] = (eb["D"] - 1.0) / 4.0

    # 2. Warriner VAD
    war_p = DATA_DIR / "warriner.csv"
    if not war_p.exists():
        urllib.request.urlretrieve("https://raw.githubusercontent.com/JULIELab/XANEW/master/Ratings_Warriner_et_al.csv", war_p)
    war = pd.read_csv(war_p)

    # 3. VADER lexicon
    vad_p = DATA_DIR / "vader_lexicon.txt"
    if not vad_p.exists():
        vader_zip = Path.home() / "AppData/Roaming/nltk_data/sentiment/vader_lexicon.zip"
        if vader_zip.exists():
            with zipfile.ZipFile(vader_zip) as zf, zf.open("vader_lexicon/vader_lexicon.txt") as src, open(vad_p, "wb") as dst:
                dst.write(src.read())
        else:
            urllib.request.urlretrieve("https://raw.githubusercontent.com/cjhutto/vaderSentiment/master/vaderSentiment/vader_lexicon.txt", vad_p)

    # 4. GoEmotions
    ge_dir = DATA_DIR / "goemotions"
    ge_dir.mkdir(exist_ok=True)
    for fn in ["train.tsv", "dev.tsv", "emotions.txt"]:
        fp = ge_dir / fn
        if not fp.exists():
            urllib.request.urlretrieve(f"https://raw.githubusercontent.com/google-research/google-research/master/goemotions/data/{fn}", fp)
    ge = pd.concat([
        pd.read_csv(ge_dir / "train.tsv", sep="\t", names=["text", "labels", "id"]),
        pd.read_csv(ge_dir / "dev.tsv", sep="\t", names=["text", "labels", "id"]),
    ], ignore_index=True)

    # 5. HuggingFace Datasets cached locally as parquets (download only if missing)
    from datasets import load_dataset

    def load_or_fetch(parquet_name: str, builder_fn):
        p = DATA_DIR / parquet_name
        if p.exists():
            return pd.read_parquet(p)
        df = builder_fn()
        df.to_parquet(p, index=False)
        return df

    sst_df = load_or_fetch("sst5.parquet", lambda: pd.concat([load_dataset("SetFit/sst5")["train"].to_pandas(), load_dataset("SetFit/sst5")["validation"].to_pandas()], ignore_index=True)[["text", "label"]])
    sst_df["polarity"] = sst_df["label"].astype(np.float32) / 4.0

    tws_df = load_or_fetch("tweeteval_sentiment.parquet", lambda: pd.concat([load_dataset("cardiffnlp/tweet_eval", "sentiment")["train"].to_pandas(), load_dataset("cardiffnlp/tweet_eval", "sentiment")["validation"].to_pandas()], ignore_index=True)[["text", "label"]])
    tws_df["polarity"] = tws_df["label"].astype(np.float32) / 2.0

    dair_df = load_or_fetch("dair_emotion.parquet", lambda: pd.concat([load_dataset("dair-ai/emotion", "split")["train"].to_pandas(), load_dataset("dair-ai/emotion", "split")["validation"].to_pandas()], ignore_index=True)[["text", "label"]])

    npc_df = load_or_fetch("npc_va.parquet", lambda: load_dataset("Mavdol/NPC-Valence-Arousal", split="train").to_pandas()[["text", "valence", "arousal"]])
    npc_df["V_true"] = np.clip((npc_df["valence"].astype(np.float32) + 1.0) / 2.0, 0.0, 1.0)
    npc_df["A_true"] = np.clip((npc_df["arousal"].astype(np.float32) + 1.0) / 2.0, 0.0, 1.0)

    allo_tr = load_or_fetch("allocine_train.parquet", lambda: load_dataset("allocine")["train"].to_pandas()[["review", "label"]])
    allo_te = load_or_fetch("allocine_test.parquet", lambda: load_dataset("allocine")["test"].to_pandas()[["review", "label"]])

    def fetch_fbr():
        pat = re.compile(r'Commentaire\s*:\s*"(.*)"\s*Le commentaire est-il', re.DOTALL)
        df = load_dataset("CATIE-AQ/french_book_reviews_fr_prompt_sentiment_analysis", split="train").to_pandas().sample(150000, random_state=42)
        df["text"] = [pat.search(str(x)).group(1).strip() if pat.search(str(x)) else str(x) for x in df["inputs"]]
        df["label"] = (df["targets"].astype(str).str.strip() == "pos").astype("float32")
        return df[["text", "label"]]

    fbr_df = load_or_fetch("french_book_reviews_150k.parquet", fetch_fbr)

    return {
        "eb": eb, "war": war, "vad_path": vad_p, "ge": ge,
        "sst": sst_df, "tws": tws_df, "dair": dair_df, "npc": npc_df,
        "allo_tr": allo_tr, "allo_te": allo_te, "fbr": fbr_df,
    }


# ---------------------------------------------------------------------------
# Fast Parallel Lexical/Contextual Feature Extractor (Warriner + VADER)
# ---------------------------------------------------------------------------
_MP_RESOURCES: tuple | None = None


def _init_mp_worker(war_v, war_a, war_d, vader_lex):
    global _MP_RESOURCES
    _MP_RESOURCES = (war_v, war_a, war_d, vader_lex)


def extract_fast_en_features(texts: list[str], war_v, war_a, war_d, vader_lex) -> np.ndarray:
    rows = np.zeros((len(texts), 45), dtype=np.float32)
    all_mods = NEG_EN | BOOST_EN | DOWN_EN
    for idx, text in enumerate(texts):
        s = str(text)
        tokens = EN_TOK_RE.findall(s)
        words = [t for t in tokens if t[0].isalpha()]
        n_w = max(len(words), 1)
        n_t = max(len(tokens), 1)
        has_mod = any(w.lower() in all_mods for w in words)

        vs, as_, ds, comp_v, comp_a, neg_v, vad_scores = [], [], [], [], [], [], []
        neg_hits, boost_hits = 0, 0
        for i, tok in enumerate(tokens):
            if not tok[0].isalpha():
                continue
            tl = tok.lower()
            is_neg = is_boost = is_down = False
            if has_mod:
                prev = []
                for k in range(i - 1, max(-1, i - 5), -1):
                    tk = tokens[k]
                    if tk in {".", "!", "?", ",", ";", ":"}:
                        break
                    if tk[0].isalpha():
                        prev.append(tk.lower())
                is_neg = any(p in NEG_EN for p in prev)
                is_boost = any(p in BOOST_EN for p in prev[:2])
                is_down = any(p in DOWN_EN for p in prev[:2])

            vd = vader_lex.get(tl)
            if vd is not None:
                if tok.isupper() and len(tok) > 1:
                    vd += 0.733 if vd > 0 else (-0.733 if vd < 0 else 0.0)
                if is_boost:
                    vd *= 1.293
                elif is_down:
                    vd *= 0.707
                if is_neg:
                    vd *= -0.74
                vad_scores.append(vd)

            v = war_v.get(tl)
            if v is not None:
                a, d = war_a[tl], war_d[tl]
                vs.append(v); as_.append(a); ds.append(d)
                cv = (0.5 - 0.75 * (v - 0.5)) if is_neg else v
                if is_neg:
                    neg_hits += 1
                    neg_v.append(v)
                ca = a
                if is_boost:
                    boost_hits += 1
                    cv = 0.5 + 1.25 * (cv - 0.5)
                    ca = 0.5 + 1.20 * (ca - 0.5)
                elif is_down:
                    cv = 0.5 + 0.75 * (cv - 0.5)
                    ca = 0.5 + 0.85 * (ca - 0.5)
                comp_v.append(1.0 if cv > 1.0 else (0.0 if cv < 0.0 else cv))
                comp_a.append(1.0 if ca > 1.0 else (0.0 if ca < 0.0 else ca))

        if vs:
            v_arr = np.asarray(vs, dtype=np.float32)
            a_arr = np.asarray(as_, dtype=np.float32)
            d_arr = np.asarray(ds, dtype=np.float32)
            cv_arr = np.asarray(comp_v, dtype=np.float32)
            ca_arr = np.asarray(comp_a, dtype=np.float32)
            vw = 0.25 + np.abs(cv_arr - 0.5) * 2.0
            aw = 0.35 + np.abs(ca_arr - 0.5) * 1.5
            rows[idx, :32] = [
                np.log1p(len(vs)), len(vs) / n_w,
                v_arr.mean(), v_arr.std(), v_arr.min(), v_arr.max(), np.median(v_arr),
                np.percentile(v_arr, 10), np.percentile(v_arr, 90),
                np.mean(v_arr < 0.4), np.mean(v_arr > 0.6), np.mean(np.abs(v_arr - 0.5)),
                a_arr.mean(), a_arr.std(), a_arr.min(), a_arr.max(), np.median(a_arr),
                np.percentile(a_arr, 10), np.percentile(a_arr, 90),
                np.mean(a_arr < 0.4), np.mean(a_arr > 0.6), np.mean(np.abs(a_arr - 0.5)),
                d_arr.mean(), d_arr.std(),
                np.average(cv_arr, weights=vw), np.average(ca_arr, weights=aw),
                neg_hits / len(vs), np.mean(neg_v) if neg_v else 0.5, boost_hits / len(vs),
                np.mean((v_arr < 0.4) & (a_arr > 0.6)), np.mean((v_arr > 0.6) & (a_arr > 0.6)),
                np.mean(np.sqrt((v_arr - 0.5) ** 2 + (a_arr - 0.5) ** 2)),
            ]
        else:
            rows[idx, :32] = [0.0, 0.0] + [0.5, 0.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.0, 0.0, 0.0] * 2 + [0.5, 0.0, 0.5, 0.5, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0]

        excl_c = s.count("!")
        quest_c = s.count("?")
        upper_f = sum(1 for w in words if w.isupper() and len(w) > 1) / n_w
        neg_wf = sum(1 for w in words if w.lower() in NEG_EN) / n_w
        vad_sum = sum(vad_scores)
        vad_comp = vad_sum / np.sqrt(vad_sum * vad_sum + 15.0) if vad_scores else 0.0
        vad_pos = sum(x for x in vad_scores if x > 0) / n_w
        vad_neg = sum(-x for x in vad_scores if x < 0) / n_w
        vad_abs = float(np.mean(np.abs(vad_scores))) if vad_scores else 0.0
        rows[idx, 32:] = [
            np.log1p(len(s)), np.log1p(len(words)),
            np.mean([len(w) for w in words]) if words else 0.0,
            upper_f, neg_wf,
            100.0 * excl_c / n_t, 100.0 * quest_c / n_t,
            float(excl_c > 0), float(quest_c > 0),
            vad_neg, vad_pos, vad_comp, vad_abs,
        ]
    return rows


def _mp_worker_extract(chunk_texts: list[str]) -> np.ndarray:
    war_v, war_a, war_d, vader_lex = _MP_RESOURCES
    return extract_fast_en_features(chunk_texts, war_v, war_a, war_d, vader_lex)


def extract_fast_en_features_parallel(texts: list[str], war_v, war_a, war_d, vader_lex, workers: int = 6) -> np.ndarray:
    n_workers = min(workers, 3)
    if len(texts) < 12000 or n_workers <= 1:
        return extract_fast_en_features(texts, war_v, war_a, war_d, vader_lex)
    n_splits = max(n_workers, len(texts) // 4000)
    slices = [texts[idx[0] : idx[-1] + 1] for idx in np.array_split(np.arange(len(texts)), n_splits)]
    try:
        with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_mp_worker, initargs=(war_v, war_a, war_d, vader_lex)) as ex:
            parts = list(ex.map(_mp_worker_extract, slices))
        return np.vstack(parts)
    except (MemoryError, BrokenProcessPool, OSError) as exc:
        print(f"[Lexical] Multiprocessing fallback to single-process ({exc})", flush=True)
        return extract_fast_en_features(texts, war_v, war_a, war_d, vader_lex)


# ---------------------------------------------------------------------------
# Module 1 & 2: Corpus-Induced Lexicons, Compositional Scorer & Intra Enhancer
# ---------------------------------------------------------------------------
def induce_or_load_lexicons(tr_df: pd.DataFrame, retrain: bool = False) -> dict[str, dict[str, tuple[float, float]]]:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    lexicons: dict[str, dict[str, tuple[float, float]]] = {}
    for lang, sources, stops in [("en", {"uk_commons", "us_congress"}, EN_STOP), ("fr", {"assemblee", "senat"}, FR_STOP)]:
        cache_p = ARTIFACT_DIR / f"clean_lexicon_{lang}.parquet"
        if cache_p.exists() and not retrain:
            lex_df = pd.read_parquet(cache_p)
            print(f"[Module 1] Loaded cached {lang} lexicon ({len(lex_df):,} terms)", flush=True)
        else:
            t0 = time.time()
            tr_clean = tr_df[tr_df["source"].isin(sources) & (tr_df["nrc_word_coverage"] >= 0.40) & (tr_df["ctx_negation_scope_hit_fraction"] == 0.0)]
            vec = CountVectorizer(lowercase=True, token_pattern=r"(?u)\b[^\W\d_]{2,}\b", ngram_range=(1, 2), stop_words=list(stops), min_df=10, max_features=120000, dtype=np.float32)
            X_tr = normalize(vec.fit_transform(tr_clean["clean_text"].fillna("")), norm="l1", axis=1, copy=False)
            Y_tr = tr_clean[["nrc_V_mean", "nrc_A_mean"]].to_numpy(dtype=np.float32) - 0.5
            sw = np.clip(tr_clean["nrc_word_coverage"].to_numpy(dtype=np.float32), 0.2, 1.0)
            model = Ridge(alpha=3.0, solver="lsqr", tol=1e-4, max_iter=500).fit(X_tr, Y_tr, sample_weight=sw)
            vocab = vec.get_feature_names_out()
            word_scores = model.coef_.T + (model.intercept_ + 0.5)
            lex_df = pd.DataFrame({"term": vocab, "V": np.clip(word_scores[:, 0], 0.0, 1.0), "A": np.clip(word_scores[:, 1], 0.0, 1.0)})
            lex_df.to_parquet(cache_p, index=False)
            print(f"[Module 1] Induced {lang} lexicon ({len(lex_df):,} terms) in {time.time()-t0:.1f}s", flush=True)
        lexicons[lang] = dict(zip(lex_df["term"], zip(lex_df["V"], lex_df["A"])))
    return lexicons


def score_compositional_chunks(texts: list[str], langs: list[str], lexicons: dict[str, dict[str, tuple[float, float]]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    unique_pairs = list(set(zip(langs, texts)))
    pair_to_scores: dict[tuple[str, str], tuple[float, float, int]] = {}
    for lang, text in unique_pairs:
        lex = lexicons[lang]
        negs = NEG_EN if lang == "en" else NEG_FR
        boosts = BOOST_EN if lang == "en" else BOOST_FR
        downs = DOWN_EN if lang == "en" else DOWN_FR
        pivots = PIVOT_EN if lang == "en" else PIVOT_FR

        chunks = [c.strip() for c in SENT_SPLIT.split(str(text)) if c.strip()]
        if not chunks:
            pair_to_scores[(lang, text)] = (0.5, 0.5, 0)
            continue
        ch_v, ch_a, ch_w, total_hits = [], [], [], 0
        for ch in chunks:
            tokens = UNI_TOK_RE.findall(ch)
            words_low = [t.lower() for t in tokens if t[0].isalpha()]
            if not words_low:
                continue
            pivot_pos = next((idx for idx, w in enumerate(words_low) if w in pivots), None)
            has_any_mod = any((w in negs or w in boosts or w in downs) for w in words_low)
            v_list, vw_list, a_list, aw_list = [], [], [], []
            n_w, i = len(words_low), 0
            while i < n_w:
                w = words_low[i]
                matched_term, step = None, 1
                if i + 1 < n_w:
                    bg = f"{w} {words_low[i+1]}"
                    if bg in lex:
                        matched_term, step = lex[bg], 2
                if matched_term is None and w in lex:
                    matched_term = lex[w]
                if matched_term is not None:
                    v, a = matched_term
                    if has_any_mod:
                        prev = words_low[max(0, i - 4) : i]
                        if any(p in negs for p in prev):
                            v = 0.5 - 0.72 * (v - 0.5)
                            a = min(1.0, a + 0.025)
                        prev2 = words_low[max(0, i - 2) : i]
                        if any(p in boosts for p in prev2):
                            v = 0.5 + 1.25 * (v - 0.5)
                            a = 0.5 + 1.20 * (a - 0.5)
                        elif any(p in downs for p in prev2):
                            v = 0.5 + 0.75 * (v - 0.5)
                            a = 0.5 + 0.85 * (a - 0.5)
                    v = min(1.0, max(0.0, v))
                    a = min(1.0, max(0.0, a))
                    cw = 1.5 if (pivot_pos is not None and i > pivot_pos) else (0.65 if pivot_pos is not None else 1.0)
                    v_list.append(v); vw_list.append(cw * (0.30 + 2.0 * abs(v - 0.5)))
                    a_list.append(a); aw_list.append(cw * (0.35 + 1.5 * abs(a - 0.5)))
                i += step

            total_hits += len(v_list)
            excl, quest = ch.count("!"), ch.count("?")
            caps = sum(1 for t in tokens if len(t) > 1 and t.isalpha() and t.isupper()) / max(n_w, 1)
            lv, la = (float(np.average(v_list, weights=vw_list)), float(np.average(a_list, weights=aw_list))) if v_list else (0.5, 0.46)
            if excl > 0:
                lv = 0.5 + (lv - 0.5) * (1.0 + 0.08 * min(excl, 3))
                la += 0.055 * min(excl, 3)
            if quest > 0:
                la += 0.020 * min(quest, 2)
            if caps > 0.15:
                la += 0.035
            ch_v.append(min(1.0, max(0.0, lv)))
            ch_a.append(min(1.0, max(0.0, la)))
            ch_w.append(max(n_w, 1))

        if not ch_v:
            pair_to_scores[(lang, text)] = (0.5, 0.5, 0)
        else:
            pair_to_scores[(lang, text)] = (float(np.average(ch_v, weights=ch_w)), float(np.average(ch_a, weights=ch_w)), total_hits)

    out_v = np.empty(len(texts), dtype=np.float32)
    out_a = np.empty(len(texts), dtype=np.float32)
    out_h = np.empty(len(texts), dtype=np.int32)
    for idx, (lg, tx) in enumerate(zip(langs, texts)):
        out_v[idx], out_a[idx], out_h[idx] = pair_to_scores[(lg, tx)]
    return out_v, out_a, out_h


def build_intra_tabular_enhancement(tr_df: pd.DataFrame, te_df: pd.DataFrame, comp_v_te: np.ndarray, comp_a_te: np.ndarray, comp_h_te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    t0 = time.time()
    imp_cols_en = [c for c in tr_df.columns if c not in {"id", "clean_text", "date", "source"} and not c.startswith("nrc_") and not c.startswith("ctx_")]
    imp_cols_fr = [c for c in imp_cols_en if not c.startswith("en_")]
    mask_good = (tr_df["nrc_word_coverage"] >= 0.60) & (tr_df["ctx_negation_scope_hit_fraction"] == 0.0)
    tr_en_mask = tr_df["source"].isin(["uk_commons", "us_congress"]).to_numpy()
    te_en_mask = te_df["source"].isin(["uk_commons", "us_congress"]).to_numpy()

    imp_v = np.empty(len(te_df), dtype=np.float32)
    imp_a = np.empty(len(te_df), dtype=np.float32)
    for lang_tr_m, lang_te_m, cols in [(tr_en_mask, te_en_mask, imp_cols_en), (~tr_en_mask, ~te_en_mask, imp_cols_fr)]:
        tr_sub = tr_df[mask_good & lang_tr_m]
        if len(tr_sub) > 75000:
            tr_sub = tr_sub.sample(75000, random_state=42)
        X_tr_imp = tr_sub[cols].to_numpy(dtype=np.float32)
        X_te_imp = te_df.loc[lang_te_m, cols].to_numpy(dtype=np.float32)
        imp_v[lang_te_m] = np.clip(HistGradientBoostingRegressor(max_iter=250, learning_rate=0.05, max_leaf_nodes=31, random_state=42).fit(X_tr_imp, tr_sub["nrc_V_mean"].to_numpy(dtype=np.float32)).predict(X_te_imp), 0.0, 1.0).astype(np.float32)
        imp_a[lang_te_m] = np.clip(HistGradientBoostingRegressor(max_iter=250, learning_rate=0.05, max_leaf_nodes=31, random_state=42).fit(X_tr_imp, tr_sub["nrc_A_mean"].to_numpy(dtype=np.float32)).predict(X_te_imp), 0.0, 1.0).astype(np.float32)

    hits = np.expm1(te_df["nrc_hit_count_log"].to_numpy(dtype=np.float32))
    cov = te_df["nrc_word_coverage"].to_numpy(dtype=np.float32)
    w_nrc = np.clip(hits / 4.0, 0.0, 1.0) * np.clip(cov / 0.25, 0.0, 1.0)
    base_v = te_df["nrc_V_mean"].to_numpy(dtype=np.float32)
    base_a = te_df["nrc_A_mean"].to_numpy(dtype=np.float32)

    v_cov = w_nrc * base_v + (1.0 - w_nrc) * imp_v
    a_cov = w_nrc * base_a + (1.0 - w_nrc) * imp_a
    f_neg = te_df["ctx_negation_scope_hit_fraction"].to_numpy(dtype=np.float32)
    v_neg = te_df["ctx_negation_scope_valence_mean"].to_numpy(dtype=np.float32)
    en_mask_f = te_en_mask.astype(np.float32)

    v_tab = (
        v_cov - 1.55 * f_neg * (v_neg - 0.5)
        + 0.08 * (te_df["ctx_extreme_positive_fraction"].to_numpy(dtype=np.float32) - te_df["ctx_extreme_negative_fraction"].to_numpy(dtype=np.float32))
        + en_mask_f * (
            0.60 * (te_df["en_positive_frame_density"].to_numpy(dtype=np.float32) - te_df["en_negative_frame_density"].to_numpy(dtype=np.float32))
            + 0.50 * (te_df["en_thanks_density"].to_numpy(dtype=np.float32) - te_df["en_confrontation_density"].to_numpy(dtype=np.float32))
        )
    )
    a_tab = (
        a_cov
        + 0.045 * np.clip(te_df["exclamation_density"].to_numpy(dtype=np.float32) / 10.0, 0.0, 1.0)
        + 0.015 * np.clip(te_df["question_density"].to_numpy(dtype=np.float32) / 10.0, 0.0, 1.0)
        + 0.040 * np.clip(te_df["uppercase_word_fraction"].to_numpy(dtype=np.float32), 0.0, 0.5)
        + 0.060 * (te_df["ctx_high_arousal_fraction"].to_numpy(dtype=np.float32) - 0.15)
        + 0.100 * te_df["ctx_intensifier_scope_hit_fraction"].to_numpy(dtype=np.float32)
        + 0.040 * te_df["exclamation_present"].to_numpy(dtype=np.float32) * (te_df["ctx_before_exclamation_arousal_mean"].to_numpy(dtype=np.float32) - 0.5)
        + en_mask_f * (
            0.400 * te_df["en_confrontation_density"].to_numpy(dtype=np.float32)
            + 0.250 * te_df["en_certainty_density"].to_numpy(dtype=np.float32)
            - 0.250 * te_df["en_hedging_density"].to_numpy(dtype=np.float32)
        )
    )
    w_comp = np.clip(comp_h_te.astype(np.float32) / 6.0, 0.0, 0.40)
    v_intra = (1.0 - w_comp) * v_tab + w_comp * comp_v_te
    a_intra = (1.0 - w_comp) * a_tab + w_comp * comp_a_te
    print(f"[Module 2] Intra-dataset contextual enhancement complete in {time.time()-t0:.1f}s", flush=True)
    return v_intra.astype(np.float32), a_intra.astype(np.float32)


# ---------------------------------------------------------------------------
# Neural Models & FastText
# ---------------------------------------------------------------------------
def train_or_load_fasttext(tr_df: pd.DataFrame, te_df: pd.DataFrame, extra_en: list[str], extra_fr: list[str], retrain: bool = False):
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    en_p, fr_p = ARTIFACT_DIR / "ft_en_128.model", ARTIFACT_DIR / "ft_fr_128.model"
    n_workers = max(8, os.cpu_count() or 8)
    if en_p.exists() and not retrain:
        ft_en = FastText.load(str(en_p))
        print(f"[FastText] Loaded cached EN FastText (vocab={len(ft_en.wv):,})", flush=True)
    else:
        t0 = time.time()
        sents = [tok_en(t) for t in pd.concat([tr_df.loc[tr_df["source"].isin(["uk_commons", "us_congress"]), "clean_text"], te_df.loc[te_df["source"].isin(["uk_commons", "us_congress"]), "clean_text"]]).fillna("")]
        sents.extend(tok_en(t) for t in extra_en)
        sents = [s for s in sents if s]
        ft_en = FastText(sentences=sents, vector_size=128, window=6, min_count=3, workers=n_workers, sg=1, epochs=6, min_n=3, max_n=5, bucket=1000000, seed=42)
        ft_en.save(str(en_p))
        print(f"[FastText] Trained EN FastText (vocab={len(ft_en.wv):,}) in {time.time()-t0:.1f}s", flush=True)

    if fr_p.exists() and not retrain:
        ft_fr = FastText.load(str(fr_p))
        print(f"[FastText] Loaded cached FR FastText (vocab={len(ft_fr.wv):,})", flush=True)
    else:
        t0 = time.time()
        sents = [tok_fr(t) for t in pd.concat([tr_df.loc[tr_df["source"].isin(["assemblee", "senat"]), "clean_text"], te_df.loc[te_df["source"].isin(["assemblee", "senat"]), "clean_text"]]).fillna("")]
        sents.extend(tok_fr(t) for t in extra_fr)
        sents = [s for s in sents if s]
        ft_fr = FastText(sentences=sents, vector_size=128, window=6, min_count=3, workers=n_workers, sg=1, epochs=6, min_n=3, max_n=5, bucket=1000000, seed=42)
        ft_fr.save(str(fr_p))
        print(f"[FastText] Trained FR FastText (vocab={len(ft_fr.wv):,}) in {time.time()-t0:.1f}s", flush=True)
    return ft_en, ft_fr


def _atomic_savez(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as fh:
        np.savez(fh, **arrays)
    os.replace(tmp, path)


def _atomic_torch_save(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _atomic_pickle_dump(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(obj, fh, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def _atomic_to_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def make_encoder_from_words(words: list[str], tok_fn, max_len: int = 80):
    vocab = {w: i + 2 for i, w in enumerate(words)}

    def encode_safe(txt_list: list[str]) -> np.ndarray:
        arr = np.zeros((len(txt_list), max_len), dtype=np.int64)
        for i, txt in enumerate(txt_list):
            toks = tok_fn(txt)[:max_len]
            if not toks:
                arr[i, 0] = 1
            else:
                for j, tk in enumerate(toks):
                    arr[i, j] = vocab.get(tk, 1)
        return arr

    return encode_safe


def build_vocab_and_encoder(ft: FastText, tok_fn, max_len: int = 80, extra_texts: list[str] | None = None):
    words: list[str] = list(ft.wv.index_to_key)
    seen = set(words)
    emb_rows = [np.zeros(128, dtype=np.float32), np.zeros(128, dtype=np.float32)]
    emb_rows.extend(ft.wv[word] for word in words)
    if extra_texts:
        oov_added = 0
        for txt in extra_texts:
            for tk in tok_fn(txt):
                if tk not in seen and len(tk) >= 2 and tk.isalpha():
                    vec = ft.wv[tk]
                    if np.linalg.norm(vec) > 0:
                        seen.add(tk)
                        words.append(tk)
                        emb_rows.append(vec)
                        oov_added += 1
        print(f"[FastText] Added {oov_added:,} OOV subword tokens (total vocab={len(words) + 2:,})", flush=True)
    emb_matrix = np.vstack(emb_rows).astype(np.float32)
    emb_matrix[1] = emb_matrix[2:].mean(axis=0)
    return emb_matrix, words, make_encoder_from_words(words, tok_fn, max_len=max_len)


class SimpleTextDS(Dataset):
    def __init__(self, ids: np.ndarray, y: np.ndarray):
        self.ids = torch.tensor(ids, dtype=torch.long)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        return self.ids[idx], self.y[idx]


class ChunkSampleTextDS(Dataset):
    """Samples one chunk per speech weighted by chunk word count to match inference."""

    def __init__(self, uniq_chunk_ids: np.ndarray, speech_chunks: list[np.ndarray], speech_cdfs: list[np.ndarray], y: np.ndarray):
        self.chunk_ids = torch.tensor(uniq_chunk_ids, dtype=torch.long)
        self.speech_chunks = speech_chunks
        self.speech_cdfs = speech_cdfs
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        chunks = self.speech_chunks[idx]
        if len(chunks) == 1:
            c_idx = int(chunks[0])
        else:
            pos = int(np.searchsorted(self.speech_cdfs[idx], np.random.random(), side="right"))
            c_idx = int(chunks[min(pos, len(chunks) - 1)])
        return self.chunk_ids[c_idx], self.y[idx]


class MultiTaskBiGRU(nn.Module):
    def __init__(self, emb_init: np.ndarray, out_dim: int = 3, is_en: bool = True):
        super().__init__()
        self.emb = nn.Embedding.from_pretrained(torch.tensor(emb_init), freeze=False, padding_idx=0)
        self.drop = nn.Dropout(0.25)
        self.gru = nn.GRU(128, 160, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2)
        self.attn = nn.Linear(320, 1)
        self.shared = nn.Sequential(nn.Linear(640, 256), nn.SiLU(), nn.Dropout(0.2))
        self.head_main = nn.Linear(256, out_dim)
        self.head_pol = nn.Linear(256, 1)
        self.is_en = is_en
        if is_en:
            self.head_ge = nn.Linear(256, 28)
            self.head_da = nn.Linear(256, 6)

    def encode(self, x):
        e = self.drop(self.emb(x))
        h, _ = self.gru(e)
        mask = (x != 0).unsqueeze(-1)
        scores = self.attn(h).masked_fill(~mask, -1e4)
        w = torch.softmax(scores, dim=1)
        attn_pool = (h * w).sum(dim=1)
        mean_pool = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        return self.shared(torch.cat([attn_pool, mean_pool], dim=-1))

    def forward(self, x, task="main"):
        feat = self.encode(x)
        if task == "main":
            return self.head_main(feat)
        if task == "pol":
            return self.head_pol(feat).squeeze(-1)
        if task == "ge" and self.is_en:
            return self.head_ge(feat)
        return self.head_da(feat)


class MultiTaskTextCNN(nn.Module):
    def __init__(self, emb_init: np.ndarray, out_dim: int = 3, is_en: bool = True):
        super().__init__()
        self.emb = nn.Embedding.from_pretrained(torch.tensor(emb_init), freeze=False, padding_idx=0)
        self.drop = nn.Dropout(0.25)
        self.convs = nn.ModuleList([nn.Conv1d(128, 96, kernel_size=k, padding=k // 2) for k in (2, 3, 4, 5)])
        self.shared = nn.Sequential(nn.Linear(96 * 4 * 2, 256), nn.SiLU(), nn.Dropout(0.2))
        self.head_main = nn.Linear(256, out_dim)
        self.head_pol = nn.Linear(256, 1)
        self.is_en = is_en
        if is_en:
            self.head_ge = nn.Linear(256, 28)
            self.head_da = nn.Linear(256, 6)

    def encode(self, x):
        e = self.drop(self.emb(x)).transpose(1, 2)
        mask = (x != 0).unsqueeze(1).float()
        has_tok = mask.sum(dim=2) > 0
        feats = []
        for conv in self.convs:
            h = torch.relu(conv(e))[:, :, : x.size(1)] * mask
            mx = h.masked_fill(mask == 0, -1e4).max(dim=2).values
            mx = torch.where(has_tok, mx, torch.zeros_like(mx))
            mn = h.sum(dim=2) / mask.sum(dim=2).clamp(min=1.0)
            feats.extend([mx, mn])
        return self.shared(torch.cat(feats, dim=-1))

    def forward(self, x, task="main"):
        f = self.encode(x)
        if task == "main":
            return self.head_main(f)
        if task == "pol":
            return self.head_pol(f).squeeze(-1)
        if task == "ge" and self.is_en:
            return self.head_ge(f)
        return self.head_da(f)


def ccc_mse_loss(pred, target, ncols: int):
    loss = 2.0 * torch.mean((pred - target) ** 2)
    for k in range(ncols):
        p, t = pred[:, k], target[:, k]
        cov = torch.mean((p - p.mean()) * (t - t.mean()))
        ccc = 2.0 * cov / (p.var(unbiased=False) + t.var(unbiased=False) + (p.mean() - t.mean()) ** 2 + 1e-8)
        loss = loss + 0.5 * (1.0 - ccc)
    return loss


class CCCMLPModel:
    """Picklable inference wrapper for CCC-trained MLP."""

    def __init__(self, in_dim: int, mu: np.ndarray, sd: np.ndarray, state_dict: dict):
        self.in_dim = in_dim
        self.mu = mu
        self.sd = sd
        self.state_dict = state_dict
        self._net = None

    def _get_net(self, device: torch.device) -> nn.Module:
        if self._net is None:
            net = nn.Sequential(
                nn.Linear(self.in_dim, 160), nn.SiLU(), nn.Dropout(0.25),
                nn.Linear(160, 64), nn.SiLU(), nn.Dropout(0.15),
                nn.Linear(64, 1),
            ).to(device)
            net.load_state_dict({k: v.to(device) for k, v in self.state_dict.items()})
            net.eval()
            self._net = net
        return self._net

    def __getstate__(self):
        return {"in_dim": self.in_dim, "mu": self.mu, "sd": self.sd, "state_dict": self.state_dict}

    def __setstate__(self, state):
        self.in_dim = state["in_dim"]
        self.mu = state["mu"]
        self.sd = state["sd"]
        self.state_dict = state["state_dict"]
        self._net = None

    def __call__(self, X: np.ndarray) -> np.ndarray:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        net = self._get_net(device)
        Xs = np.clip((X - self.mu) / self.sd, -5.0, 5.0).astype(np.float32)
        preds = []
        with torch.no_grad():
            for s in range(0, len(Xs), 8192):
                preds.append(net(torch.tensor(Xs[s : s + 8192], device=device)).squeeze(-1).cpu().numpy())
        return np.concatenate(preds)


def train_ccc_mlp(X_tr: np.ndarray, y_tr: np.ndarray, X_va=None, y_va=None, epochs: int = 24):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mu = X_tr.mean(0)
    sd = np.maximum(X_tr.std(0), 1e-6)
    X_tr_s = np.clip((X_tr - mu) / sd, -5.0, 5.0).astype(np.float32)

    torch.manual_seed(42)
    net = nn.Sequential(
        nn.Linear(X_tr_s.shape[1], 160), nn.SiLU(), nn.Dropout(0.25),
        nn.Linear(160, 64), nn.SiLU(), nn.Dropout(0.15),
        nn.Linear(64, 1),
    ).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    dl = DataLoader(TensorDataset(torch.tensor(X_tr_s), torch.tensor(y_tr, dtype=torch.float32)), batch_size=256, shuffle=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * len(dl)), eta_min=1e-5)

    def loss_fn(pred, target):
        p = pred.squeeze(-1)
        cov = torch.mean((p - p.mean()) * (target - target.mean()))
        ccc = 2.0 * cov / (p.var(unbiased=False) + target.var(unbiased=False) + (p.mean() - target.mean()) ** 2 + 1e-8)
        return (1.0 - ccc) + 2.0 * torch.mean((p - target) ** 2)

    best_st, best_c = None, -1.0
    xt_va = torch.tensor(np.clip((X_va - mu) / sd, -5.0, 5.0).astype(np.float32), device=device) if X_va is not None else None
    for _ in range(epochs):
        net.train()
        for bx, by in dl:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            loss = loss_fn(net(bx), by)
            loss.backward()
            opt.step()
            sched.step()
        if xt_va is not None and y_va is not None:
            net.eval()
            with torch.no_grad():
                c = lin_ccc(y_va, net(xt_va).squeeze(-1).cpu().numpy())
                if c > best_c:
                    best_c = c
                    best_st = {k: v.cpu().clone() for k, v in net.state_dict().items()}
    if best_st is None:
        best_st = {k: v.cpu().clone() for k, v in net.state_dict().items()}
    return CCCMLPModel(X_tr_s.shape[1], mu, sd, best_st)


# ---------------------------------------------------------------------------
# Main End-to-End Pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exercise-dir", type=Path, default=FINAL_DIR.parent, help="Directory containing x_train_final.csv and x_test_final.csv")
    parser.add_argument("--retrain-all", action="store_true", help="Ignore cached FastText/lexicon artifacts in final/artifacts and retrain everything from zero")
    parser.add_argument("--workers", type=int, default=6, help="CPU worker count for parallel feature extraction")
    parser.add_argument("--copy-to-root", action="store_true", help="Also copy final/y_test_final.csv to exercise-dir/y_test_final.csv")
    args = parser.parse_args()

    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    retrain = args.retrain_all
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[Pipeline] Device={device} | Exercise dir={args.exercise_dir} | Retrain={retrain}", flush=True)

    te_meta_p = ARTIFACT_DIR / "te_meta_cache.parquet"
    intra_p = ARTIFACT_DIR / "intra_cache.npz"
    tr_subs_p = ARTIFACT_DIR / "tr_bridge_subs.parquet"
    te_shared_p = ARTIFACT_DIR / "te_shared_cache.parquet"
    vocab_en_p = ARTIFACT_DIR / "vocab_en.npz"
    vocab_fr_p = ARTIFACT_DIR / "vocab_fr.npz"
    en_aux_p = ARTIFACT_DIR / "en_aux_teachers.pkl"
    en_gru_p = ARTIFACT_DIR / "en_neural_gru.pt"
    en_cnn_p = ARTIFACT_DIR / "en_neural_cnn.pt"
    en_scores_p = ARTIFACT_DIR / "en_scores_cache.npz"
    bridge_p = ARTIFACT_DIR / "bridge_cache.npz"
    fr_gru_p = ARTIFACT_DIR / "fr_neural_gru.pt"
    fr_cnn_p = ARTIFACT_DIR / "fr_neural_cnn.pt"
    fr_pol_p = ARTIFACT_DIR / "fr_pol_tfidf.pkl"
    fr_scores_p = ARTIFACT_DIR / "fr_scores_cache.npz"

    # Lazy loaders so cached runs skip reading multi-GB CSVs and unused datasets
    state: dict = {"tr_df": None, "te_df": None, "res": None, "vocab_en": None, "vocab_fr": None, "subs": None}

    def get_tr_df() -> pd.DataFrame:
        if state["tr_df"] is None:
            t0 = time.time()
            state["tr_df"] = pd.read_csv(args.exercise_dir / "x_train_final.csv")
            print(f"[Data] Loaded train={state['tr_df'].shape} in {time.time()-t0:.1f}s", flush=True)
        return state["tr_df"]

    def get_te_df() -> pd.DataFrame:
        if state["te_df"] is None:
            t0 = time.time()
            state["te_df"] = pd.read_csv(args.exercise_dir / "x_test_final.csv")
            print(f"[Data] Loaded test={state['te_df'].shape} in {time.time()-t0:.1f}s", flush=True)
            if not te_meta_p.exists() or retrain:
                _atomic_to_parquet(state["te_df"][["id", "source", "log_n_words"]], te_meta_p)
        return state["te_df"]

    def get_open_res() -> dict:
        if state["res"] is None:
            ds = ensure_open_datasets()
            war = ds["war"]
            war_v = dict(zip(war["Word"].astype(str).str.lower(), (war["V.Mean.Sum"] - 1.0) / 8.0))
            war_a = dict(zip(war["Word"].astype(str).str.lower(), (war["A.Mean.Sum"] - 1.0) / 8.0))
            war_d = dict(zip(war["Word"].astype(str).str.lower(), (war["D.Mean.Sum"] - 1.0) / 8.0))
            vader_lex = {}
            with open(ds["vad_path"], encoding="utf-8") as fh:
                for line in fh:
                    parts = line.strip().split("\t")
                    if len(parts) >= 2:
                        vader_lex[parts[0]] = float(parts[1])
            ge_names = [line.strip() for line in (DATA_DIR / "goemotions" / "emotions.txt").read_text(encoding="utf-8").splitlines() if line.strip()]
            dair_names = ["sadness", "joy", "love", "anger", "fear", "surprise"]
            ge_a_weights = np.array([war_a.get("care" if w == "caring" else w, 0.5) for w in ge_names], dtype=np.float32)
            da_a_weights = np.array([war_a[w] for w in dair_names], dtype=np.float32)
            ge = ds["ge"]
            Y_ge = np.zeros((len(ge), 28), dtype=np.float32)
            for i, lbls in enumerate(ge["labels"].astype(str)):
                for k in lbls.split(","):
                    if k.strip().isdigit():
                        Y_ge[i, int(k.strip())] = 1.0
            state["res"] = {
                "ds": ds, "war_v": war_v, "war_a": war_a, "war_d": war_d,
                "vader_lex": vader_lex, "ge_a_weights": ge_a_weights, "da_a_weights": da_a_weights, "Y_ge": Y_ge,
            }
        return state["res"]

    def project_emotion_arousal(p_ge: np.ndarray, p_da: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        res = get_open_res()
        ge_a = (p_ge @ res["ge_a_weights"]) / np.maximum(p_ge.sum(axis=1), 1e-6)
        da_a = p_da @ res["da_a_weights"]
        return ge_a.astype(np.float32), da_a.astype(np.float32)

    # 1. Test metadata (cached to skip reading full x_test_final.csv when downstream stages are cached)
    if te_meta_p.exists() and not retrain:
        te_meta = pd.read_parquet(te_meta_p)
        print(f"[Data] Loaded cached test metadata ({len(te_meta):,} rows)", flush=True)
    else:
        te_df_full = get_te_df()
        te_meta = te_df_full[["id", "source", "log_n_words"]].copy()
        _atomic_to_parquet(te_meta, te_meta_p)

    te_en_mask = te_meta["source"].isin(["uk_commons", "us_congress"]).to_numpy()
    te_fr_mask = ~te_en_mask

    # 2. Module 1 & 2: Corpus-induced bilingual lexicons + intra-dataset enhancement
    if intra_p.exists() and not retrain:
        with np.load(intra_p) as z:
            comp_v_te = z["comp_v_te"]
            comp_a_te = z["comp_a_te"]
            comp_h_te = z["comp_h_te"]
            v_intra = z["v_intra"]
            a_intra = z["a_intra"]
        print("[Module 1-2] Loaded cached compositional + intra features", flush=True)
    else:
        tr_df_full = get_tr_df()
        te_df_full = get_te_df()
        lexicons = induce_or_load_lexicons(tr_df_full, retrain=retrain)
        te_langs = ["fr" if s in {"assemblee", "senat"} else "en" for s in te_meta["source"]]
        comp_v_te, comp_a_te, comp_h_te = score_compositional_chunks(te_df_full["clean_text"].fillna("").tolist(), te_langs, lexicons)
        v_intra, a_intra = build_intra_tabular_enhancement(tr_df_full, te_df_full, comp_v_te, comp_a_te, comp_h_te)
        _atomic_savez(intra_p, comp_v_te=comp_v_te, comp_a_te=comp_a_te, comp_h_te=comp_h_te, v_intra=v_intra, a_intra=a_intra)
        del lexicons
        gc.collect()

    def get_bridge_subs():
        if state["subs"] is None:
            if tr_subs_p.exists() and te_shared_p.exists() and not retrain:
                tr_subs = pd.read_parquet(tr_subs_p)
                te_shared = pd.read_parquet(te_shared_p)
                shared_cols = [c for c in te_shared.columns if c != "clean_text"]
                tr_en_sub = tr_subs[tr_subs["_group"] == "en"].drop(columns=["_group"]).reset_index(drop=True)
                tr_fr_sub = tr_subs[tr_subs["_group"] == "fr"].drop(columns=["_group"]).reset_index(drop=True)
                print(f"[Cache] Loaded cached bridge subsamples ({len(shared_cols)} shared cols)", flush=True)
            else:
                tr_df_full = get_tr_df()
                te_df_full = get_te_df()
                shared_cols = [
                    c for c in tr_df_full.columns
                    if c not in {"id", "clean_text", "date", "source"}
                    and not c.startswith("native_")
                    and not c.startswith("en_")
                ]
                sub_cols = ["source", "clean_text"] + shared_cols
                tr_en_sub = pd.concat([
                    tr_df_full.loc[tr_df_full["source"] == "uk_commons", sub_cols].sample(50000, random_state=42),
                    tr_df_full.loc[tr_df_full["source"] == "us_congress", sub_cols].sample(50000, random_state=42),
                ], ignore_index=True)
                tr_fr_sub = pd.concat([
                    tr_df_full.loc[tr_df_full["source"] == "assemblee", sub_cols].sample(75000, random_state=42),
                    tr_df_full.loc[tr_df_full["source"] == "senat", sub_cols].sample(75000, random_state=42),
                ], ignore_index=True)
                tr_subs = pd.concat([
                    tr_en_sub.assign(_group="en"),
                    tr_fr_sub.assign(_group="fr"),
                ], ignore_index=True)
                te_shared = te_df_full[["clean_text"] + shared_cols].copy()
                _atomic_to_parquet(tr_subs, tr_subs_p)
                _atomic_to_parquet(te_shared, te_shared_p)
            state["subs"] = (tr_en_sub, tr_fr_sub, te_shared, shared_cols)
        return state["subs"]

    def get_vocab(lang: str):
        key = f"vocab_{lang}"
        if state[key] is None:
            vp = vocab_en_p if lang == "en" else vocab_fr_p
            tok_fn = tok_en if lang == "en" else tok_fr
            if vp.exists() and not retrain:
                with np.load(vp) as z:
                    emb = z["emb"]
                    words = z["words"].tolist()
                enc = make_encoder_from_words(words, tok_fn, max_len=80)
                print(f"[FastText] Loaded cached {lang.upper()} vocab ({len(emb):,} tokens)", flush=True)
            else:
                res = get_open_res()
                ds = res["ds"]
                extra_en = pd.concat([ds["eb"]["text"], ds["ge"]["text"], ds["sst"]["text"], ds["tws"]["text"], ds["dair"]["text"], ds["npc"]["text"]]).fillna("").tolist()
                extra_fr = pd.concat([ds["allo_tr"]["review"], ds["fbr"]["text"]]).fillna("").tolist()
                ft_en, ft_fr = train_or_load_fasttext(get_tr_df(), get_te_df(), extra_en, extra_fr, retrain=retrain)
                _, _, te_shared, _ = get_bridge_subs()
                oov_en_texts = extra_en + te_shared.loc[te_en_mask, "clean_text"].fillna("").tolist()
                oov_fr_texts = extra_fr + ds["allo_te"]["review"].fillna("").tolist() + te_shared.loc[te_fr_mask, "clean_text"].fillna("").tolist()
                emb_en_m, words_en, enc_en_fn = build_vocab_and_encoder(ft_en, tok_en, max_len=80, extra_texts=oov_en_texts)
                emb_fr_m, words_fr, enc_fr_fn = build_vocab_and_encoder(ft_fr, tok_fr, max_len=80, extra_texts=oov_fr_texts)
                _atomic_savez(vocab_en_p, emb=emb_en_m, words=np.array(words_en, dtype=str))
                _atomic_savez(vocab_fr_p, emb=emb_fr_m, words=np.array(words_fr, dtype=str))
                state["vocab_en"] = (emb_en_m, enc_en_fn)
                state["vocab_fr"] = (emb_fr_m, enc_fr_fn)
                del ft_en, ft_fr, extra_en, extra_fr, oov_en_texts, oov_fr_texts
                gc.collect()
                return state[key]
            state[key] = (emb, enc)
        return state[key]

    # Drop full raw DataFrames if bridge subsamples are already cached
    if tr_subs_p.exists() and te_shared_p.exists() and not retrain:
        state["tr_df"] = None
        state["te_df"] = None
        gc.collect()

    # 3-6. English Auxiliary Experts, Neural Ensemble, EmoBank Teachers & Speech Scoring
    if en_scores_p.exists() and not retrain:
        with np.load(en_scores_p) as z:
            tr_en_v = z["tr_en_v"]
            tr_en_a = z["tr_en_a"]
            te_en_v = z["te_en_v"]
            te_en_a = z["te_en_a"]
            te_en_pol = z["te_en_pol"]
            te_en_emo_a = z["te_en_emo_a"]
        print("[EN Scorer] Loaded cached EN train/test speech scores", flush=True)
    else:
        res = get_open_res()
        ds = res["ds"]
        eb, ge, sst_df, tws_df, dair_df, npc_df = ds["eb"], ds["ge"], ds["sst"], ds["tws"], ds["dair"], ds["npc"]
        war_v, war_a, war_d, vader_lex, Y_ge = res["war_v"], res["war_a"], res["war_d"], res["vader_lex"], res["Y_ge"]
        emb_en, enc_en = get_vocab("en")
        tr_en_sub, _, te_shared, _ = get_bridge_subs()
        # Free raw DataFrames now that subsamples and vocabs exist
        state["tr_df"] = None
        state["te_df"] = None
        gc.collect()

        def pred_pol(vw, vc, m, texts):
            return m.predict(hstack([vw.transform(texts), vc.transform(texts)]).tocsr()).astype(np.float32)

        en_ckpt_ok = (
            not retrain
            and en_aux_p.exists()
            and en_gru_p.exists()
            and en_cnn_p.exists()
        )
        if en_ckpt_ok:
            sd_g = torch.load(en_gru_p, map_location=device, weights_only=True)
            sd_c = torch.load(en_cnn_p, map_location=device, weights_only=True)
            if sd_g["emb.weight"].shape[0] == len(emb_en) and sd_c["emb.weight"].shape[0] == len(emb_en):
                with open(en_aux_p, "rb") as fh:
                    en_pkg = pickle.load(fh)
                vw_sst, vc_sst, m_sst = en_pkg["sst"]
                vw_tws, vc_tws, m_tws = en_pkg["tws"]
                vw_nv, vc_nv, m_nv = en_pkg["nv"]
                vw_na, vc_na, m_na = en_pkg["na"]
                vw_ge, vc_ge, clf_ge = en_pkg["ge"]
                vw_da, vc_da, clf_da = en_pkg["da"]
                vw_eb, vc_eb = en_pkg["eb_vec"]
                en_teachers = en_pkg["en_teachers"]
                gru_en = MultiTaskBiGRU(emb_en, 3, True).to(device)
                gru_en.load_state_dict(sd_g)
                gru_en.eval()
                cnn_en = MultiTaskTextCNN(emb_en, 3, True).to(device)
                cnn_en.load_state_dict(sd_c)
                cnn_en.eval()
                print("[EN Models] Loaded cached EN TF-IDF, EmoBank teachers, and BiGRU/CNN", flush=True)
            else:
                en_ckpt_ok = False

        if not en_ckpt_ok:
            # 4. Train English Auxiliary TF-IDF Models
            t_aux = time.time()
            def fit_pol(texts, y, max_f=50000):
                vw = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=max_f, sublinear_tf=True, dtype=np.float32)
                vc = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=4, max_features=max_f, sublinear_tf=True, dtype=np.float32)
                X = hstack([vw.fit_transform(texts.fillna("")), vc.fit_transform(texts.fillna(""))]).tocsr()
                m = Ridge(alpha=2.0, solver="lsqr", tol=1e-4, max_iter=500).fit(X, y)
                return vw, vc, m

            vw_sst, vc_sst, m_sst = fit_pol(sst_df["text"], sst_df["polarity"].to_numpy())
            vw_tws, vc_tws, m_tws = fit_pol(tws_df["text"], tws_df["polarity"].to_numpy())
            vw_nv, vc_nv, m_nv = fit_pol(npc_df["text"], npc_df["V_true"].to_numpy())
            vw_na, vc_na, m_na = fit_pol(npc_df["text"], npc_df["A_true"].to_numpy())

            vw_ge = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=50000, sublinear_tf=True, dtype=np.float32)
            vc_ge = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5, max_features=40000, sublinear_tf=True, dtype=np.float32)
            clf_ge = OneVsRestClassifier(LogisticRegression(C=2.0, max_iter=300, solver="liblinear"), n_jobs=4)
            clf_ge.fit(hstack([vw_ge.fit_transform(ge["text"].fillna("")), vc_ge.fit_transform(ge["text"].fillna(""))]).tocsr(), Y_ge)

            vw_da = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=40000, sublinear_tf=True, dtype=np.float32)
            vc_da = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=4, max_features=40000, sublinear_tf=True, dtype=np.float32)
            clf_da = LogisticRegression(C=2.0, max_iter=400, solver="lbfgs")
            clf_da.fit(hstack([vw_da.fit_transform(dair_df["text"].fillna("")), vc_da.fit_transform(dair_df["text"].fillna(""))]).tocsr(), dair_df["label"].to_numpy())
            print(f"[EN Aux] Trained TF-IDF experts in {time.time()-t_aux:.1f}s", flush=True)

            def extract_en_all_features(texts: list[str]) -> np.ndarray:
                lex_f = extract_fast_en_features_parallel(texts, war_v, war_a, war_d, vader_lex, workers=args.workers)
                p_ge = clf_ge.predict_proba(hstack([vw_ge.transform(texts), vc_ge.transform(texts)])).astype(np.float32)
                p_da = clf_da.predict_proba(hstack([vw_da.transform(texts), vc_da.transform(texts)])).astype(np.float32)
                ge_a, da_a = project_emotion_arousal(p_ge, p_da)
                aux_f = np.column_stack([
                    pred_pol(vw_sst, vc_sst, m_sst, texts),
                    pred_pol(vw_tws, vc_tws, m_tws, texts),
                    pred_pol(vw_nv, vc_nv, m_nv, texts),
                    pred_pol(vw_na, vc_na, m_na, texts),
                    p_ge,
                    p_da,
                    ge_a,
                    da_a,
                ])
                return np.column_stack([lex_f, aux_f]).astype(np.float32)

            # 5. Train English Neural Ensemble (MultiTaskBiGRU + MultiTaskTextCNN) & HGBR+CCC-MLP Teacher
            eb_tr_m = eb["split"].isin(["train", "dev"]).to_numpy()
            eb_te_m = (eb["split"] == "test").to_numpy()
            eb_tr_only = (eb["split"] == "train").to_numpy()
            eb_dv_only = (eb["split"] == "dev").to_numpy()

            eb_ids = enc_en(eb["text"].fillna("").tolist())
            eb_y = eb[["V_true", "A_true", "D_true"]].to_numpy(dtype=np.float32)
            pol_ids = enc_en(pd.concat([sst_df["text"], tws_df["text"]], ignore_index=True).fillna("").tolist())
            pol_y = np.concatenate([sst_df["polarity"].to_numpy(), tws_df["polarity"].to_numpy()]).astype(np.float32)
            ge_ids = enc_en(ge["text"].fillna("").tolist())
            da_ids = enc_en(dair_df["text"].fillna("").tolist())
            npc_ids = enc_en(npc_df["text"].fillna("").tolist())
            npc_y = npc_df[["V_true", "A_true"]].to_numpy(dtype=np.float32)

            def train_en_neural(arch: str, train_mask, val_mask=None, epochs=6, pretrain_epochs=2):
                m = (MultiTaskBiGRU(emb_en, 3, True) if arch == "gru" else MultiTaskTextCNN(emb_en, 3, True)).to(device)
                opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=1e-2)
                dl_eb = DataLoader(SimpleTextDS(eb_ids[train_mask], eb_y[train_mask]), batch_size=128, shuffle=True)
                dl_pol = DataLoader(SimpleTextDS(pol_ids, pol_y), batch_size=256, shuffle=True)
                dl_ge = DataLoader(SimpleTextDS(ge_ids, Y_ge), batch_size=256, shuffle=True)
                dl_da = DataLoader(SimpleTextDS(da_ids, dair_df["label"].to_numpy()), batch_size=256, shuffle=True)
                dl_npc = DataLoader(SimpleTextDS(npc_ids, npc_y), batch_size=256, shuffle=True)
                n_aux_steps = max(len(dl_pol), len(dl_ge), len(dl_da), len(dl_npc))
                total_steps = pretrain_epochs * n_aux_steps + epochs * 3 * len(dl_eb)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps), eta_min=5e-5)
                bce, ce = nn.BCEWithLogitsLoss(), nn.CrossEntropyLoss()
                best_st, best_sc = None, -1.0

                it_p, it_g, it_d, it_n = iter(dl_pol), iter(dl_ge), iter(dl_da), iter(dl_npc)

                def next_aux():
                    nonlocal it_p, it_g, it_d, it_n
                    try: px, py = next(it_p)
                    except StopIteration: it_p = iter(dl_pol); px, py = next(it_p)
                    try: gx, gy = next(it_g)
                    except StopIteration: it_g = iter(dl_ge); gx, gy = next(it_g)
                    try: dx, dy = next(it_d)
                    except StopIteration: it_d = iter(dl_da); dx, dy = next(it_d)
                    try: nx, ny = next(it_n)
                    except StopIteration: it_n = iter(dl_npc); nx, ny = next(it_n)
                    return px, py, gx, gy, dx, dy, nx, ny

                # Auxiliary pre-training for full coverage across polarity, GoEmotions, DAIR, and NPC
                for _ in range(pretrain_epochs):
                    m.train()
                    for _ in range(n_aux_steps):
                        px, py, gx, gy, dx, dy, nx, ny = next_aux()
                        opt.zero_grad()
                        loss = (
                            0.5 * torch.mean((torch.sigmoid(m(px.to(device), "pol")) - py.to(device)) ** 2)
                            + 0.4 * bce(m(gx.to(device), "ge"), gy.to(device))
                            + 0.3 * ce(m(dx.to(device), "da"), dy.to(device).long())
                            + 0.3 * torch.mean((m(nx.to(device), "main")[:, :2] - ny.to(device)) ** 2)
                        )
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0)
                        opt.step()
                        sched.step()

                # Joint fine-tuning on EmoBank + persistent cycling of auxiliary tasks
                for _ in range(epochs):
                    m.train()
                    for _ in range(3):
                        for bx, by in dl_eb:
                            bx, by = bx.to(device), by.to(device)
                            px, py, gx, gy, dx, dy, nx, ny = next_aux()
                            opt.zero_grad()
                            loss = (
                                ccc_mse_loss(m(bx, "main"), by, 3)
                                + 0.4 * torch.mean((torch.sigmoid(m(px.to(device), "pol")) - py.to(device)) ** 2)
                                + 0.3 * bce(m(gx.to(device), "ge"), gy.to(device))
                                + 0.2 * ce(m(dx.to(device), "da"), dy.to(device).long())
                                + 0.1 * torch.mean((m(nx.to(device), "main")[:, :2] - ny.to(device)) ** 2)
                            )
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0)
                            opt.step()
                            sched.step()
                    if val_mask is not None:
                        m.eval()
                        with torch.no_grad():
                            pv = m(torch.tensor(eb_ids[val_mask], device=device), "main").cpu().numpy()
                            sc = lin_ccc(eb_y[val_mask, 0], pv[:, 0]) + lin_ccc(eb_y[val_mask, 1], pv[:, 1])
                            if sc > best_sc:
                                best_sc = sc
                                best_st = {k: v.cpu().clone() for k, v in m.state_dict().items()}
                if best_st is not None:
                    m.load_state_dict({k: v.to(device) for k, v in best_st.items()})
                m.eval()
                return m

            gru_val = train_en_neural("gru", eb_tr_only, eb_dv_only, epochs=6)
            cnn_val = train_en_neural("cnn", eb_tr_only, eb_dv_only, epochs=6)

            X_eb_all = extract_en_all_features(eb["text"].fillna("").tolist())
            vw_eb = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=45000, sublinear_tf=True, dtype=np.float32)
            vc_eb = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=45000, sublinear_tf=True, dtype=np.float32)
            X_eb_txt_tr = hstack([vw_eb.fit_transform(eb.loc[eb_tr_m, "text"].fillna("")), vc_eb.fit_transform(eb.loc[eb_tr_m, "text"].fillna(""))]).tocsr()
            X_eb_txt_te = hstack([vw_eb.transform(eb.loc[eb_te_m, "text"].fillna("")), vc_eb.transform(eb.loc[eb_te_m, "text"].fillna(""))]).tocsr()

            with torch.no_grad():
                x_eb_te_t = torch.tensor(eb_ids[eb_te_m], device=device)
                gru_te_vad = gru_val(x_eb_te_t, "main").cpu().numpy()
                cnn_te_vad = cnn_val(x_eb_te_t, "main").cpu().numpy()
            del gru_val, cnn_val

            en_teachers = {}
            for idx, axis_name in [(0, "Valence"), (1, "Arousal")]:
                y_tr, y_te = eb_y[eb_tr_m, idx], eb_y[eb_te_m, idx]
                oof_r = np.zeros(len(y_tr), dtype=np.float32)
                for ti, vi in KFold(n_splits=5, shuffle=True, random_state=42).split(X_eb_txt_tr):
                    oof_r[vi] = Ridge(alpha=1.5).fit(X_eb_txt_tr[ti], y_tr[ti]).predict(X_eb_txt_tr[vi])
                r_full = Ridge(alpha=1.5).fit(X_eb_txt_tr, y_tr)
                te_r = r_full.predict(X_eb_txt_te).astype(np.float32)

                X_tr_m = np.column_stack([X_eb_all[eb_tr_m], oof_r])
                X_te_m = np.column_stack([X_eb_all[eb_te_m], te_r])
                gb = HistGradientBoostingRegressor(max_iter=350, learning_rate=0.04, max_leaf_nodes=31, min_samples_leaf=30, l2_regularization=1.5, random_state=42).fit(X_tr_m, y_tr)
                sub_tr, sub_dv = (eb.loc[eb_tr_m, "split"].to_numpy() == "train"), (eb.loc[eb_tr_m, "split"].to_numpy() == "dev")
                mlp_val = train_ccc_mlp(X_tr_m[sub_tr], y_tr[sub_tr], X_tr_m[sub_dv], y_tr[sub_dv], epochs=26)
                mlp_full = train_ccc_mlp(X_tr_m, y_tr, epochs=22)

                nn_te = 0.55 * gru_te_vad[:, idx] + 0.45 * cnn_te_vad[:, idx]
                w_nn = 0.40 if idx == 0 else 0.22
                p_te = (1.0 - w_nn) * (0.50 * gb.predict(X_te_m) + 0.50 * mlp_val(X_te_m)) + w_nn * nn_te
                print(f"[EN EmoBank Test] {axis_name}: r={np.corrcoef(y_te, p_te)[0,1]:.4f}, CCC={lin_ccc(y_te, p_te):.4f}", flush=True)
                en_teachers[idx] = (r_full, gb, mlp_full, w_nn)

            gru_en = train_en_neural("gru", eb_tr_m, None, epochs=5)
            cnn_en = train_en_neural("cnn", eb_tr_m, None, epochs=5)

            _atomic_torch_save({k: v.cpu() for k, v in gru_en.state_dict().items()}, en_gru_p)
            _atomic_torch_save({k: v.cpu() for k, v in cnn_en.state_dict().items()}, en_cnn_p)
            _atomic_pickle_dump({
                "sst": (vw_sst, vc_sst, m_sst), "tws": (vw_tws, vc_tws, m_tws),
                "nv": (vw_nv, vc_nv, m_nv), "na": (vw_na, vc_na, m_na),
                "ge": (vw_ge, vc_ge, clf_ge), "da": (vw_da, vc_da, clf_da),
                "eb_vec": (vw_eb, vc_eb), "en_teachers": en_teachers,
            }, en_aux_p)

        # 6. Score English speeches (zero-truncation chunks, parallelized)
        ge_w_t = torch.tensor(res["ge_a_weights"], device=device)
        da_w_t = torch.tensor(res["da_a_weights"], device=device)

        def score_en_speeches(texts: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            ts = time.time()
            all_ch, sp_idx, ch_wt = [], [], []
            for i, t in enumerate(texts):
                for ch in split_chunks_no_trunc(t, max_words_per_chunk=58, max_chunks=None):
                    all_ch.append(ch); sp_idx.append(i); ch_wt.append(max(len(ch.split()), 1))
            uniq = list(set(all_ch))
            cmap = {c: idx for idx, c in enumerate(uniq)}
            uids = enc_en(uniq)

            gv, gp = np.empty((len(uniq), 2), dtype=np.float32), np.empty(len(uniq), dtype=np.float32)
            cv, cp = np.empty((len(uniq), 2), dtype=np.float32), np.empty(len(uniq), dtype=np.float32)
            g_emo_a, c_emo_a = np.empty(len(uniq), dtype=np.float32), np.empty(len(uniq), dtype=np.float32)
            with torch.no_grad():
                for s in range(0, len(uniq), 2048):
                    bx = torch.tensor(uids[s : s + 2048], device=device)
                    fg = gru_en.encode(bx)
                    gv[s : s + 2048] = gru_en.head_main(fg).cpu().numpy()[:, :2]
                    gp[s : s + 2048] = torch.sigmoid(gru_en.head_pol(fg).squeeze(-1)).cpu().numpy()
                    p_ge_g = torch.sigmoid(gru_en.head_ge(fg))
                    p_da_g = torch.softmax(gru_en.head_da(fg), dim=-1)
                    g_emo_a[s : s + 2048] = (0.5 * ((p_ge_g @ ge_w_t) / p_ge_g.sum(dim=1).clamp(min=1e-6)) + 0.5 * (p_da_g @ da_w_t)).cpu().numpy()

                    fc = cnn_en.encode(bx)
                    cv[s : s + 2048] = cnn_en.head_main(fc).cpu().numpy()[:, :2]
                    cp[s : s + 2048] = torch.sigmoid(cnn_en.head_pol(fc).squeeze(-1)).cpu().numpy()
                    p_ge_c = torch.sigmoid(cnn_en.head_ge(fc))
                    p_da_c = torch.softmax(cnn_en.head_da(fc), dim=-1)
                    c_emo_a[s : s + 2048] = (0.5 * ((p_ge_c @ ge_w_t) / p_ge_c.sum(dim=1).clamp(min=1e-6)) + 0.5 * (p_da_c @ da_w_t)).cpu().numpy()

            uv, ua, u_emo_a = np.empty(len(uniq), dtype=np.float32), np.empty(len(uniq), dtype=np.float32), np.empty(len(uniq), dtype=np.float32)
            lex_all = extract_fast_en_features_parallel(uniq, war_v, war_a, war_d, vader_lex, workers=args.workers)
            bs = 60000
            for s in range(0, len(uniq), bs):
                sub_t = uniq[s : s + bs]
                p_ge = clf_ge.predict_proba(hstack([vw_ge.transform(sub_t), vc_ge.transform(sub_t)])).astype(np.float32)
                p_da = clf_da.predict_proba(hstack([vw_da.transform(sub_t), vc_da.transform(sub_t)])).astype(np.float32)
                ge_a, da_a = project_emotion_arousal(p_ge, p_da)
                aux_f = np.column_stack([
                    pred_pol(vw_sst, vc_sst, m_sst, sub_t),
                    pred_pol(vw_tws, vc_tws, m_tws, sub_t),
                    pred_pol(vw_nv, vc_nv, m_nv, sub_t),
                    pred_pol(vw_na, vc_na, m_na, sub_t),
                    p_ge,
                    p_da,
                    ge_a,
                    da_a,
                ])
                xm_base = np.column_stack([lex_all[s : s + bs], aux_f]).astype(np.float32)
                xt = hstack([vw_eb.transform(sub_t), vc_eb.transform(sub_t)]).tocsr()

                r_v, gb_v, mlp_v, wn_v = en_teachers[0]
                xv = np.column_stack([xm_base, r_v.predict(xt).astype(np.float32)])
                tab_v = 0.50 * gb_v.predict(xv) + 0.50 * mlp_v(xv)
                nn_v = 0.55 * gv[s : s + bs, 0] + 0.45 * cv[s : s + bs, 0]
                pol_v = 0.55 * gp[s : s + bs] + 0.45 * cp[s : s + bs]
                uv[s : s + bs] = (1.0 - wn_v) * tab_v + wn_v * (0.78 * nn_v + 0.22 * pol_v)

                r_a, gb_a, mlp_a, wn_a = en_teachers[1]
                xa = np.column_stack([xm_base, r_a.predict(xt).astype(np.float32)])
                tab_a = 0.50 * gb_a.predict(xa) + 0.50 * mlp_a(xa)
                nn_a = 0.55 * gv[s : s + bs, 1] + 0.45 * cv[s : s + bs, 1]
                ua[s : s + bs] = (1.0 - wn_a) * tab_a + wn_a * nn_a
                u_emo_a[s : s + bs] = 0.50 * (0.55 * g_emo_a[s : s + bs] + 0.45 * c_emo_a[s : s + bs]) + 0.25 * ge_a + 0.25 * da_a

            mapped = np.array([cmap[c] for c in all_ch], dtype=np.int32)
            wts = np.asarray(ch_wt, dtype=np.float64)
            sidx = np.asarray(sp_idx, dtype=np.int32)
            n = len(texts)
            vn, an, pn, ean, wd = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
            np.add.at(vn, sidx, uv[mapped] * wts)
            np.add.at(an, sidx, ua[mapped] * wts)
            np.add.at(pn, sidx, (0.55 * gp + 0.45 * cp)[mapped] * wts)
            np.add.at(ean, sidx, u_emo_a[mapped] * wts)
            np.add.at(wd, sidx, wts)
            print(f"[EN Scorer] Scored {n:,} speeches ({len(uniq):,} unique chunks) in {time.time()-ts:.1f}s", flush=True)
            return (vn / wd).astype(np.float32), (an / wd).astype(np.float32), (pn / wd).astype(np.float32), (ean / wd).astype(np.float32)

        tr_en_v, tr_en_a, _, _ = score_en_speeches(tr_en_sub["clean_text"].fillna("").tolist())
        te_en_v, te_en_a, te_en_pol, te_en_emo_a = score_en_speeches(te_shared.loc[te_en_mask, "clean_text"].fillna("").tolist())
        _atomic_savez(en_scores_p, tr_en_v=tr_en_v, tr_en_a=tr_en_a, te_en_v=te_en_v, te_en_a=te_en_a, te_en_pol=te_en_pol, te_en_emo_a=te_en_emo_a)
        del gru_en, cnn_en, en_teachers
        gc.collect()

    # 7. Cross-Lingual Bridge (shared cross-lingual features, excluding native_* and en_*)
    if bridge_p.exists() and not retrain:
        with np.load(bridge_p) as z:
            br_te_en = {"Valence": z["br_te_en_V"], "Arousal": z["br_te_en_A"]}
            br_tr_fr = {"Valence": z["br_tr_fr_V"], "Arousal": z["br_tr_fr_A"]}
            br_te_fr = {"Valence": z["br_te_fr_V"], "Arousal": z["br_te_fr_A"]}
        print("[Bridge] Loaded cached cross-lingual bridge predictions", flush=True)
    else:
        tr_en_sub, tr_fr_sub, te_shared, shared_cols = get_bridge_subs()
        print(f"[Bridge] Using {len(shared_cols)} shared cross-lingual features", flush=True)
        X_br_tr = tr_en_sub[shared_cols].to_numpy(dtype=np.float32)
        X_br_te_en = te_shared.loc[te_en_mask, shared_cols].to_numpy(dtype=np.float32)
        X_br_te_fr = te_shared.loc[te_fr_mask, shared_cols].to_numpy(dtype=np.float32)
        X_br_tr_fr = tr_fr_sub[shared_cols].to_numpy(dtype=np.float32)
        uk_m, us_m = (tr_en_sub["source"] == "uk_commons").to_numpy(), (tr_en_sub["source"] == "us_congress").to_numpy()
        br_te_en, br_tr_fr, br_te_fr = {}, {}, {}
        for name, y_br in [("Valence", tr_en_v), ("Arousal", tr_en_a)]:
            p_us = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=30, random_state=42).fit(X_br_tr[uk_m], y_br[uk_m]).predict(X_br_tr[us_m])
            print(f"[Bridge UK->US] {name}: r={np.corrcoef(y_br[us_m], p_us)[0,1]:.4f}, CCC={lin_ccc(y_br[us_m], p_us):.4f}", flush=True)
            gb_full = HistGradientBoostingRegressor(max_iter=350, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=30, random_state=42).fit(X_br_tr, y_br)
            mlp_br = train_ccc_mlp(X_br_tr, y_br, epochs=22)
            br_te_en[name] = 0.55 * gb_full.predict(X_br_te_en) + 0.45 * mlp_br(X_br_te_en)
            br_tr_fr[name] = 0.55 * gb_full.predict(X_br_tr_fr) + 0.45 * mlp_br(X_br_tr_fr)
            br_te_fr[name] = 0.55 * gb_full.predict(X_br_te_fr) + 0.45 * mlp_br(X_br_te_fr)
        _atomic_savez(
            bridge_p,
            br_te_en_V=br_te_en["Valence"], br_te_en_A=br_te_en["Arousal"],
            br_tr_fr_V=br_tr_fr["Valence"], br_tr_fr_A=br_tr_fr["Arousal"],
            br_te_fr_V=br_te_fr["Valence"], br_te_fr_A=br_te_fr["Arousal"],
        )
        del X_br_tr, X_br_te_en, X_br_te_fr, X_br_tr_fr
        gc.collect()

    # 8. Native French Multi-Task BiGRU + TextCNN + TF-IDF Polarity (chunk-aligned distillation)
    if fr_scores_p.exists() and not retrain:
        with np.load(fr_scores_p) as z:
            fr_v_nn = z["fr_v_nn"]
            fr_a_nn = z["fr_a_nn"]
            fr_pol = z["fr_pol"]
        print("[FR Neural] Loaded cached FR speech scores", flush=True)
    else:
        emb_fr, enc_fr = get_vocab("fr")
        _, tr_fr_sub, te_shared, _ = get_bridge_subs()

        fr_ckpt_ok = not retrain and fr_gru_p.exists() and fr_cnn_p.exists() and fr_pol_p.exists()
        if fr_ckpt_ok:
            sd_fg = torch.load(fr_gru_p, map_location=device, weights_only=True)
            sd_fc = torch.load(fr_cnn_p, map_location=device, weights_only=True)
            if sd_fg["emb.weight"].shape[0] == len(emb_fr) and sd_fc["emb.weight"].shape[0] == len(emb_fr):
                gru_fr = MultiTaskBiGRU(emb_fr, 2, False).to(device)
                gru_fr.load_state_dict(sd_fg)
                gru_fr.eval()
                cnn_fr = MultiTaskTextCNN(emb_fr, 2, False).to(device)
                cnn_fr.load_state_dict(sd_fc)
                cnn_fr.eval()
                with open(fr_pol_p, "rb") as fh:
                    vw_fr_pol, clf_fr_pol = pickle.load(fh)
                print("[FR Models] Loaded cached FR BiGRU/CNN and TF-IDF polarity", flush=True)
            else:
                fr_ckpt_ok = False

        if not fr_ckpt_ok:
            ds = get_open_res()["ds"]
            allo_tr, allo_te, fbr_df = ds["allo_tr"], ds["allo_te"], ds["fbr"]
            fr_pol_texts = pd.concat([allo_tr["review"], fbr_df["text"]], ignore_index=True).fillna("").tolist()
            fr_pol_y = np.concatenate([allo_tr["label"].to_numpy(), fbr_df["label"].to_numpy()]).astype(np.float32)
            fr_pol_ids = enc_fr(fr_pol_texts)

            tr_fr_chunks, tr_fr_sp_chunks, tr_fr_sp_cdfs = [], [], []
            for t in tr_fr_sub["clean_text"].fillna(""):
                chs = split_chunks_no_trunc(t, max_words_per_chunk=58, max_chunks=None)
                tr_fr_sp_chunks.append(chs)
                wts = np.array([max(len(c.split()), 1) for c in chs], dtype=np.float64)
                tr_fr_sp_cdfs.append(np.cumsum(wts / wts.sum()))
                tr_fr_chunks.extend(chs)
            uniq_tr_fr = list(set(tr_fr_chunks))
            tr_fr_cmap = {c: idx for idx, c in enumerate(uniq_tr_fr)}
            tr_fr_chunk_ids = enc_fr(uniq_tr_fr)
            speech_chunk_indices = [np.array([tr_fr_cmap[c] for c in chs], dtype=np.int32) for chs in tr_fr_sp_chunks]
            fr_dist_y = np.column_stack([br_tr_fr["Valence"], br_tr_fr["Arousal"]]).astype(np.float32)
            print(f"[FR Distill] Prepared {len(uniq_tr_fr):,} unique training chunks for {len(tr_fr_sub):,} speeches", flush=True)

            def train_fr_neural(arch: str, epochs: int = 5):
                m = (MultiTaskBiGRU(emb_fr, 2, False) if arch == "gru" else MultiTaskTextCNN(emb_fr, 2, False)).to(device)
                opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=1e-2)
                dl_va = DataLoader(ChunkSampleTextDS(tr_fr_chunk_ids, speech_chunk_indices, tr_fr_sp_cdfs, fr_dist_y), batch_size=256, shuffle=True)
                dl_pol = DataLoader(SimpleTextDS(fr_pol_ids, fr_pol_y), batch_size=256, shuffle=True)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * len(dl_va)), eta_min=5e-5)
                bce = nn.BCEWithLogitsLoss()
                it_p = iter(dl_pol)
                for _ in range(epochs):
                    m.train()
                    for bx, by in dl_va:
                        bx, by = bx.to(device), by.to(device)
                        opt.zero_grad()
                        loss = ccc_mse_loss(m(bx, "main"), by, 2)
                        try: px, py = next(it_p)
                        except StopIteration: it_p = iter(dl_pol); px, py = next(it_p)
                        loss = loss + 0.5 * bce(m(px.to(device), "pol"), py.to(device))
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0)
                        opt.step()
                        sched.step()
                m.eval()
                return m

            gru_fr = train_fr_neural("gru", epochs=5)
            cnn_fr = train_fr_neural("cnn", epochs=5)

            allo_ids = enc_fr(allo_te["review"].fillna("").tolist())
            allo_y = allo_te["label"].to_numpy()
            with torch.no_grad():
                pa = np.concatenate([
                    (0.55 * torch.sigmoid(gru_fr(torch.tensor(allo_ids[s:s+2048], device=device), "pol"))
                     + 0.45 * torch.sigmoid(cnn_fr(torch.tensor(allo_ids[s:s+2048], device=device), "pol"))).cpu().numpy()
                    for s in range(0, len(allo_ids), 2048)
                ])
            acc_fr = ((pa >= 0.5) == allo_y).mean()
            print(f"[FR Neural] Allocine Test Acc (BiGRU+CNN) = {acc_fr:.4f}", flush=True)
            assert acc_fr > 0.85, f"French neural polarity check failed: {acc_fr}"

            vw_fr_pol = TfidfVectorizer(ngram_range=(1, 2), min_df=4, max_features=80000, sublinear_tf=True, dtype=np.float32)
            clf_fr_pol = LogisticRegression(C=2.0, max_iter=300, solver="liblinear").fit(vw_fr_pol.fit_transform(fr_pol_texts), fr_pol_y)

            _atomic_torch_save({k: v.cpu() for k, v in gru_fr.state_dict().items()}, fr_gru_p)
            _atomic_torch_save({k: v.cpu() for k, v in cnn_fr.state_dict().items()}, fr_cnn_p)
            _atomic_pickle_dump((vw_fr_pol, clf_fr_pol), fr_pol_p)

        fr_texts = te_shared.loc[te_fr_mask, "clean_text"].fillna("").tolist()
        all_ch_fr, sp_idx_fr, ch_wt_fr = [], [], []
        for i, t in enumerate(fr_texts):
            for ch in split_chunks_no_trunc(t, max_words_per_chunk=58, max_chunks=None):
                all_ch_fr.append(ch); sp_idx_fr.append(i); ch_wt_fr.append(max(len(ch.split()), 1))
        uniq_fr = list(set(all_ch_fr))
        cmap_fr = {c: idx for idx, c in enumerate(uniq_fr)}
        uids_fr = enc_fr(uniq_fr)

        g_va, c_va = np.empty((len(uniq_fr), 2), dtype=np.float32), np.empty((len(uniq_fr), 2), dtype=np.float32)
        g_pol, c_pol = np.empty(len(uniq_fr), dtype=np.float32), np.empty(len(uniq_fr), dtype=np.float32)
        with torch.no_grad():
            for s in range(0, len(uniq_fr), 2048):
                bx = torch.tensor(uids_fr[s : s + 2048], device=device)
                fg = gru_fr.encode(bx); g_va[s : s + 2048] = gru_fr.head_main(fg).cpu().numpy(); g_pol[s : s + 2048] = torch.sigmoid(gru_fr.head_pol(fg).squeeze(-1)).cpu().numpy()
                fc = cnn_fr.encode(bx); c_va[s : s + 2048] = cnn_fr.head_main(fc).cpu().numpy(); c_pol[s : s + 2048] = torch.sigmoid(cnn_fr.head_pol(fc).squeeze(-1)).cpu().numpy()
        tfidf_fr_pol = clf_fr_pol.predict_proba(vw_fr_pol.transform(uniq_fr))[:, 1].astype(np.float32)

        mapped_fr = np.array([cmap_fr[c] for c in all_ch_fr], dtype=np.int32)
        wts_fr = np.asarray(ch_wt_fr, dtype=np.float64)
        sidx_fr = np.asarray(sp_idx_fr, dtype=np.int32)
        n_fr = len(fr_texts)

        def pool_fr(arr):
            num, den = np.zeros(n_fr), np.zeros(n_fr)
            np.add.at(num, sidx_fr, arr[mapped_fr] * wts_fr)
            np.add.at(den, sidx_fr, wts_fr)
            return (num / den).astype(np.float32)

        fr_v_nn = 0.55 * pool_fr(g_va[:, 0]) + 0.45 * pool_fr(c_va[:, 0])
        fr_a_nn = 0.55 * pool_fr(g_va[:, 1]) + 0.45 * pool_fr(c_va[:, 1])
        fr_pol = 0.40 * pool_fr(g_pol) + 0.30 * pool_fr(c_pol) + 0.30 * pool_fr(tfidf_fr_pol)
        _atomic_savez(fr_scores_p, fr_v_nn=fr_v_nn, fr_a_nn=fr_a_nn, fr_pol=fr_pol)

    # 9. Final Synthesis + Cross-Lingual Offset Preservation + CCC Calibration Layer
    raw_v, raw_a = np.empty(len(te_meta), dtype=np.float32), np.empty(len(te_meta), dtype=np.float32)
    raw_v[te_en_mask] = 0.55 * zscore_vec(te_en_v) + 0.20 * zscore_vec(br_te_en["Valence"]) + 0.15 * zscore_vec(te_en_pol) + 0.10 * zscore_vec(comp_v_te[te_en_mask])
    raw_a[te_en_mask] = 0.50 * zscore_vec(te_en_a) + 0.22 * zscore_vec(br_te_en["Arousal"]) + 0.13 * zscore_vec(te_en_emo_a) + 0.15 * zscore_vec(comp_a_te[te_en_mask])
    raw_v[te_fr_mask] = 0.38 * zscore_vec(br_te_fr["Valence"]) + 0.32 * zscore_vec(fr_v_nn) + 0.22 * zscore_vec(fr_pol) + 0.08 * zscore_vec(comp_v_te[te_fr_mask])
    raw_a[te_fr_mask] = 0.45 * zscore_vec(br_te_fr["Arousal"]) + 0.35 * zscore_vec(fr_a_nn) + 0.20 * zscore_vec(comp_a_te[te_fr_mask])

    # Blend intra contextual fixes per language before restoring cross-lingual bridge offset
    comb_v = np.empty(len(te_meta), dtype=np.float32)
    comb_a = np.empty(len(te_meta), dtype=np.float32)
    for mask in (te_en_mask, te_fr_mask):
        comb_v[mask] = 0.90 * zscore_vec(raw_v[mask]) + 0.10 * zscore_vec(v_intra[mask])
        comb_a[mask] = 0.80 * zscore_vec(raw_a[mask]) + 0.20 * zscore_vec(a_intra[mask])

    # Gentle length-bin variance equalization (35% partial) within each language
    len_bins = pd.qcut(te_meta["log_n_words"], 5, labels=False, duplicates="drop").to_numpy()
    for arr in (comb_v, comb_a):
        for mask in (te_en_mask, te_fr_mask):
            for b in np.unique(len_bins):
                bm = mask & (len_bins == b)
                if bm.sum() < 2:
                    continue
                bsd = float(arr[bm].std(ddof=0))
                if bsd > 1e-6:
                    arr[bm] = arr[bm].mean() + (0.35 * (1.0 / bsd) + 0.65) * (arr[bm] - arr[bm].mean())

    # Restore natural EN vs FR mean/variance offset estimated by the clean cross-lingual bridge
    for axis_name, arr in [("Valence", comb_v), ("Arousal", comb_a)]:
        en_m, en_s = float(br_te_en[axis_name].mean()), float(br_te_en[axis_name].std(ddof=0))
        fr_m, fr_s = float(br_te_fr[axis_name].mean()), float(br_te_fr[axis_name].std(ddof=0))
        arr[te_en_mask] = en_m + en_s * zscore_vec(arr[te_en_mask])
        arr[te_fr_mask] = fr_m + fr_s * zscore_vec(arr[te_fr_mask])
        print(
            f"[Calibration] {axis_name} bridge offset: "
            f"EN(mean={en_m:.4f}, sd={en_s:.4f}) vs FR(mean={fr_m:.4f}, sd={fr_s:.4f})",
            flush=True,
        )

    # Exact Calibration Layer: Valence (mean=0.5, sd=0.1), Arousal (mean=0.5, sd=0.1)
    final_v = calibrate_ccc(comb_v, TARGET_VALENCE_MEAN, TARGET_VALENCE_SD)
    final_a = calibrate_ccc(comb_a, TARGET_AROUSAL_MEAN, TARGET_AROUSAL_SD)

    out_path = FINAL_DIR / "y_test_final.csv"
    sub = pd.DataFrame({"id": te_meta["id"], "valence_chunks_weighted_mean": final_v, "arousal_chunks_weighted_mean": final_a})
    sub.to_csv(out_path, index=False, encoding="utf-8", lineterminator="\n", float_format="%.9g")

    if args.copy_to_root:
        shutil.copy2(out_path, args.exercise_dir / "y_test_final.csv")

    v_sd = float(np.std(final_v, ddof=0))
    a_sd = float(np.std(final_a, ddof=0))
    print(
        f"\nSaved {out_path} ({len(sub):,} rows) in {time.time()-t_start:.1f}s\n"
        f"  Valence: mean={final_v.mean():.5f}, pop_sd={v_sd:.5f}, range=[{final_v.min():.4f}, {final_v.max():.4f}]\n"
        f"  Arousal: mean={final_a.mean():.5f}, pop_sd={a_sd:.5f}, range=[{final_a.min():.4f}, {final_a.max():.4f}]",
        flush=True,
    )


if __name__ == "__main__":
    main()
