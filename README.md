# Bilingual Speech Valence & Arousal Prediction Pipeline (`final/`)

Self-contained pipeline predicting continuous **Valence** (`valence_chunks_weighted_mean`) and **Arousal** (`arousal_chunks_weighted_mean`) in `[0, 1]` for all `372,812` test speeches in `x_test_final.csv`, using zero pretrained models.

Link to the website for part 2 of the project: [Parliamentary Emotionality](https://adamchgour.github.io/parliamentary-emotionality/)

## Contents
- `run_pipeline.py` — Complete standalone script (runs from scratch with `--retrain-all`, or reuses cached scratch Word2Vec/lexicons in `final/artifacts/`).
- `data/` — Local open affect/sentiment datasets (`emobank.csv`, `warriner.csv`, `vader_lexicon.txt`, `goemotions/`, `sst5.parquet`, `tweeteval_sentiment.parquet`, `dair_emotion.parquet`, `npc_va.parquet`, `allocine_*.parquet`, `french_book_reviews_150k.parquet`).
- `artifacts/` — In-domain 128D Word2Vec models (`w2v_en_128.model`, `w2v_fr_128.model`) and clean corpus-induced bilingual lexicons (`clean_lexicon_en.parquet`, `clean_lexicon_fr.parquet`), all trained from scratch on `x_train_final.csv` / `x_test_final.csv` + `data/`.
- `requirements.txt` — Python dependencies.

## How to Run

From the repository root (containing `x_train_final.csv` and `x_test_final.csv`), or from `final/`:

```bash
python final/run_pipeline.py
```

To force retraining Word2Vec embeddings and induced bilingual lexicons completely from scratch (ignoring `final/artifacts/`):

```bash
python final/run_pipeline.py --retrain-all
```

Output is written to `final/y_test_final.csv` (and also copied to `y_test_final.csv` in the parent workspace root if desired via `--copy-to-root`).