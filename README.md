# HiHackaton_Group_53

## Parliamentary emotionality project

The [analysis project](parliamentary-emotionality/README.md) contains the reproducible pipeline, plots, web presentation, and white paper. The organizer datasets and local lexicon archives are read from `data/`.

## Label-free emotion benchmark

Run the benchmark with Python 3, NumPy and pandas. The default run uses the local CSVs and requires no downloads, human ratings, or leaderboard feedback.

```sh
python -m pip install numpy pandas
python emotion_benchmark.py
```

The script streams the train and test CSVs and draws reproducible, source-balanced samples. By default it fits separate English and French word embeddings on 15,000 excerpts per source and evaluates 500 test excerpts per source. It reads only the relevant CSV columns. See `python emotion_benchmark.py --help` for sample sizes and paths.

| Method | What it measures |
| --- | --- |
| `provided_nrc` | The two supplied NRC means on the original held-out excerpts. |
| `parliament_ppmi` | Mean word scores from positive pointwise mutual information (PPMI) embeddings fitted on training text. Each word is scored against opposite seed sets for valence and textual arousal. |
| `chunked_ppmi` | Pools the same embeddings over short sentence groups and applies a local negation rule to valence. |
| `local_nrc` | Optional NRC means recomputed from raw text, including the edited test cases. Pass four-column VAD TSVs with `--nrc-en` and/or `--nrc-fr`. |
| `frozen_encoder` | Optional multilingual sentence embeddings scored against French and English anchor passages. Install `sentence-transformers` and pass a local model directory with `--encoder`. |

The dataset does not specify the tokenization and lookup rules behind the supplied NRC means. Treat `local_nrc` as an independently computed comparison. This optional comparison uses the NRC VAD Lexicon created by Saif M. Mohammad at the National Research Council Canada. Obtain it from the [NRC VAD homepage](https://saifmohammad.com/WebPages/nrc-vad.html) under the applicable terms.

### Reports

The run writes reports to `data/emotion_benchmark/` by default.

- `behavior_summary.csv` gives pass rates by method, language, dimension, and test family. Each pair has a predefined expected change. Directional tests require an increase of at least 0.1 held-out standard deviations. Invariance tests allow an absolute change up to 0.1 standard deviations. Pairs with missing scores count in the denominator, and the scored count is reported separately.
- `behavior_pairs.csv` contains the individual pairs, scores, and results. The suite checks valence, negation, activation within positive and negative text, whitespace, and neutral speaker headers. The provided NRC columns cover original excerpts only.
- `corpus_diagnostics.csv` reports coverage, score spread, Spearman correlations with word count and exclamation marks, and stability under alternate seeds or sentence chunk sizes where applicable.
- `heldout_scores.csv` gives scores by held-out excerpt ID. These are sample diagnostics on each method's own scale.

Compare each dimension and test family before deciding which scorer to use. Behavioral tests measure whether the scores respond as intended to controlled changes. The results do not estimate accuracy or CCC on real excerpts. In this benchmark, arousal means activation expressed in the transcript.

Methods are adapted from [CheckList](https://aclanthology.org/2020.acl-main.442/), [Cochrane et al. on parliamentary transcripts](https://doi.org/10.1080/10584609.2021.1952497), and [Lucy et al. on contextual semantic axes](https://aclanthology.org/2022.emnlp-main.228/).

## Submission from public ratings

Train two ridge regressors from scratch with writer-perspective ratings from [EmoBank](https://github.com/JULIELab/EmoBank). The training and prediction code uses the same French and English lexical and stylistic features, including valence and arousal summaries, negation, and punctuation. The [NRC VAD lexicon](https://saifmohammad.com/WebPages/nrc-vad.html) supplies word ratings. French word scores come from the translated entries in NRC v1. [Lexique383](https://openlexicon.fr/datasets-info/Lexique383/README-Lexique.html) maps inflected French forms to their lemmas when the exact form is missing from NRC. No pretrained model or GloVe embeddings are required.

From this folder, run:

```sh
python -m pip install numpy pandas
python train_submission.py --download
```

`--download` fetches missing public inputs into `data/external/`. With those files already present, use `python train_submission.py`. The run writes `data/submission.csv` with every test ID in the template's order and prints held-out EmoBank CCC and French and English behavioral checks.

The script splits EmoBank by document to avoid evaluating on sentences from the same documents used for model fitting. It selects ridge regularization and the blend with the raw lexical score on the development split, separately for each target. The fitted-model share is capped at 75% by default to leave some weight on the lexical baseline when transferring across domains. The script reduces the model share for short lexical matches and pools features from chunks with a maximum of 48 words, weighting by chunk length.

The output uses the public ratings' scale mapped to `[0, 1]`. EmoBank scores and behavioral pass rates do not establish challenge CCC. French predictions transfer through the shared features and translated lexicon. French validation in this script is behavioral.

## Parliamentary arousal benchmark

Run `python parliamentary_arousal.py --download` with NumPy and pandas. With the public inputs already downloaded, omit `--download`. The script writes its evaluation reports to `data/parliamentary_arousal/`.

The benchmark compares raw and calibrated NRC mean arousal with three ridge models fitted from scratch. The first adds lexical arousal distribution and intensity cues. The second adds speech-style features. The third also adds soft membership in clusters fitted on a balanced sample of the four unlabeled parliamentary sources. Clustering uses language-standardized style features and excludes NRC, exclamation marks, source and raw length. Cluster profiles report source and length afterward.

- The [Canadian replication data](https://github.com/ccochrane/emotionTranscripts) supply excerpts and existing text activation ratings. Predictions are evaluated on held-out sitting dates and, separately, held-out speakers. Feature penalties and calibration are selected using grouped splits within training folds.
- The Canadian French-transfer test fits on original English excerpts and predicts from French floor texts. Its reference ratings are based on the corresponding English translations. The [IDEST French texts](https://osf.io/9tga3/) add a separate test with native French ratings on narratives.
- `metrics.csv` reports CCC, Pearson correlation, and RMSE. `paired_ccc_deltas.csv` reports grouped bootstrap intervals for paired differences on the Canadian out-of-fold predictions. These intervals resample the evaluated groups and do not refit the models. `question_breakdown.csv` separates passages with and without a question mark on held-out dates. `cluster_profiles.csv`, `cluster_stability.csv`, and `cluster_error.csv` help inspect the clustering. `text_video_agreement.csv` compares the two rating modalities where both are available.

The models predict activation as inferred from wording. This benchmark uses existing public ratings, no pretrained models, and no challenge submissions.

Run `python check_challenge_arousal.py` to inspect transfer to the challenge data. It fits on original English Canadian excerpts, evaluates on held-out dates and speakers, and scores every challenge excerpt. It compares two speech-style variants that omit question marks. One also omits exclamation count and raw length. The reports in `data/challenge_arousal_check/` include the raw predictions, a global rescaling to the NRC mean and spread, and per-chamber diagnostics. These are offline reports.

After that check, run `python adjust_arousal.py` to export a conservative arousal candidate. Within each chamber and word-count band, the script adds the part of the style score uncorrelated with NRC, then maps the new ranking back to the original NRC values. Each band retains exactly the same arousal distribution. The default adjustment strength is 0.20. The script also evaluates strengths 0.10 and 0.20 offline and writes reports alongside the candidate to `data/arousal_adjustment/`.

Run `python aligned_english_arousal.py` for the experiment based on the organizers' English feature dictionary. In addition to the Canadian replication data, put the [NRC VAD v2.1 archive](https://saifmohammad.com/WebPages/nrc-vad.html) in `data/external/NRC-VAD-Lexicon-v2.1.zip`. The script checks how closely reconstructed features match supplied features on original English excerpts, trains on the Canadian English renderings, and applies the fitted coefficients to supplied challenge features. Reports go to `data/aligned_english_arousal/`. The Canadian ratings are external proxy labels. The script writes offline scores for comparison.

Run `python cross_corpus_arousal.py` to compare NRC mean, NRC mean plus the supplied upper-decile feature, and Canadian/EmoBank regressors with and without length controls. It uses the same v2.1 inputs and adds EmoBank and IDEST. The external French check uses the released English renderings and the original French arousal ratings. IDEST ratings are reserved for evaluation. Reports and offline challenge scores go to `data/cross_corpus_arousal/`.

## Pairwise arousal model

Run `python pairwise_arousal.py` with NumPy and pandas. It reads `x_train_final.csv` and the same local NRC and Lexique383 files used by `train_submission.py`. To fetch missing inputs, see the download instructions above. Reports and fitted coefficients go to `data/pairwise_arousal/`.

Bilingual rules identify likely activated and calmer passages. Matching uses TF-IDF fitted from the unlabeled corpus and requires the same chamber, topic overlap, comparable length, and similar NRC valence. The model fits logistic regression on the feature difference between the two passages. It uses no pretrained models or external excerpt ratings for fitting. The masked version removes the phrases used to generate the preferences before feature extraction. Both versions omit punctuation and raw length as features.

- `training_pairs.csv` records matched IDs, rule families, similarity, and matching statistics.
- `pair_validation.csv` measures whether the predicted order agrees with the rule-generated order when holding out a chamber or rule family. Training excludes any excerpt appearing in that evaluation split.
- `external_metrics.csv` compares the models with NRC mean and a lexical peak baseline on the local Canadian and IDEST datasets, when available. These ratings are used for evaluation only. Predictions are aligned to the training NRC mean and standard deviation before evaluating CCC.
- `behavior.csv` reports directional and formatting checks. Some behavioral examples use phrases related to the rules, so use the external benchmarks to assess transfer.
- `models.json` records the fitted coefficients, input scaling, and output calibration.

To export the fitted full ranker, run `python pairwise_arousal.py --submission`. It uses the saved NRC-scale calibration for arousal and copies the supplied NRC valence scores into `data/submission_pairwise_arousal.csv` in template order. If the saved model is missing, the command trains it first.
