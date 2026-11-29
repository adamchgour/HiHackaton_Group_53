# The language of parliament

Hi!ckathon 2026 · Team 53

**Research question:** What are the notable differences in emotionality between parliaments, and what do the companion measures reveal about context and vocabulary?

The analysis covers transcripts from Italy’s Camera dei deputati, the French Assemblée nationale and Sénat, the UK House of Commons, and US Congress. We compare average activation and the most activating words, then test how formal address and debate topics change the picture.

## Presentation and paper

- [Web presentation](site/dist/index.html). Open it in a browser and scroll through the comparison, word choice, and Italian debate topics.
- [Offline presentation bundle](output/parliamentary-emotionality-web.zip). Unzip it and open `index.html`. It includes all charts, the PDF, and aggregate CSVs.
- [White paper](output/pdf/parliamentary-emotionality.pdf). One page with the main comparison, findings, and methods.
- [Aggregate analysis results](output/results/results.json), [contrast CSV](output/results/contrasts.csv), and [Italian topic estimates](output/results/italian_topics.csv).
- [Four country scripts for the three-minute video](output/video/speeches.txt).

## Reproduce from the supplied data

Run from this directory with Python 3.10+ and Poppler’s `pdftoppm` on the path. The project expects `x_train_final.csv`, `x_test_final.csv`, `x_Italia.csv`, and `dictionnaire_thematiques_parlement.xlsx` under `../data/`. It reads the NRC VAD archives under `../data/external/`. Version 2.1 is required. Version 1 enables the original-language sensitivity checks in French and Italian.

```sh
python -m pip install -r requirements.txt
python analyze.py --data ../data
python hansard_context.py --data ../data --match-map replication/hansard_join.csv --out output/results
python debate_model.py --data ../data
python build.py
```

The main scan reads the large CSVs in chunks. The offline Hansard command reuses the ID-only exact-match manifest and recomputes the estimates from the supplied CSVs. To rebuild the joins from the official API, use this command.

```sh
python hansard_context.py --data ../data --cache /path/to/hansard-cache --fetch --out output/results
```

The research files never need to be served to present the web deck. For a local server, serve only the static presentation directory.

```sh
python -m http.server 8000 --bind 127.0.0.1 --directory site/dist
```

## Reading the results

- Common support uses 2008–2018, at least ten words and five NRC hits, and year × native-length × lexicon-coverage cells. The discovery cohort defines the reference weights. The hash partitions calendar dates globally. This is a retrospective robustness check after the exploratory pilot.
- `output/results/estimates.csv` contains standardized source means. In `contrasts.csv`, France means Assemblée minus Sénat, English means Congress minus Commons, and Italy means Camera minus US Congress. `strata.csv` gives the common weights. Fractions and 0–1 scores are stored unscaled.
- The emotion profile adds mean NRC dominance and the change in nonneutral word density between the opening and closing thirds of an excerpt. The threshold is greater than 0.10 from neutral valence. The results also include both densities and the average length of contiguous runs of such words.
- The website’s Style section compares supplied sentence, punctuation, pronoun, confrontation, and negation measures on the same reference weights. Quotation marks include apostrophes, and the pronoun and framing measures use English renderings.
- The expandable distribution views display the team’s supplied exploratory violin plots. The full images are in `site/dist/assets/`, with sampling and weighting for those images unverified.
- Italy is included in the main weights and sample. The Italy topic check compares immigration and asylum with public finance using the Italian columns of the supplied topic dictionary. Three sample matches to Camera records verify the provenance of those excerpts. The file has no source or ID field. The supplied applause cue stays zero throughout Italy despite the presence of `applausi`, so the source result omits the Italian applause cue and bilingual address cue.
- `score_v2` is the NRC v2.1 reconstruction of the positive, high-arousal word share. `score_mask` removes only the title token in explicit address forms. `score_no_titles` removes “speaker” and “president” in every context as a broader sensitivity check.
- The Hansard results compare PMQs with departmental oral questions in 36 matched Wednesday sittings in 2018. The two specifications use different weighting. Estimates are descriptive of the matched contributions.
- `debate_model.py` trains a TF-IDF logistic regression to classify the two official debate formats. It uses one excerpt per matched contribution, masks explicit format cues, and holds out complete sittings across six folds. It compares balanced accuracy and ROC AUC with a length-and-coverage baseline. The paired interval resamples held-out predictions by sitting date. Model scores describe format classification on the matched 2018 subset.
- The project reports lexical tone and activation. It uses no official emotion labels. Raw transcripts and lexicon archives are excluded from the web bundle.

## Sources

- Hi!ckathon 2026 supplied corpus and companion dictionaries.
- Official Camera dei deputati transcripts for [1 February 2012](https://documenti.camera.it/_dati/leg16/lavori/stenografici/sed580/SINTERO.pdf#page=47), [11 February 2015](https://documenti.camera.it/leg17/resoconti/assemblea/html/sed0375/stenografico.htm), and [28 October 2020](https://documenti.camera.it/leg18/resoconti/assemblea/html/sed0417/stenografico.htm).
- [NRC Valence, Arousal and Dominance Lexicon](https://saifmohammad.com/WebPages/nrc-vad.html), versions 1 and 2.1.
- [UK Parliament Hansard API](https://hansard-api.parliament.uk/swagger/ui/index). Contains Parliamentary information licensed under the Open Parliament Licence v3.0. [Licence](https://www.parliament.uk/site-information/copyright-parliament/open-parliament-licence/)
- [Osnabrügge, Hobolt and Rodon, *Playing to the Gallery*](https://doi.org/10.1017/S0003055421000356).
- [Cochrane et al., *The Automatic Analysis of Emotion in Political Speech Based on Transcripts*](https://doi.org/10.1080/10584609.2021.1952497).
