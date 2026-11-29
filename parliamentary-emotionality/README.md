# The language of parliament

Hi!ckathon 2026 · Team 53

**Research question:** What are the notable differences in emotionality between parliaments, and what do the companion measures reveal about context and vocabulary?

The analysis covers the Assemblée nationale, Sénat, UK House of Commons, and the US Congress source. It answers the research question about transcript wording with date-separated validation, common-support standardization, a lexical masking study, and a within-Commons comparison using official Hansard debate sections.

## Presentation and paper

- [Web presentation](site/dist/index.html). Open the file in a browser. Use the chapter navigation, previous/next buttons, or arrow keys. The Context section contains three evidence tabs.
- [Offline presentation bundle](output/parliamentary-emotionality-web.zip). Unzip it and open `index.html`. It includes all charts, the PDF, and aggregate CSVs.
- [White paper](output/pdf/parliamentary-emotionality.pdf). Includes the design, estimates, uncertainty, five figures, and limitations.
- [Aggregate analysis results](output/results/results.json) and [contrast CSV](output/results/contrasts.csv).

## Reproduce from the supplied data

Run from this directory with Python 3.10+ and Poppler’s `pdftoppm` on the path. The project expects the organizer’s `x_train_final.csv`, `x_test_final.csv`, and `dictionnaire_thematiques_parlement.xlsx` under `../data/`. It also reads the local NRC VAD archives under `../data/external/`. Version 2.1 is required; version 1 enables the original-French sensitivity check.

```sh
python -m pip install -r requirements.txt
python analyze.py --data ../data
python hansard_context.py --data ../data --match-map replication/hansard_join.csv --out output/results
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
- `output/results/estimates.csv` contains standardized source means. `contrasts.csv` contains signed within-language contrasts, with France defined as Assemblée minus Sénat and English as Congress minus Commons. `strata.csv` gives the common weights. Fractions and 0–1 scores are stored unscaled.
- `score_v2` is the NRC v2.1 reconstruction of the positive, high-arousal word share. `score_mask` removes only the title token in explicit address forms. `score_no_titles` removes “speaker” and “president” in every context as a broader sensitivity check.
- The Hansard results compare PMQs with departmental oral questions in 36 matched Wednesday sittings in 2018. The two specifications use different weighting. Estimates are descriptive of the matched contributions.
- The project reports lexical tone and activation. It uses no official emotion labels. Raw transcripts and lexicon archives are excluded from the web bundle.

## Sources

- Hi!ckathon 2026 supplied corpus and companion dictionaries.
- [NRC Valence, Arousal and Dominance Lexicon](https://saifmohammad.com/WebPages/nrc-vad.html), versions 1 and 2.1.
- [UK Parliament Hansard API](https://hansard-api.parliament.uk/swagger/ui/index). Contains Parliamentary information licensed under the Open Parliament Licence v3.0. [Licence](https://www.parliament.uk/site-information/copyright-parliament/open-parliament-licence/)
- [Osnabrügge, Hobolt and Rodon, *Playing to the Gallery*](https://doi.org/10.1017/S0003055421000356).
- [Cochrane et al., *The Automatic Analysis of Emotion in Political Speech Based on Transcripts*](https://doi.org/10.1080/10584609.2021.1952497).
