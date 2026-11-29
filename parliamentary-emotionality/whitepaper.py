"""Build the Hi!ckathon white paper from the analysis outputs."""

import argparse
import csv
import json
from pathlib import Path

from reportlab.graphics import renderPDF
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import (
    Flowable, HRFlowable, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer,
    Table, TableStyle,
)

import figures


ROOT = Path(__file__).resolve().parent
GREEN = colors.HexColor("#225b47")
INK = colors.HexColor("#152b22")
MUTED = colors.HexColor("#4c5b52")
LINE = colors.HexColor("#d4dbd1")
LIGHT = colors.HexColor("#eef1ea")
WIDTH = A4[0] - 100
SOURCES = {
    "assemblee": "Assemblée nationale", "senat": "Sénat",
    "uk_commons": "UK House of Commons", "us_congress": "US Congress",
}
TITLE = "The language of parliament"
SUBTITLE = "Emotional wording, debate format, and formal address across four sources"
STYLES = {
    "label": ParagraphStyle("Label", fontName="Helvetica-Bold", fontSize=9.5, leading=12,
                              textColor=GREEN, spaceAfter=7),
    "cover": ParagraphStyle("Cover", fontName="Times-Roman", fontSize=53, leading=53,
                              textColor=INK, spaceAfter=12),
    "subtitle": ParagraphStyle("Subtitle", fontName="Helvetica", fontSize=17, leading=24,
                                textColor=MUTED, spaceAfter=20),
    "title": ParagraphStyle("Title", fontName="Times-Roman", fontSize=33, leading=35,
                              textColor=INK, spaceAfter=10),
    "head": ParagraphStyle("Head", fontName="Times-Roman", fontSize=18, leading=21.5,
                             textColor=INK, spaceBefore=9, spaceAfter=4),
    "body": ParagraphStyle("Body", fontName="Helvetica", fontSize=10.4, leading=14.6,
                             textColor=INK, spaceAfter=7, allowWidows=0, allowOrphans=0),
    "caption": ParagraphStyle("Caption", fontName="Helvetica", fontSize=8.6, leading=11.6,
                                textColor=MUTED, spaceBefore=5, spaceAfter=7),
    "ref": ParagraphStyle("Reference", fontName="Helvetica", fontSize=9.4, leading=13.0,
                            textColor=INK, spaceAfter=6),
    "table": ParagraphStyle("Table", fontName="Helvetica", fontSize=9.1, leading=12,
                              textColor=INK, alignment=TA_LEFT),
    "number": ParagraphStyle("Number", fontName="Helvetica", fontSize=9.1, leading=12,
                               textColor=INK, alignment=TA_RIGHT),
}


class VectorFigure(Flowable):
    def __init__(self, drawing, relative_width=1):
        super().__init__()
        self.drawing = drawing
        self.width = WIDTH * relative_width
        self.hAlign = "CENTER"
        self.scale_factor = self.width / drawing.width
        self.height = drawing.height * self.scale_factor

    def draw(self):
        self.canv.saveState()
        self.canv.scale(self.scale_factor, self.scale_factor)
        renderPDF.draw(self.drawing, self.canv, 0, 0)
        self.canv.restoreState()


def para(value, style="body"):
    return Paragraph(value, STYLES[style])


def score(value):
    return f"{value:+.4f}".replace("-", "−")


def pp(value, decimals=2):
    return f"{100 * value:+.{decimals}f}".replace("-", "−")


def ci(stats, fmt=score):
    return f"{fmt(stats['value'])} [{fmt(stats['low'])}, {fmt(stats['high'])}]"


def rule():
    return HRFlowable(width="100%", thickness=.75, color=LINE,
                      spaceBefore=8, spaceAfter=10)


def head(label, title):
    return [para(label.upper(), "label"), para(title, "title")]


def figure(draw, caption, relative_width=1):
    return KeepTogether([VectorFigure(draw, relative_width), para(caption, "caption")])


def table(rows, widths, numeric=None):
    numeric = numeric or set()
    cells = [
        [para(str(cell), "number" if i in numeric else "table") for i, cell in enumerate(row)]
        for row in rows
    ]
    tab = Table(cells, colWidths=[WIDTH * w for w in widths], hAlign="LEFT", repeatRows=1)
    tab.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), LIGHT),
        ("LINEBELOW", (0, 0), (-1, 0), .7, LINE),
        ("LINEBELOW", (0, 1), (-1, -1), .35, LINE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    return tab


def get_hansard(path):
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return {
        (row["method"], row["measure"]): {
            "value": float(row["estimate"]), "low": float(row["lower"]), "high": float(row["upper"]),
        }
        for row in rows
    }


def page(canvas, doc):
    canvas.saveState()
    width, height = A4
    canvas.setTitle(TITLE)
    canvas.setAuthor("Hi!ckathon 2026 · Team 53")
    canvas.setSubject(SUBTITLE)
    canvas.setStrokeColor(LINE)
    canvas.line(44, 45, width - 44, 45)
    canvas.setFont("Helvetica", 8.6)
    canvas.setFillColor(MUTED)
    canvas.drawString(44, 31, "Hi!ckathon 2026  /  Team 53")
    canvas.drawRightString(width - 44, 31, f"{doc.page:02d}")
    if doc.page > 1:
        canvas.setFillColor(GREEN)
        canvas.setFont("Helvetica-Bold", 8.5)
        canvas.drawString(44, height - 31, TITLE.upper())
        canvas.line(44, height - 40, width - 44, height - 40)
    canvas.restoreState()


def build(results_path, output_path):
    data = json.loads(results_path.read_text(encoding="utf-8"))
    hansard_path = results_path.with_name("hansard_estimates.csv")
    hansard = get_hansard(hansard_path)
    all_results = data["estimates"]["all"]
    validated = data["contrasts"]["validation"]
    discovery = data["contrasts"]["discovery"]
    d = data["design"]
    scanned = sum(row["n"] for group in data["audit"].values() for row in group.values())
    eligible = sum(data["eligible"].values())
    retained = sum(data["n"]["all"].values())
    unmatched = [round(100 * value) for value in data["unmatched_topics"].values()]
    fr = validated["fr"]
    en = validated["en"]
    day = "day_paired"
    adj = "length_coverage_adjusted"
    upper = "nrc_A_q90"
    negative = "ctx_negative_high_arousal_fraction"
    topic = data["topics"]["en"]["positive"]

    story = [
        Spacer(1, 38), para("HI!CKATHON 2026  /  TEAM 53  /  28 NOVEMBER 2026", "label"),
        para("The language<br/>of parliament", "cover"),
        para(SUBTITLE, "subtitle"), rule(),
        para("Abstract", "head"),
        para(
            "We compare emotional wording in the French Assemblée nationale and Sénat, the UK House "
            "of Commons, and the US Congress. We align time period, excerpt length, and lexicon "
            "coverage, then test the main contrasts on a separate set of calendar dates."
        ),
        para(
            f"The French chambers differ most in upper-tail lexical arousal. Assemblée minus Sénat is "
            f"<b>{score(fr['tail']['value'])}</b> on validation dates, compared with "
            f"{score(fr['valence']['value'])} for mean valence. In the English-language pair, the "
            f"US-minus-UK share of positive, high-arousal words moves from <b>{pp(en['score_v2']['value'])} "
            f"percentage points</b> to <b>{pp(en['score_mask']['value'])}</b> after masking titles in "
            "formal addresses. This reversal demonstrates the effect of parliamentary vocabulary on a "
            "general-purpose lexicon."
        ),
        para(
            f"An official Hansard comparison of 36 Commons sittings in 2018 adds debate context. "
            f"Prime Minister's Questions has a {100 * hansard[adj, negative]['value']:.2f}-point higher share "
            "of negative, high-arousal words than departmental questions in the adjusted specification. "
            "The adjusted upper-tail arousal interval spans zero. Together, the analyses show how "
            "emotional profiles vary with debate format and measurement choices."
        ),
        Spacer(1, 14),
        table([
            ["<b>Corpus excerpts scanned</b>", "<b>Common-support excerpts</b>", "<b>Validation dates</b>"],
            [f"{scanned:,}", f"{retained:,}", f"{data['dates']['validation']:,}"],
        ], [.34, .36, .30]),
        para("Primary comparison window: 2008-2018. Main results are descriptive measures of wording.",
             "caption"),
        PageBreak(),
    ]

    story += head("Data and design", "A shared comparison population")
    story += [
        para(
            f"The main organizer CSVs contain {scanned:,} excerpts and the same number of rows per "
            "source within each file. We use date, source, cleaned text, and companion features. "
            "Six malformed date strings were excluded from date-based analysis. The supplied Italy file "
            "was outside the four-source design, as it has no source or excerpt ID column."
        ),
        para(
            f"We chose 2008-2018 as the full years covered by all four sources in both files. "
            f"Requiring at least {d['min_words']} native words and {d['min_hits']} NRC matches leaves "
            f"{eligible:,} eligible excerpts. The main sample contains {retained:,} excerpts "
            f"from {d['common_cells']} strata shared by all four sources."
        ),
        table([
            ["<b>Source</b>", "<b>Eligible</b>", "<b>Discovery</b>", "<b>Validation</b>"],
            *[
                [label, f"{data['eligible'][key]:,}", f"{data['n']['discovery'][key]:,}",
                 f"{data['n']['validation'][key]:,}"] for key, label in SOURCES.items()
            ],
        ], [.39, .19, .20, .22], {1, 2, 3}),
        Spacer(1, 6),
        para("Standardization and uncertainty", "head"),
        para(
            "A BLAKE2b hash of the calendar date, shared across all sources, assigns about one quarter "
            "of dates to validation. This is a retrospective robustness check of patterns seen in an "
            "earlier pilot. A cell combines calendar year, native word-count band "
            "(10-19, 20-39, 40-79, 80-159, 160-319, or 320+), and NRC coverage band "
            "(up to 50%, above 50% through 80%, or above 80%). It must contain at least "
            "20 discovery and five validation excerpts from each source."
        ),
        para(
            "Within a cell we compute each source's mean. We standardize by averaging these cell means "
            "with a single weight vector, the average of the four source-normalized discovery "
            "cell-frequency vectors. We use the same weights for discovery, validation, and pooled "
            f"estimates. Reported 95% intervals use {d['bootstrap_draws']:,} exponential calendar-month "
            "multipliers shared across sources. The weights and support are fixed during resampling. "
            "Intervals describe corpus variability under this scheme and are pointwise."
        ),
        para("What the outcomes measure", "head"),
        para(
            "Valence measures lexical positivity. Mean arousal averages matched-word activation. "
            "Upper-tail arousal averages each excerpt's 90th-percentile word score. Positive and "
            "negative high-arousal shares use NRC hits as their denominator, with A &gt; 0.60 "
            "and V &gt; 0.60 or V &lt; 0.40, respectively. The supplied NRC and lexical-context "
            "measures use English renderings, translated where needed. The native punctuation and "
            "address cues use the original text. [1, 2]"
        ),
        PageBreak(),
    ]

    story += head("Main results", "Two differences worth explaining")
    story += [
        figure(figures.title_mask(data),
               "<b>Figure 1.</b> Congress minus Commons. Supplied scores, NRC v2.1 reconstruction, "
               "and reconstruction with address titles masked. Whiskers show 95% multiplier intervals."),
        para(
            f"English-language validation dates give a mean arousal gap of {ci(en['arousal'])}. "
            f"The unmasked reconstructed positive, high-arousal share differs by "
            f"{ci(en['score_v2'], pp)} percentage points. Masking identified address titles changes "
            f"that to {ci(en['score_mask'], pp)} points. The discovery estimate also reverses. "
            "The mask drops only the title token in phrases such as “Mr. Speaker”, “Madam President” "
            "and “Speaker pro tempore”, then recalculates the fraction over remaining matches."
        ),
        figure(figures.french_tail(data),
               "<b>Figure 2.</b> Assemblée minus Sénat in the same reference population. "
               "Outcome units are absolute differences on a 0-1 lexicon scale."),
        para(
            f"Mean arousal differs by {ci(fr['arousal'])} on validation dates. The difference is "
            f"larger at the upper tail, {ci(fr['tail'])}. The upper-tail estimate on discovery dates "
            f"is {score(discovery['fr']['tail']['value'])}. Positive and negative lexical activation "
            "can vary independently of the average level."
        ),
        PageBreak(),
    ]

    story += head("Companion measures", "What the transcripts add")
    story += [
        figure(figures.question_context(data),
               "<b>Figure 3.</b> Share of excerpts with a question mark after standardization. "
               "Question marks measure transcript form and also occur outside official question time.", .94),
        para(
            f"Within validation-date Commons strata, excerpts with a question mark have "
            f"{100 * data['questions']['validation']['uk_commons']['negative']:.2f} points more negative, "
            f"high-arousal words and {100 * abs(data['questions']['validation']['uk_commons']['positive']):.2f} "
            "points fewer positive, high-arousal words than excerpts without one. The native "
            f"formal-address density is {all_results['us_congress']['address']['value'] * 100:.2f}% in "
            f"Congress and {all_results['uk_commons']['address']['value'] * 100:.2f}% in the Commons. "
            "The Assemblée and Sénat also differ sharply in recorded applause cues. Those cues "
            "depend on transcript conventions and can include spoken mentions."
        ),
        figure(figures.topic_decomposition(data),
               "<b>Figure 4.</b> Descriptive decomposition of the supplied US minus UK positive, "
               "high-arousal word share. The two components add up to the total.", .94),
        para(
            "We tag native text with the trilingual organizer dictionary, use French and English "
            "terms for the core sample, exclude entries flagged as polysemous, and keep mixed "
            f"and unmatched excerpts. Unmatched rates range from {min(unmatched)}% to {max(unmatched)}%. "
            f"Within period, length, and coverage strata, the symmetric decomposition gives "
            f"{pp(topic['mix'])} points for the topic-mix component and {pp(topic['within'])} points "
            "within labels. The broad labels offer limited control over the actual agenda."
        ),
        PageBreak(),
    ]

    story += head("Official debate context", "Inside question time in the Commons")
    story += [
        para(
            "We link both organizer splits to official Hansard for Wednesday Commons sittings in "
            "2018. A match requires an exact contiguous sequence of at least 10 normalized excerpt "
            "tokens within one named contribution on the same day and a unique result among that "
            "day's Chamber contributions. We use the official <i>Oral Answers to Questions</i> "
            "heading and its department sections to distinguish Prime Minister's Questions (PMQs) "
            "from departmental questions. [3, 4]"
        ),
        para(
            "The join identifies 2,532 of 3,508 candidate excerpts across the official sitting dates "
            "(72.2%). We require at least five supplied NRC hits, exclude chair turns, collapse repeats "
            "of the same official contribution, and retain 36 sittings containing both formats. "
            "The sample contains 422 PMQ and 509 departmental contributions."
        ),
        figure(figures.hansard_context(hansard_path),
               "<b>Figure 5.</b> PMQs minus departmental questions. The day-paired estimate gives "
               "sittings equal weight; the adjusted model includes sitting-date fixed effects, log "
               "word count and NRC coverage. The 95% intervals resample 36 whole sittings 5,000 times."),
        table([
            ["<b>Outcome</b>", "<b>Day-paired estimate</b>", "<b>Adjusted estimate</b>"],
            ["Upper-tail arousal", ci(hansard[day, upper]), ci(hansard[adj, upper])],
            ["Negative high arousal (pp)", ci(hansard[day, negative], pp), ci(hansard[adj, negative], pp)],
            ["Mean arousal", ci(hansard[day, "nrc_A_mean"]), ci(hansard[adj, "nrc_A_mean"])],
        ], [.36, .32, .32], {1, 2}),
        Spacer(1, 7),
        para(
            "The adjusted comparison shows a higher negative, high-arousal share in PMQs and "
            "an imprecise upper-tail difference. The models use different weighting, and speaker and "
            "agenda composition can differ within a sitting. The analysis applies to the exact-matched "
            "2018 contributions."
        ),
        para(
            'Contains Parliamentary information licensed under the Open Parliament Licence v3.0. '
            '<link href="https://www.parliament.uk/site-information/copyright-parliament/open-parliament-licence/" color="#225b47">Licence</link>.',
            "caption"
        ),
        PageBreak(),
    ]

    sensitivity = data["sensitivity"]
    dedup = sensitivity["deduplicated"]
    sittings = sensitivity["equal_sittings_within_stratum"]
    story += head("Robustness and reproducibility", "Where the evidence holds")
    story += [
        para(
            f"On the pooled common-support sample, same-date exact-text deduplication retains "
            f"{sensitivity['deduplicated_n']:,} excerpts. The Assemblée-Sénat upper-tail difference is "
            f"{score(dedup['fr']['tail'])} after deduplication and {score(sittings['fr']['tail'])} "
            "when sitting dates have equal weight within each source and stratum. The masked US-UK "
            f"gap stays negative ({pp(dedup['en']['score_mask'])} and "
            f"{pp(sittings['en']['score_mask'])} points, respectively)."
        ),
        para(
            "Direct scoring of original French text with the automatically translated NRC v1 "
            "lexicon recovers the direction of the mean arousal gap. It covers "
            f"{100 * data['native_v1_coverage']['assemblee']:.1f}% of Assemblée and "
            f"{100 * data['native_v1_coverage']['senat']:.1f}% of Sénat excerpts. On validation "
            f"dates, the result is {ci(fr['native_v1_a'])}. This is a robustness check with a "
            "different lookup path based on NRC ratings. [2]"
        ),
        para("Pooled standardized profiles", "head"),
        table([
            ["<b>Source</b>", "<b>Valence</b>", "<b>Arousal</b>", "<b>Upper tail</b>",
             "<b>Positive A</b>", "<b>Negative A</b>"],
            *[
                [label, *[f"{all_results[key][metric]['value']:.3f}" for metric in ("valence", "arousal", "tail")],
                 *[f"{100 * all_results[key][metric]['value']:.2f}%" for metric in ("positive", "negative")]]
                for key, label in SOURCES.items()
            ],
        ], [.31, .12, .13, .13, .15, .16], {1, 2, 3, 4, 5}),
        Spacer(1, 7),
        para(
            "Corpus sampling, translation, transcription, segmentation, and agenda still affect "
            "comparability. The scores characterize emotional wording. Inferring experienced or vocal "
            "emotion requires independently rated audio or video. We supply code, aggregate estimates, "
            "and an ID-only Hansard match manifest for replication. [5]"
        ),
        para("References", "head"),
        para("[1] Hi!ckathon organizers. 2026 parliamentary excerpt corpus, bilingual feature dictionary, "
             "and trilingual topic dictionary. Supplied with the challenge.", "ref"),
        para('[2] Mohammad, S. M. NRC Valence, Arousal and Dominance Lexicon, versions 1 and 2.1. '
             '<link href="https://saifmohammad.com/WebPages/nrc-vad.html" color="#225b47">Lexicon and documentation</link>.', "ref"),
        para('[3] UK Parliament. Official Hansard API, Commons Chamber and oral question sections. '
             '<link href="https://hansard-api.parliament.uk/swagger/ui/index" color="#225b47">API documentation</link>.', "ref"),
        para('[4] Osnabrügge, M., Hobolt, S. B., &amp; Rodon, T. (2021). Playing to the Gallery: Emotive '
             'Rhetoric in Parliaments. <i>American Political Science Review</i> 115(3), 885-899. '
             '<link href="https://doi.org/10.1017/S0003055421000356" color="#225b47">DOI</link>.', "ref"),
        para('[5] Cochrane, C., et al. (2022). The Automatic Analysis of Emotion in Political Speech '
             'Based on Transcripts. <i>Political Communication</i> 39(1), 98-121. '
             '<link href="https://doi.org/10.1080/10584609.2021.1952497" color="#225b47">DOI</link>.', "ref"),
    ]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(output_path), pagesize=A4, leftMargin=44, rightMargin=44,
                            topMargin=56, bottomMargin=57, title=TITLE,
                            author="Hi!ckathon 2026 / Team 53", subject=SUBTITLE)
    doc.build(story, onFirstPage=page, onLaterPages=page)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "output/results/results.json")
    parser.add_argument("--output", type=Path, default=ROOT / "output/pdf/parliamentary-emotionality.pdf")
    args = parser.parse_args()
    build(args.results, args.output)
