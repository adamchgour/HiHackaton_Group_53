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
    Flowable, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Table, TableStyle,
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
    "italia": "Italy (Camera)",
    "assemblee": "Assemblée nationale", "senat": "Sénat",
    "uk_commons": "UK House of Commons", "us_congress": "US Congress",
}
TITLE = "How emotional is parliament?"
SUBTITLE = "A comparison of five transcript sources, including Italy"
STYLES = {
    "label": ParagraphStyle("Label", fontName="Helvetica-Bold", fontSize=9.5, leading=12,
                              textColor=GREEN, spaceAfter=7),
    "cover": ParagraphStyle("Cover", fontName="Times-Roman", fontSize=41, leading=43,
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


def pp(value, decimals=2):
    return f"{100 * value:+.{decimals}f}".replace("-", "−")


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
    hansard = get_hansard(results_path.with_name("hansard_estimates.csv"))
    profiles = data["estimates"]["all"]
    validation = data["contrasts"]["validation"]
    topic = data["italian_topics"]["phases"]["all"]
    italy = data["audit"]["italy"]["italia"]
    scanned = sum(row["n"] for group in data["audit"].values() for row in group.values())
    retained = sum(data["n"]["all"].values())
    immigration = topic["estimates"]["immigration"]["negative"]["value"] * 100
    finance = topic["estimates"]["finance"]["negative"]["value"] * 100
    italy_count = data["n"]["all"]["italia"]
    titles_before = pp(validation["en"]["score_v2"]["value"])
    titles_after = pp(validation["en"]["score_mask"]["value"])
    native_topic = topic["contrast"].get("native_v1_a")
    native_check = ""
    if native_topic and native_topic["value"] > 0:
        native_check = " The average activation gap stays positive when we score the original Italian words with NRC v1."

    story = [
        para("HI!CKATHON 2026  /  TEAM 53", "label"),
        para("How emotional is parliament?", "cover"),
        para(SUBTITLE, "subtitle"),
        para(
            f"<b>Italy had the highest average activation score</b> ({profiles['italia']['arousal']['value']:.3f}). "
            f"The US Congress ({profiles['us_congress']['tail']['value']:.3f}) and UK Commons "
            f"({profiles['uk_commons']['tail']['value']:.3f}) had higher scores for the more activating words "
            f"within each excerpt than Italy ({profiles['italia']['tail']['value']:.3f}). The result depends "
            "on which part of the vocabulary we measure."
        ),
        para(
            f"We scanned {scanned:,} excerpts and compared {retained:,} from 2008 to 2018, "
            f"including {italy_count:,} Italian excerpts. Each source received the same mix of years, "
            "excerpt lengths, and dictionary coverage."
        ),
        figure(
            figures.five_source_arousal(data),
            "<b>Figure 1.</b> Average activation and activation at the high end. The right panel averages "
            "the 90th-percentile word score within each excerpt. Both scores use a 0-1 scale. "
            "Whiskers show 95% intervals."
        ),
        para("Where positivity fits", "head"),
        para(
            "Valence measures how positive or negative the wording is. Italy falls between the French "
            "and English-language sources on this measure. For the French pair, the clearest difference "
            "is higher upper-tail activation in the Assemblée than in the Sénat."
        ),
        table([
            ["<b>Source</b>", "<b>Valence</b>", "<b>Average activation</b>", "<b>High end</b>"],
            *[
                [label, *[f"{profiles[key][axis]['value']:.3f}" for axis in ("valence", "arousal", "tail")]]
                for key, label in SOURCES.items()
            ],
        ], [.38, .17, .26, .19], {1, 2, 3}),
        PageBreak(),
    ]

    story += head("What changes the scores", "Words and debate topics")
    story += [
        para("Formal titles flip the US-UK result", "head"),
        para(
            "The NRC dictionary rates <i>speaker</i> and <i>president</i> as both positive and highly "
            "activating. We scored the same excerpts twice, removing only the titles in forms of "
            f"address such as “Mr. Speaker” on the second pass. The Congress-minus-Commons gap went "
            f"from <b>{titles_before} to {titles_after} percentage points</b> on validation dates."
        ),
        figure(
            figures.title_reversal(data),
            "<b>Figure 2.</b> Share of matched words that are both positive and highly activating. "
            "Positive values favor Congress. The plot uses validation dates and 95% intervals.", .92
        ),
        para("Italian immigration debates use more negative, activating words", "head"),
        para(
            f"Among comparable Italian excerpts, <b>{immigration:.2f}%</b> of dictionary-matched words "
            f"were negative and highly activating in immigration and asylum discussions, compared with "
            f"<b>{finance:.2f}%</b> in public finance. The gap persists on validation dates. "
            "We identified the topics using the Italian vocabulary in the supplied dictionary."
        ),
        figure(
            figures.italy_topics(data),
            "<b>Figure 3.</b> Within-Italy comparison after aligning period, excerpt length, and dictionary "
            "coverage. The panels show average positivity and the share of negative, highly activating words.", .92
        ),
        PageBreak(),
    ]

    difference = topic["contrast"]["negative"]
    pmq = hansard["length_coverage_adjusted", "ctx_negative_high_arousal_fraction"]
    design = data["design"]
    story += head("Methods and limits", "How we checked the results")
    story += [
        para("Comparing like with like", "head"),
        para(
            f"An excerpt needed at least {design['min_words']} words and {design['min_hits']} dictionary "
            f"matches. We grouped excerpts by year, length, and dictionary coverage. The {design['common_cells']} "
            "groups had at least 20 discovery and five validation excerpts from every source. "
            "A deterministic date hash put each whole calendar date into one partition. "
            f"Discovery data set the common weights. We used {design['bootstrap_draws']:,} calendar-month reweightings "
            "for the 95% intervals. The date split is a retrospective check after the pilot."
        ),
        para("Checking the Italian evidence", "head"),
        para(
            f"The Italian file contains {italy['n']:,} excerpts and gives neither a source label nor "
            "excerpt IDs. We matched samples from 2012, 2015, and 2020 to official Camera dei "
            "deputati transcripts. The topic comparison includes "
            f"{topic['n']['immigration']:,} immigration and {topic['n']['finance']:,} finance excerpts. "
            f"Its negative, high-activation gap is {pp(difference['value'])} points "
            f"(95% interval {pp(difference['low'])} to {pp(difference['high'])})."
            f"{native_check}"
        ),
        para(
            f"The word <i>applausi</i> appears in {italy['applause_mentions']:,} Italian excerpts, "
            "while the supplied applause flag is zero throughout the Italian file. We treated that flag "
            "as unavailable for Italy. A word mention can include speech or a stage note."
        ),
        para("Checking an official debate label", "head"),
        para(
            "For 36 Commons sittings in 2018, we matched organizer excerpts to the official Hansard text "
            "and compared Prime Minister's Questions with departmental questions. With date, length, and "
            f"coverage accounted for, the PMQs gap was {pp(pmq['value'])} percentage points in negative, "
            "high-activation wording. Speaker and topic composition can still contribute to this result."
        ),
        para("Interpreting the comparison", "head"),
        para(
            "The main dictionary scores are based on English renderings. Translation, transcript format, "
            "and the topics under discussion can affect the results. The scores characterize the words "
            "recorded in each source. Original text lookups are a separate sensitivity check. "
            "The broad topic dictionary leaves many excerpts unmatched."
        ),
        para("Sources", "head"),
        para(
            '[1] Hi!ckathon organizer transcripts and companion dictionaries. '
            '[2] <link href="https://saifmohammad.com/WebPages/nrc-vad.html" color="#225b47">NRC VAD lexicon</link>. '
            '[3] Official Camera records for '
            '<link href="https://documenti.camera.it/_dati/leg16/lavori/stenografici/sed580/SINTERO.pdf#page=47" color="#225b47">2012</link>, '
            '<link href="https://documenti.camera.it/leg17/resoconti/assemblea/html/sed0375/stenografico.htm" color="#225b47">2015</link>, and '
            '<link href="https://documenti.camera.it/leg18/resoconti/assemblea/html/sed0417/stenografico.htm" color="#225b47">2020</link>. '
            '[4] <link href="https://hansard-api.parliament.uk/swagger/ui/index" color="#225b47">Official Hansard API</link>. '
            'Contains Parliamentary information licensed under the '
            '<link href="https://www.parliament.uk/site-information/copyright-parliament/open-parliament-licence/" color="#225b47">Open Parliament Licence v3.0</link>.',
            "ref"
        ),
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
