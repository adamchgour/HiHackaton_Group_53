"""Build the Hi!ckathon white paper from the analysis outputs."""

import argparse
import csv
import json
from pathlib import Path

from reportlab.graphics import renderPDF
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import (
    Flowable, KeepTogether, Paragraph, SimpleDocTemplate,
)

import figures


ROOT = Path(__file__).resolve().parent
GREEN = colors.HexColor("#225b47")
INK = colors.HexColor("#152b22")
MUTED = colors.HexColor("#4c5b52")
LINE = colors.HexColor("#d4dbd1")
WIDTH = A4[0] - 100
TITLE = "How emotional is parliament?"
SUBTITLE = "Five parliamentary transcript sources across four countries"
STYLES = {
    "label": ParagraphStyle("Label", fontName="Helvetica-Bold", fontSize=9.5, leading=12,
                              textColor=GREEN, spaceAfter=7),
    "cover": ParagraphStyle("Cover", fontName="Times-Roman", fontSize=41, leading=43,
                              textColor=INK, spaceAfter=12),
    "subtitle": ParagraphStyle("Subtitle", fontName="Helvetica", fontSize=17, leading=24,
                                textColor=MUTED, spaceAfter=14),
    "head": ParagraphStyle("Head", fontName="Times-Roman", fontSize=18, leading=21.5,
                             textColor=INK, spaceBefore=9, spaceAfter=4),
    "body": ParagraphStyle("Body", fontName="Helvetica", fontSize=10.4, leading=13.8,
                             textColor=INK, spaceAfter=6, allowWidows=0, allowOrphans=0),
    "caption": ParagraphStyle("Caption", fontName="Helvetica", fontSize=8.6, leading=11.6,
                                textColor=MUTED, spaceBefore=5, spaceAfter=7),
    "ref": ParagraphStyle("Reference", fontName="Helvetica", fontSize=9.4, leading=13.0,
                            textColor=INK, spaceAfter=6),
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


def figure(draw, caption, relative_width=1):
    return KeepTogether([VectorFigure(draw, relative_width), para(caption, "caption")])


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
    model = json.loads(results_path.with_name("debate_model.json").read_text(encoding="utf-8"))
    text_accuracy = model["metrics"]["text"]["balanced_accuracy"] * 100
    baseline_accuracy = model["metrics"]["baseline"]["balanced_accuracy"] * 100
    profiles = data["estimates"]["all"]
    title_test = data["contrasts"]["validation"]["en"]
    topics = data["italian_topics"]["phases"]["all"]["estimates"]
    total = sum(data["n"]["all"].values())
    marks = topics["immigration"]["negative"]["value"] * 100
    finance = topics["finance"]["negative"]["value"] * 100
    italy_shift = profiles["italia"]["emotional_shift"]["value"] * -100
    us_shift = profiles["us_congress"]["emotional_shift"]["value"] * 100
    us_words = profiles["us_congress"]["sentence_words"]["value"]
    uk_questions = profiles["uk_commons"]["question_density"]["value"]
    italian_commas = profiles["italia"]["comma_density"]["value"]
    story = [
        para("HI!CKATHON 2026  /  TEAM 53", "label"),
        para(TITLE, "cover"),
        para(SUBTITLE, "subtitle"),
        para(
            "<b>Emotion scores overlap across sources, and rankings vary by measure.</b> Italy leads on average activation. "
            "Congress and the Commons score higher at the high end, as does the Assemblée compared with the Sénat."
        ),
        figure(
            figures.five_source_arousal(data),
            "<b>Reading the chart.</b> Activation is a dictionary rating on a 0-1 scale. The right "
            "panel averages the 90th-percentile word score within each excerpt. Whiskers show 95% intervals.",
            relative_width=.86,
        ),
        para(
            "From opening to closing thirds, emotional word share "
            f"fell <b>{italy_shift:.2f} points in Italy</b> and rose <b>{us_shift:.2f} points in Congress</b>. "
            "Congress also led on dominance."
        ),
        para("Transcript style varies across sources", "head"),
        para(
            f"Congress had the shortest segments (<b>{us_words:.1f} words</b>) and most individual pronouns. "
            f"The Commons led on question marks (<b>{uk_questions:.2f} per 100 tokens</b>), the French chambers on "
            f"quotation and apostrophe tokens, and Italy on commas (<b>{italian_commas:.2f} per 100 tokens</b>)."
        ),
        para("Formal titles can flip the result", "head"),
        para(
            "Removing titles from formal addresses changed the US-minus-UK gap in positive, "
            f"highly activating words from <b>{pp(title_test['score_v2']['value'])} to "
            f"{pp(title_test['score_mask']['value'])} points</b> on validation dates."
        ),
        para("Topic changes the wording", "head"),
        para(
            f"In Italy, immigration and asylum excerpts had <b>{marks:.2f}%</b> negative, highly activating "
            f"dictionary matches versus <b>{finance:.2f}%</b> in public finance."
        ),
        para("How we compared the sources", "head"),
        para(
            f"We aligned {total:,} excerpts by year, length, and dictionary coverage in 2008–2018, "
            "validated on separate dates, and reweighted calendar months for uncertainty. Lexical scores "
            "use English renderings. Punctuation can reflect transcription conventions."
        ),
        para(
            "A TF-IDF logistic regression distinguished Prime Minister’s Questions from departmental "
            f"questions on held-out sittings with {text_accuracy:.1f}% balanced accuracy. "
            f"The length-and-coverage baseline scored {baseline_accuracy:.1f}%."
        ),
        para(
            'Sources include the Hi!ckathon data, '
            '<link href="https://saifmohammad.com/WebPages/nrc-vad.html" color="#225b47">NRC VAD lexicon</link>, and '
            '<link href="https://documenti.camera.it/leg17/resoconti/assemblea/html/sed0375/stenografico.htm" color="#225b47">Camera transcript</link>.<br/>'
            'Contains Parliamentary information licensed under the '
            '<link href="https://www.parliament.uk/site-information/copyright-parliament/open-parliament-licence/" color="#225b47">Open Parliament Licence v3.0</link>.',
            "ref"
        ),
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(output_path), pagesize=A4, leftMargin=44, rightMargin=44,
                            topMargin=42, bottomMargin=54, title=TITLE,
                            author="Hi!ckathon 2026 / Team 53", subject=SUBTITLE)
    doc.build(story, onFirstPage=page, onLaterPages=page)



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "output/results/results.json")
    parser.add_argument("--output", type=Path, default=ROOT / "output/pdf/parliamentary-emotionality.pdf")
    args = parser.parse_args()
    build(args.results, args.output)
