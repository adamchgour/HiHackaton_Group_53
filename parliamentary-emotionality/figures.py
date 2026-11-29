"""Render the scientific figures from the published aggregate estimates."""

import argparse
import csv
import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path

from reportlab.graphics import renderPDF
from reportlab.graphics.shapes import Circle, Drawing, Line, Polygon, Rect, String
from reportlab.lib.colors import HexColor, white

ROOT = Path(__file__).resolve().parent
WIDTH, HEIGHT = 720, 304
LEFT, RIGHT = 212, 687
TOP, BOTTOM = 245, 57
PAPER = HexColor("#f8f7f2")
INK = HexColor("#14261f")
MUTED = HexColor("#526359")
GRID = HexColor("#d9dfd6")
ZERO = HexColor("#77857a")
GREEN = HexColor("#21684b")
RUST = HexColor("#b74c37")
PALE_GREEN = HexColor("#dce8dd")
PHASES = (("discovery", "Discovery", GREEN), ("validation", "Validation", RUST))

SOURCES = (
    ("assemblee", "Assemblée nationale"),
    ("senat", "Sénat"),
    ("uk_commons", "UK House of Commons"),
    ("us_congress", "US Congress"),
)


def label(drawing, x, y, value, *, size=13, fill=INK, bold=False, anchor="start"):
    """Draw text on its baseline using a standard PDF font."""
    drawing.add(String(
        x, y, value, textAnchor=anchor, fontSize=size,
        fontName="Helvetica-Bold" if bold else "Helvetica", fillColor=fill,
    ))


def line(drawing, x1, y1, x2, y2, color=GRID, width=0.9):
    drawing.add(Line(x1, y1, x2, y2, strokeColor=color, strokeWidth=width))


def canvas(height=HEIGHT):
    drawing = Drawing(WIDTH, height)
    drawing.add(Rect(0, 0, WIDTH, height, fillColor=PAPER, strokeColor=None))
    return drawing


def horizontal_scale(bounds, include_zero=True):
    """Create a scale with regular ticks and room around the marks."""
    low, high = min(bounds), max(bounds)
    if include_zero:
        low, high = min(0, low), max(0, high)
    span = high - low
    rough_step = (span or 1.0) / 5
    magnitude = 10 ** math.floor(math.log10(rough_step))
    step = next(base * magnitude for base in (1, 2, 2.5, 5, 10) if base * magnitude >= rough_step)
    start = math.floor((low - span * 0.035) / step) if low < 0 or not include_zero else 0
    stop = math.ceil((high + span * 0.085) / step) if high > 0 or not include_zero else 0
    if start == stop:
        stop = start + 1
    ticks = [i * step for i in range(start, stop + 1)]
    return ticks, step


def axis(drawing, bounds, unit, *, percent=False, left=LEFT, right=RIGHT, bottom=BOTTOM, top=TOP,
         include_zero=True):
    ticks, step = horizontal_scale(bounds, include_zero)

    def position(value):
        return left + (value - ticks[0]) * (right - left) / (ticks[-1] - ticks[0])

    decimals = max(0, -math.floor(math.log10(step)))
    if not math.isclose(step, round(step, decimals), rel_tol=1e-8, abs_tol=1e-12):
        decimals += 1
    suffix = "%" if percent else ""
    for tick in ticks:
        x = position(tick)
        is_zero = tick == 0
        line(drawing, x, bottom, x, top, ZERO if is_zero else GRID, 1.25 if is_zero else 0.75)
        tick_text = f"{tick:.{decimals}f}".rstrip("0").rstrip(".") if decimals else f"{tick:.0f}"
        label(drawing, x, bottom - 20, tick_text + suffix, fill=MUTED, size=11.5, anchor="middle")
    line(drawing, left, bottom, right, bottom, ZERO)
    label(drawing, (left + right) / 2, bottom - 45, unit, fill=MUTED, size=12, anchor="middle")
    return position


def marker(drawing, x, y, color, shape):
    if shape == "tick":
        line(drawing, x, y - 6, x, y + 6, color, 2.8)
    elif shape == "diamond":
        drawing.add(Polygon(
            [x, y + 6.6, x + 6.6, y, x, y - 6.6, x - 6.6, y],
            fillColor=color, strokeColor=PAPER, strokeWidth=1.05,
        ))
    else:
        drawing.add(Circle(x, y, 5.8, fillColor=color, strokeColor=PAPER, strokeWidth=1.05))


def interval(drawing, x, y, estimate, scale, color, shape="circle", *, width=2.2):
    lo = x(estimate["low"] * scale)
    hi = x(estimate["high"] * scale)
    line(drawing, lo, y, hi, y, color, width)
    line(drawing, lo, y - 4, lo, y + 4, color, min(width, 1.3))
    line(drawing, hi, y - 4, hi, y + 4, color, min(width, 1.3))
    marker(drawing, x(estimate["value"] * scale), y, color, shape)


def comparison(data, pair, rows, *, scale, units):
    drawing = canvas()
    marks = data["contrasts"]
    bounds = [
        marks[phase][pair][metric][key] * scale
        for metric, _ in rows
        for phase, _, _ in PHASES
        for key in ("low", "value", "high")
    ]
    x = axis(drawing, bounds, units)
    for i, (_, legend, color) in enumerate(PHASES):
        placement = LEFT + 5 + 111 * i
        symbol = "circle" if i == 0 else "diamond"
        marker(drawing, placement, 274, color, symbol)
        label(drawing, placement + 13, 269.5, legend, size=12)
    label(drawing, RIGHT, 269.5, "95% interval", size=12, fill=MUTED, anchor="end")

    for y, (metric, name) in zip((215, 155, 95), rows):
        label(drawing, LEFT - 17, y - 4.5, name, size=14, bold=True, anchor="end")
        for (phase, _, color), offset, symbol in zip(PHASES, (9, -9), ("circle", "diamond")):
            interval(drawing, x, y + offset, marks[phase][pair][metric], scale, color, symbol)
    return drawing


def title_mask(data):
    return comparison(
        data, "en",
        (("positive", "Supplied score"), ("score_v2", "NRC v2.1 re-score"), ("score_mask", "Formal titles masked")),
        scale=100, units="US Congress minus UK Commons (percentage points)",
    )


def french_tail(data):
    return comparison(
        data, "fr",
        (("valence", "Mean valence"), ("arousal", "Mean arousal"), ("tail", "Upper-tail arousal")),
        scale=1, units="Assemblée nationale minus Sénat (NRC score units)",
    )


def question_context(data):
    drawing = canvas()
    estimates = data["estimates"]["all"]
    rows = (*SOURCES, ("italia", "Italy")) if "italia" in estimates else SOURCES
    bounds = [estimates[source]["question"][key] * 100 for source, _ in rows for key in ("value", "high")]
    x = axis(drawing, bounds, "Excerpts containing a question mark", percent=True)
    label(drawing, LEFT, 269.5, "Pooled estimate", size=12, fill=MUTED)
    label(drawing, RIGHT, 269.5, "95% interval", size=12, fill=MUTED, anchor="end")
    for index, (source, name) in enumerate(rows):
        y = TOP - (index + 0.5) * (TOP - BOTTOM) / len(rows)
        score = estimates[source]["question"]
        end = x(score["value"] * 100)
        label(drawing, LEFT - 17, y - 4.5, name, size=14, bold=True, anchor="end")
        drawing.add(Rect(x(0), y - 6, max(end - x(0), 0.01), 12, fillColor=PALE_GREEN, strokeColor=None))
        interval(drawing, x, y, score, 100, GREEN)
        edge = x(score["high"] * 100)
        amount = f'{score["value"] * 100:.1f}%'
        if edge + 51 < RIGHT:
            label(drawing, edge + 9, y - 4.4, amount, size=12, bold=True)
        elif end - x(0) >= 58:
            label(drawing, end - 13, y - 4.4, amount, size=12, bold=True, anchor="end")
        else:
            label(drawing, RIGHT, y + 12, amount, size=12, bold=True, anchor="end")
    return drawing


def topic_decomposition(data):
    drawing = canvas()
    pieces = data["topics"]["en"]["positive"]
    mix, within, total = (pieces[key] * 100 for key in ("mix", "within", "total"))
    x = axis(drawing, [mix, total], "Contribution to US Congress minus UK Commons (percentage points)")
    label(drawing, LEFT, 269.5, "Adjusted for period, length and coverage", size=12, fill=MUTED)
    rows = (
        (216, "Topic mix", 0, mix, mix),
        (157, "Within topics", mix, total, within),
        (98, "Total difference", 0, total, total),
    )
    line(drawing, x(mix), 204, x(mix), 169, ZERO, 1.0)
    line(drawing, x(total), 145, x(total), 110, ZERO, 1.0)
    for y, name, start, end, amount in rows:
        color = RUST if amount < 0 else GREEN
        label(drawing, LEFT - 17, y - 4.5, name, size=14, bold=True, anchor="end")
        a, b = sorted((x(start), x(end)))
        drawing.add(Rect(a, y - 11, max(b - a, 0.9), 22, fillColor=color, strokeColor=None))
        value = f"{amount:+.2f}" if abs(amount) >= 0.005 else "0.00"
        if b + 54 < RIGHT:
            label(drawing, b + 9, y - 4.2, value, size=12, bold=True)
        elif b - a >= 56:
            label(drawing, b - 9, y - 4.2, value, size=12, bold=True, fill=white, anchor="end")
        else:
            label(drawing, RIGHT, y + 15, value, size=12, bold=True, anchor="end")
    return drawing


def hansard_context(estimates_path):
    """Draw the 2018 within-Commons comparison from the Hansard estimates CSV."""
    with Path(estimates_path).open(newline="", encoding="utf-8") as handle:
        estimates = {
            (row["method"], row["measure"]): {
                "value": float(row["estimate"]),
                "low": float(row["lower"]),
                "high": float(row["upper"]),
            }
            for row in csv.DictReader(handle)
        }
    methods = (
        ("day_paired", "Paired by sitting date", GREEN, "circle", 181),
        ("length_coverage_adjusted", "Also adjusted for length and coverage", RUST, "diamond", 132),
    )
    panels = (
        ("nrc_A_q90", "Upper-tail arousal", "NRC score difference", 1, 44, 328),
        ("ctx_negative_high_arousal_fraction", "Negative, high-arousal words", "Percentage points", 100, 405, 687),
    )
    drawing = canvas()
    label(drawing, 44, 273, "PMQs minus departmental questions", size=13, bold=True)
    label(drawing, RIGHT, 273, "95% interval", size=12, fill=MUTED, anchor="end")
    line(drawing, 366, 36, 366, 245, GRID)
    for metric, title, units, scale, left, right in panels:
        label(drawing, left, 237, title, size=14, bold=True)
        bounds = [estimates[(method, metric)][key] * scale for method, *_ in methods for key in ("low", "high")]
        x = axis(drawing, bounds, units, left=left, right=right, bottom=93, top=222)
        for method, _, color, shape, y in methods:
            interval(drawing, x, y, estimates[(method, metric)], scale, color, shape)
    for (_, text, color, shape, _), position in zip(methods, (48, 224)):
        marker(drawing, position, 18, color, shape)
        label(drawing, position + 13, 13.5, text, size=12)
    return drawing


def estimate_facets(estimates, rows, panels):
    """Display two measures with shared row labels and separate numeric axes."""
    drawing = canvas(height=274 if len(rows) == 5 else 231)
    top = drawing.height - 51
    bottom = 67
    column_positions = ((174, 363, 414), (450, 645, 694))
    for (metric, title, scale, unit, number), (left, right, value_x) in zip(panels, column_positions):
        label(drawing, left, top + 21, title, size=16, bold=True)
        scores = [estimates[key][metric] for key, _, _ in rows]
        bounds = [score[part] * scale for score in scores for part in ("low", "value", "high")]
        x = axis(drawing, bounds, unit, include_zero=metric == "emotional_shift",
                 percent=scale == 100 and metric != "emotional_shift",
                 left=left, right=right, bottom=bottom, top=top)
        for i, ((_, _, emphasized), score) in enumerate(zip(rows, scores)):
            y = top - (i + 0.5) * (top - bottom) / len(rows)
            color = RUST if emphasized else GREEN
            interval(drawing, x, y, score, scale, color, "tick", width=1.45)
            label(drawing, value_x, y - 5, number.format(score["value"] * scale), size=15, fill=color,
                  bold=True, anchor="end")
    for i, (_, name, emphasized) in enumerate(rows):
        y = top - (i + 0.5) * (top - bottom) / len(rows)
        label(drawing, 156, y - 5, name, size=15, fill=RUST if emphasized else INK, bold=emphasized, anchor="end")
    return drawing


def five_source_arousal(data):
    """Show pooled NRC mean and upper-tail arousal on separate scales."""
    return estimate_facets(data["estimates"]["all"], (
        ("assemblee", "Assemblée nationale", False),
        ("senat", "Sénat", False),
        ("uk_commons", "UK Commons", False),
        ("us_congress", "US Congress", False),
        ("italia", "Italy", False),
    ), (
        ("arousal", "Mean arousal", 1, "NRC score", "{:.3f}"),
        ("tail", "Upper-tail arousal", 1, "NRC score", "{:.3f}"),
    ))


def emotion_profile(data):
    return estimate_facets(data["estimates"]["all"], (
        ("assemblee", "Assemblée nationale", False),
        ("senat", "Sénat", False),
        ("italia", "Italy", False),
        ("uk_commons", "UK Commons", False),
        ("us_congress", "US Congress", False),
    ), (
        ("dominance", "Dominance", 1, "NRC score", "{:.3f}"),
        ("emotional_shift", "Closing minus opening", 100, "Percentage points", "{:+.2f}"),
    ))


def title_reversal(data):
    """Show the before/after title-masking contrast on validation dates."""
    drawing = canvas(height=214)
    estimates = data["contrasts"]["validation"]["en"]
    rows = (
        ("score_v2", "Before masking", GREEN, "circle", 143),
        ("score_mask", "After masking", RUST, "diamond", 95),
    )
    bounds = [estimates[key][part] * 100 for key, *_ in rows for part in ("low", "value", "high")]
    x = axis(drawing, bounds, "US Congress minus UK Commons (percentage points)", left=177, right=610, top=183)
    for key, name, color, shape, y in rows:
        score = estimates[key]
        label(drawing, 158, y - 5, name, size=16, bold=True, anchor="end")
        interval(drawing, x, y, score, 100, color, shape, width=1.65)
        label(drawing, 686, y - 5, f'{score["value"] * 100:+.2f}', size=17, fill=color, bold=True, anchor="end")
    return drawing


def italy_topics(data):
    """Compare the adjusted lexical scores of two topics in the Italian corpus."""
    return estimate_facets(data["italian_topics"]["phases"]["all"]["estimates"], (
        ("immigration", "Immigration", True),
        ("finance", "Public finance", False),
    ), (
        ("valence", "Mean valence", 1, "NRC score", "{:.3f}"),
        ("negative", "Negative, high-arousal words", 100, "Share of matched words", "{:.2f}%"),
    ))


def write_figures(results_path, output_dir):
    """Export 180-DPI PNGs and return their output paths."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = Path(results_path)
    data = json.loads(results_path.read_text(encoding="utf-8"))
    renderer = shutil.which("pdftoppm")
    if renderer is None:
        raise RuntimeError("Install Poppler to render the figures. The pdftoppm command is missing.")
    drawings = {
        "title_mask": title_mask,
        "french_tail": french_tail,
        "question_context": question_context,
        "topic_decomposition": topic_decomposition,
        "title_reversal": title_reversal,
    }
    if "italia" in data["estimates"]["all"]:
        drawings["five_source_arousal"] = five_source_arousal
        if "dominance" in data["estimates"]["all"]["italia"]:
            drawings["emotion_profile"] = emotion_profile
    if "italian_topics" in data:
        drawings["italy_topics"] = italy_topics
    hansard_path = results_path.with_name("hansard_estimates.csv")
    if hansard_path.is_file():
        drawings["hansard_context"] = lambda _: hansard_context(hansard_path)
    with tempfile.TemporaryDirectory(prefix="parliament-figures-") as temp_dir:
        for name, draw in drawings.items():
            vector_path = Path(temp_dir) / (name + ".pdf")
            renderPDF.drawToFile(draw(data), str(vector_path))
            subprocess.run(
                [renderer, "-r", "180", "-png", "-singlefile", str(vector_path), str(output_dir / name)],
                check=True,
            )
    return [output_dir / (name + ".png") for name in drawings]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "output/results/results.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output/figures")
    args = parser.parse_args()
    for path in write_figures(args.results, args.output_dir):
        print(path)


if __name__ == "__main__":
    main()
