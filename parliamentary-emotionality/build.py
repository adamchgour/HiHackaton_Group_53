"""Render the figures and white paper, and assemble the offline web presentation."""

import json
import shutil
from pathlib import Path

from figures import write_figures
from whitepaper import build, get_hansard, pp


ROOT = Path(__file__).resolve().parent


def main():
    output = ROOT / "output"
    results = output / "results" / "results.json"
    hansard_csv = results.with_name("hansard_estimates.csv")
    assets = ROOT / "site" / "dist" / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    for image in write_figures(results, output / "figures"):
        shutil.copyfile(image, assets / image.name)
    paper = output / "pdf" / "parliamentary-emotionality.pdf"
    build(results, paper)
    shutil.copyfile(paper, assets / "white-paper.pdf")
    for name in ("contrasts.csv", "estimates.csv", "hansard_estimates.csv"):
        shutil.copyfile(results.with_name(name), assets / name)

    data = json.loads(results.read_text(encoding="utf-8"))
    study = get_hansard(hansard_csv)
    adjusted = study["length_coverage_adjusted", "ctx_negative_high_arousal_fraction"]
    raw_tail = study["day_paired", "nrc_A_q90"]["value"]
    adj_tail = study["length_coverage_adjusted", "nrc_A_q90"]["value"]
    text = {
        "headline": "PMQs had more negative, high-arousal words.",
        "detail": (
            f"Across 36 Commons sittings in 2018, the adjusted PMQs gap was {pp(adjusted['value'])} pp "
            f"(95% interval {pp(adjusted['low'])} to {pp(adjusted['high'])}). "
            f"The upper-tail arousal gap fell from {raw_tail:.4f} to {adj_tail:.4f} after adjustment."
        ),
        "limitation": "This comparison covers 422 PMQ and 509 departmental contributions matched exactly to Hansard.",
    }
    (assets / "data.js").write_text(
        "window.parliamentResults = " + json.dumps(data, ensure_ascii=True) + ";\n" +
        "window.parliamentHansard = " + json.dumps(text, ensure_ascii=True) + ";\n",
        encoding="utf-8",
    )
    archive = shutil.make_archive(str(output / "parliamentary-emotionality-web"), "zip", ROOT / "site" / "dist")
    print(f"Presentation: {ROOT / 'site' / 'dist' / 'index.html'}")
    print(f"White paper: {paper}")
    print(f"Offline presentation: {archive}")


if __name__ == "__main__":
    main()
