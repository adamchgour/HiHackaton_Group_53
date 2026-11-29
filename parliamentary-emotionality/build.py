"""Render the figures and white paper, and assemble the offline web presentation."""

import csv
import json
import shutil
from pathlib import Path

from figures import write_figures
from whitepaper import build, get_hansard


ROOT = Path(__file__).resolve().parent


def main():
    output = ROOT / "output"
    results = output / "results" / "results.json"
    hansard_csv = results.with_name("hansard_estimates.csv")
    assets = ROOT / "site" / "dist" / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    write_figures(results, output / "figures")
    paper = output / "pdf" / "parliamentary-emotionality.pdf"
    build(results, paper)
    shutil.copyfile(paper, assets / "white-paper.pdf")
    data = json.loads(results.read_text(encoding="utf-8"))
    topics_csv = results.with_name("italian_topics.csv")
    with topics_csv.open("w", encoding="utf-8", newline="") as handle:
        fields = ("phase", "group", "metric", "n", "value", "low", "high")
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for phase, study in data["italian_topics"]["phases"].items():
            for group, estimates in study["estimates"].items():
                for metric, stats in estimates.items():
                    writer.writerow({"phase": phase, "group": group, "metric": metric,
                                     "n": study["n"][group], **stats})
            for metric, stats in study["contrast"].items():
                writer.writerow({"phase": phase, "group": "immigration_minus_finance", "metric": metric,
                                 "n": sum(study["n"].values()), **stats})
    for name in ("contrasts.csv", "estimates.csv", "hansard_estimates.csv", "italian_topics.csv"):
        shutil.copyfile(results.with_name(name), assets / name)

    study = get_hansard(hansard_csv)
    data["hansard"] = {"negative": study["length_coverage_adjusted", "ctx_negative_high_arousal_fraction"]["value"]}
    model = results.with_name("debate_model.json")
    data["debate_model"] = json.loads(model.read_text(encoding="utf-8"))
    shutil.copyfile(model, assets / model.name)
    (assets / "data.js").write_text(
        "window.parliamentResults = " + json.dumps(data, ensure_ascii=True) + ";\n",
        encoding="utf-8",
    )
    archive = shutil.make_archive(str(output / "parliamentary-emotionality-web"), "zip", ROOT / "site" / "dist")
    print(f"Presentation: {ROOT / 'site' / 'dist' / 'index.html'}")
    print(f"White paper: {paper}")
    print(f"Offline presentation: {archive}")


if __name__ == "__main__":
    main()
