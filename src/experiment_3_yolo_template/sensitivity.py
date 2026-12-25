"""Analiza osjetljivosti: test skup s cijelom slikom 44000020 i bez nje.

Slika 44000020_test.jpg ima ucrtane okvire i nazive klasa u samim pikselima (docs/DATASET.md). Odluka je unaprijed definisana:
svi rezultati se prijavljuju i na cijelom službenom test skupu i bez te slike, a slika se ne izuzima zavisno od rezultata.
Ne treba GPU ni treniranje: čita već sačuvane predikcije results/exp3_<varijanta>/seed<N>/predictions_test.json.

  python -m src.experiment_3_yolo_template.sensitivity --results-dir results --out results/exp3
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from src.evaluation.metrics import drop_images, evaluate, load_ground_truth, load_predictions

EXCLUDE = ["44000020"]
VARIANTS = ["yolo_baseline", "yolo_template_ttd", "yolo_template_tt", "yolo_template_d"]
METRICS = [("mAP50", "mAP@0.5"), ("mAP50_95", "mAP@0.5:0.95"), ("f1", "F1")]


def summarize(res):
    return {"mAP50": res["mAP50"], "mAP50_95": res["mAP50_95"], "f1": res["best_f1_iou50"]["f1"]}


def compare_full_vs_excluded(gts, preds, exclude=EXCLUDE):
    """Metrike na cijelom skupu i bez izuzetih slika; vraća (puni, bez)."""
    full = summarize(evaluate(gts, preds))
    g2, p2 = drop_images(gts, preds, exclude)
    return full, summarize(evaluate(g2, p2))


def run(results_dir, out_dir, seeds=(0, 1, 2), variants=VARIANTS, root="data/DeepPCB"):
    gts = load_ground_truth("test", root)
    rows = []
    for variant in variants:
        for seed in seeds:
            path = Path(results_dir) / f"exp3_{variant}" / f"seed{seed}" / "predictions_test.json"
            if not path.exists():
                print(f"preskačem {path} (nema fajla)")
                continue
            full, part = compare_full_vs_excluded(gts, load_predictions(path))
            row = {"variant": variant, "seed": seed}
            for k, _ in METRICS:
                row[f"{k}_full"], row[f"{k}_excl"] = round(full[k], 4), round(part[k], 4)
                row[f"{k}_delta"] = round(part[k] - full[k], 4)
            rows.append(row)
            print(f"{variant} seed {seed}: mAP@0.5 {full['mAP50']:.4f} -> {part['mAP50']:.4f}")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise SystemExit("Nema predikcija za analizu.")
    with open(out / "sensitivity_44000020.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = ["| Varijanta | seedova | " + " | ".join(f"{n} (cijeli / bez / razlika)" for _, n in METRICS) + " |",
             "|---|---|" + "---|" * len(METRICS)]
    for variant in variants:
        rs = [r for r in rows if r["variant"] == variant]
        if not rs:
            continue
        cells = []
        for k, _ in METRICS:
            m = {s: float(np.mean([r[f"{k}_{s}"] for r in rs])) for s in ("full", "excl", "delta")}
            cells.append(f"{m['full']:.4f} / {m['excl']:.4f} / {m['delta']:+.4f}")
        lines.append(f"| {variant} | {len(rs)} | " + " | ".join(cells) + " |")
    text = "\n".join(lines) + f"\n\nIzuzeta slika: {', '.join(EXCLUDE)}. Skup: službeni test (500 slika). Vrijednosti su prosjek preko seedova.\n"
    (out / "sensitivity_44000020.md").write_text(text, encoding="utf-8")
    print("\n" + text)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--out", default="results/exp3")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--root", default="data/DeepPCB")
    a = ap.parse_args()
    run(a.results_dir, a.out, a.seeds, root=a.root)


if __name__ == "__main__":
    main()
