"""Grafikoni za jedan model iz sačuvanih predikcija, s istim imenima za sva četiri eksperimenta.

    python -m scripts.make_figures --exp exp2 --variant faster_rcnn --pred <put>/predictions_test.json

Pravi u results/<exp>/figures/:
    confusion_matrix_<varijanta>_<skup>.png
    per_class_pr_<varijanta>_<skup>.png
    errors_<varijanta>_<slika>.png   (iste test slike za sve modele)
Postojeće fajlove ne prepisuje (osim uz --overwrite). Koristi predikcije seeda 0.
"""
import argparse
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.evaluation.analysis import analyze, draw_errors, plot_confusion_matrix
from src.evaluation.metrics import (collect_matches, evaluate, get_split_items, image_id,
                                    load_ground_truth, load_predictions)

EXAMPLES = ["12000085", "90100011", "90100012"]  # iste slike kao primjeri eksperimenta 4


def check_against_results(a, mAP50):
    """Zaustavlja ako predikcije ne odgovaraju redu (eksperiment, varijanta, seed 0, skup) u results.csv."""
    with open("results/results.csv", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if (r["experiment"], r["variant"], r["split"], r["seed"])
                == (a.exp, a.variant, a.split, "0")]
    if not rows:
        names = sorted({r["variant"] for r in csv.DictReader(open("results/results.csv", encoding="utf-8"))
                        if r["experiment"] == a.exp})
        sys.exit(f"STOP: nema reda {a.exp}/{a.variant}/seed 0/{a.split}. Varijante: {', '.join(names)}")
    expected = float(rows[-1]["mAP50"])
    if abs(expected - mAP50) > 0.001:
        sys.exit(f"STOP: mAP@0.5 iz predikcija je {mAP50:.4f}, a u results.csv {expected:.4f}. "
                 "Vjerovatno je pogrešan fajl (druga varijanta, seed ili skup).")


def plot_per_class(gts, preds, res, title, path):
    classes = res["per_class"]
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
    ax[0].bar([c["name"] for c in classes.values()], [c["ap50"] for c in classes.values()])
    ax[0].set(ylim=(0, 1.05), title=f"AP@0.5 po klasi ({title})")
    for k, c in classes.items():
        scores, tps, n_gt = collect_matches(gts, preds, 0.5, int(k))
        tp = np.cumsum(tps[np.argsort(-scores)])
        ax[1].plot(tp / n_gt, tp / np.arange(1, len(tp) + 1), label=c["name"])
    ax[1].set(title="Precision-recall (IoU 0.5)", xlabel="recall", ylabel="precision", xlim=(0, 1), ylim=(0, 1.05))
    ax[1].legend()
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--exp", required=True, choices=["exp1", "exp2", "exp3", "exp4"])
    ap.add_argument("--variant", required=True, help="ime varijante kao u results.csv")
    ap.add_argument("--pred", required=True)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--root", default="data/DeepPCB")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    if not Path(a.root).is_dir():
        sys.exit("STOP: nema dataseta. Pokreni: python scripts/download_data.py")
    gts = load_ground_truth(a.split, a.root)
    preds = load_predictions(a.pred)
    res = evaluate(gts, preds)
    check_against_results(a, res["mAP50"])

    out = Path("results", a.exp, "figures")
    out.mkdir(parents=True, exist_ok=True)

    def new(name):
        path = out / name
        if path.exists() and not a.overwrite:
            print("već postoji, preskačem:", path.as_posix())
            return None
        print("pišem:", path.as_posix())
        return path

    an = analyze(gts, preds)
    if path := new(f"confusion_matrix_{a.variant}_{a.split}.png"):
        plot_confusion_matrix(an, path)
    if path := new(f"per_class_pr_{a.variant}_{a.split}.png"):
        plot_per_class(gts, preds, res, f"{a.variant}, {a.split}", path)
    if a.split == "test":
        items = {image_id(i): i for i in get_split_items(a.split, a.root)}
        for img in EXAMPLES:
            if path := new(f"errors_{a.variant}_{img}.png"):
                draw_errors(items[img], gts, preds, path)


if __name__ == "__main__":
    main()
