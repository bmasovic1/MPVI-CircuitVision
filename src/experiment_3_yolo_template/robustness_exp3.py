"""Robusnost eksperimenta 3: baseline, tt i ttd pod šumom, zamućenjem, promjenom kontrasta i svjetline te pomakom test slike.

Poremećaji se primjenjuju samo na TEST sliku, template ostaje netaknut (src/evaluation/robustness.py). Isti šum za sve modele
(seed 0). Ne trenira ništa: učitava težine koje je trening već sačuvao (runs/exp3_<varijanta>/seed<N>/weights/best.pt).

Vrijedi i kao provjera evaluacije: "clean" red mora dati mAP@0.5 kao red u results.csv za isti model i skup (tolerancija 0.005).

Iz korijena projekta:
  python -m src.experiment_3_yolo_template.robustness_exp3 run --variants baseline tt ttd --seeds 0 1 2 --runs-dir <DRIVE>/runs --out results
  python -m src.experiment_3_yolo_template.robustness_exp3 summary --out results
"""
import argparse
import csv
import glob
from pathlib import Path

import numpy as np

from src.evaluation.robustness import PERTURBATIONS, run_robustness

from .yolo_template import make_channels

EXPERIMENT = "exp3"
VARIANTS = {  # kratko ime -> (ime varijante u results.csv, mode ulaza; None = baseline)
    "baseline": ("yolo_baseline", None),
    "ttd": ("yolo_template_ttd", "ttd"),
    "tt": ("yolo_template_tt", "tt"),
    "d": ("yolo_template_d", "d"),
}
METRICS = ["mAP50", "mAP50_95", "f1", "delta_mAP50"]
CHECK_TOLERANCE = 0.005


# ----------------------------------------------------------------------------- ulaz i model

def weights_path(runs_dir, short, seed):
    return Path(runs_dir) / f"exp3_{VARIANTS[short][0]}" / f"seed{seed}" / "weights" / "best.pt"


def csv_path(out_dir, short, seed):
    return Path(out_dir) / f"robustness_exp3_{VARIANTS[short][0]}_seed{seed}.csv"


def input_array(mode, test, temp):
    """Ulaz za model kao što ga daje cv2.imread na PNG-u iz treninga (BGR redoslijed).

    Trening je čitao PNG pisan kao RGB (T, P, D) preko cv2, a Ultralytics BGR niz ponovo okreće u RGB. Zato se ovdje niz
    predaje okrenut (D, P, T), inače bi model vidio kanale obrnutim redoslijedom. Baseline (T, T, T) je simetričan.
    """
    chans = np.stack([test, test, test], axis=-1) if mode is None else make_channels(mode, test, temp)
    return np.ascontiguousarray(chans[..., ::-1])


def make_predict_fn(weights, mode, imgsz=640, conf=0.001, iou=0.7, max_det=100, device=None):
    """Isti parametri predikcije kao u yolo_baseline.predict, da se "clean" red poklopi s results.csv."""
    from ultralytics import YOLO

    from .yolo_baseline import results_to_preds

    model = YOLO(str(weights))

    def predict(test_img, temp_img, image_id):
        results = model.predict(source=input_array(mode, test_img, temp_img), imgsz=imgsz, conf=conf, iou=iou,
                                max_det=max_det, device=device, verbose=False)
        return results_to_preds(results, [image_id])[image_id]

    return predict


# ----------------------------------------------------------------------------- provjera i pokretanje

def reference_map50(results_csv, variant_name, seed, split):
    """mAP@0.5 iz results.csv za isti model i skup (ili None)."""
    p = Path(results_csv)
    if not p.exists():
        return None
    with open(p, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["variant"] == variant_name and int(r["seed"]) == seed and r["split"] == split:
                return float(r["mAP50"])
    return None


def check_clean(rows, variant_name, seed, split, results_csv, limit=None):
    clean = next(r for r in rows if r["perturbation"] == "clean")
    ref = reference_map50(results_csv, variant_name, seed, split)
    if limit or ref is None:
        print(f"  (provjera s results.csv preskočena: {'--limit' if limit else 'nema reference'})")
        return None
    diff = float(clean["mAP50"]) - ref
    status = "OK" if abs(diff) <= CHECK_TOLERANCE else "UPOZORENJE: ne poklapa se, provjeri redoslijed kanala i parametre"
    print(f"  clean mAP@0.5 = {float(clean['mAP50']):.4f}, results.csv = {ref:.4f}, razlika {diff:+.4f}  {status}")
    return diff


def run(a):
    for short in a.variants:
        name, mode = VARIANTS[short]
        for seed in a.seeds:
            out = csv_path(a.out, short, seed)
            if out.exists() and not a.force:
                print(f"preskačem {out} (već postoji; --force za ponovno računanje)")
                with open(out, newline="", encoding="utf-8") as f:  # provjera "clean" reda vrijedi i za već gotove modele
                    check_clean(list(csv.DictReader(f)), name, seed, a.split, a.results_csv, a.limit)
                continue
            w = weights_path(a.runs_dir, short, seed)
            if not w.exists():
                raise SystemExit(f"Nema težina: {w}")
            print(f"\n===== {name}, seed {seed} ({a.split}) =====")
            rows = run_robustness(make_predict_fn(w, mode, device=a.device), EXPERIMENT, name, split=a.split,
                                  out_csv=out, limit=a.limit)
            check_clean(rows, name, seed, a.split, a.results_csv, a.limit)


# ----------------------------------------------------------------------------- sažetak preko seedova

def aggregate(rows):
    """{(varijanta, poremećaj, nivo): {metrika: (prosjek, odstupanje, broj seedova)}}; odstupanje je uzoračko (ddof=1)."""
    groups = {}
    for r in rows:
        groups.setdefault((r["variant"], r["perturbation"], float(r["level"])), []).append(r)
    out = {}
    for key, rs in groups.items():
        out[key] = {}
        for m in METRICS:
            v = np.array([float(r[m]) for r in rs])
            out[key][m] = (float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0, len(v))
    return out


def _conditions():
    return [("clean", 0.0)] + [(n, float(lv)) for n, p in PERTURBATIONS.items() for lv in p["levels"]]


def summary(a):
    names = [VARIANTS[v][0] for v in a.variants]
    rows = []
    for short in a.variants:
        for p in sorted(glob.glob(str(Path(a.out) / f"robustness_exp3_{VARIANTS[short][0]}_seed*.csv"))):
            with open(p, newline="", encoding="utf-8") as f:
                rows.extend(csv.DictReader(f))
    if not rows:
        raise SystemExit("Nema robustness_exp3_*_seed*.csv fajlova u " + str(a.out))
    agg = aggregate(rows)
    out = Path(a.out)

    with open(out / "robustness_exp3_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["variant", "perturbation", "level", "n_seeds"] + [f"{m}_{s}" for m in METRICS for s in ("mean", "std")])
        for n in names:
            for cond, lv in _conditions():
                d = agg.get((n, cond, lv))
                if d:
                    w.writerow([n, cond, f"{lv:g}", d["mAP50"][2]] + [round(d[m][i], 4) for m in METRICS for i in (0, 1)])

    def table(metric, title, with_std):
        lines = [f"**{title}**", "", "| Poremećaj | nivo | " + " | ".join(names) + " |", "|---|---|" + "---|" * len(names)]
        for cond, lv in _conditions():
            cells = []
            for n in names:
                d = agg.get((n, cond, lv))
                cells.append("-" if not d else (f"{d[metric][0]:.4f} ± {d[metric][1]:.4f}" if with_std else f"{d[metric][0]:+.4f}"))
            lines.append(f"| {cond} | {'' if cond == 'clean' else f'{lv:g}'} | " + " | ".join(cells) + " |")
        return "\n".join(lines)

    n_seeds = sorted({agg[k]["mAP50"][2] for k in agg})
    text = (table("mAP50", "mAP@0.5 (prosjek ± odstupanje preko seedova)", True) + "\n\n"
            + table("delta_mAP50", "Promjena mAP@0.5 u odnosu na neizmijenjene slike (prosjek)", False)
            + f"\n\nBroj seedova po ćeliji: {', '.join(str(x) for x in n_seeds)}. Poremećaji se primjenjuju samo na test sliku; "
              "template ostaje netaknut.\n")
    (out / "robustness_exp3_summary.md").write_text(text, encoding="utf-8")
    print(text)
    _plot(agg, names, out / "robustness_exp3.png")
    print("Zapisano:", out / "robustness_exp3_summary.md", out / "robustness_exp3_summary.csv", out / "robustness_exp3.png")


def _plot(agg, names, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    kinds = list(PERTURBATIONS)
    fig, axes = plt.subplots(1, len(kinds), figsize=(3.6 * len(kinds), 3.8), sharey=True)
    for ax, kind in zip(axes, kinds):
        levels = PERTURBATIONS[kind]["levels"]
        for n in names:
            m = [agg.get((n, kind, float(lv)), {}).get("mAP50") for lv in levels]
            xs = [lv for lv, v in zip(levels, m) if v]
            line = ax.errorbar(xs, [v[0] for v in m if v], yerr=[v[1] for v in m if v], marker="o", capsize=3, label=n)
            clean = agg.get((n, "clean", 0.0), {}).get("mAP50")
            if clean:
                ax.axhline(clean[0], color=line[0].get_color(), linestyle=":", linewidth=0.8)
        ax.set_title(kind + (" (px)" if kind == "shift" else ""))
        ax.set_xlabel("nivo")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("mAP@0.5")
    axes[-1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="vrti modele na pokvarenim slikama; jedan CSV po modelu i seedu")
    r.add_argument("--variants", nargs="+", default=["baseline", "tt", "ttd"], choices=list(VARIANTS))
    r.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    r.add_argument("--runs-dir", required=True, help="folder s runs/exp3_<varijanta>/seed<N>/weights/best.pt")
    r.add_argument("--split", default="test", choices=["val", "test"])
    r.add_argument("--out", default="results")
    r.add_argument("--results-csv", default="results/results.csv", help="za provjeru 'clean' reda")
    r.add_argument("--limit", type=int, help="samo prvih N slika (brza proba)")
    r.add_argument("--force", action="store_true", help="ponovo izračunaj i ako CSV već postoji")
    r.add_argument("--device", default=None)
    s = sub.add_parser("summary", help="prosjek ± odstupanje preko seedova: tabela, CSV i graf")
    s.add_argument("--variants", nargs="+", default=["baseline", "tt", "ttd"], choices=list(VARIANTS))
    s.add_argument("--out", default="results")
    a = ap.parse_args()
    run(a) if a.cmd == "run" else summary(a)


if __name__ == "__main__":
    main()
