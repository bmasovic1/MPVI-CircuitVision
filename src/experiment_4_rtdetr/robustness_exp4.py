"""Robusnost eksperimenta 4: RT-DETR pod šumom, zamućenjem, promjenom kontrasta i svjetline te pomakom test slike.

Poremećaji se primjenjuju samo na TEST sliku (src/evaluation/robustness.py). Varijanta rtdetr ne koristi template, pa je za nju pomak
samo kontrola; za template varijante (ttd) pomak narušava poravnanje test i template slike. Isti šum kao za ostale modele (seed 0). Ne trenira ništa:
učitava težine koje je trening već sačuvao (runs/exp4_rtdetr/seed<N>/weights/best.pt).

Vrijedi i kao provjera evaluacije: "clean" red mora dati mAP@0.5 kao test red u results_exp4.csv (ili results.csv) za isti
seed (tolerancija 0.005). Ako ne, rezultate robusnosti ne treba tumačiti.

Iz korijena projekta:
  python -m src.experiment_4_rtdetr.robustness_exp4 run --seeds 0 1 2 --runs-dir <DRIVE>/runs --out <DRIVE>/results/robustness_exp4 \
      --results-csv <DRIVE>/results/results_exp4.csv
  python -m src.experiment_4_rtdetr.robustness_exp4 summary --out <DRIVE>/results/robustness_exp4
  python -m src.experiment_4_rtdetr.robustness_exp4 plot --summary-csv results/exp4/robustness_summary.csv \
      --baseline-summary results/exp3/robustness_summary.csv      # RT-DETR naspram YOLO baselinea na istom grafu
"""
import argparse
import csv
import glob
from pathlib import Path

import numpy as np

from src.evaluation.robustness import PERTURBATIONS, run_robustness

EXPERIMENT = "exp4"
VARIANTS = {"rtdetr": "rtdetr", "ttd": "rtdetr_template_ttd", "tt": "rtdetr_template_tt"}  # kratko ime -> ime varijante u results.csv
MODES = {"rtdetr": None, "ttd": "ttd", "tt": "tt"}  # kratko ime -> mode ulaza (None = samo test slika, (T, T, T))
METRICS = ["mAP50", "mAP50_95", "f1", "delta_mAP50"]
CHECK_TOLERANCE = 0.005
BASELINE_NAME = "yolo_baseline"  # Berinov baseline: ista vrsta ulaza (samo test slika), služi za poređenje na grafu


# ----------------------------------------------------------------------------- ulaz i model

def weights_path(runs_dir, short, seed):
    return Path(runs_dir) / f"{EXPERIMENT}_{VARIANTS[short]}" / f"seed{seed}" / "weights" / "best.pt"


def csv_path(out_dir, short, seed):
    return Path(out_dir) / f"robustness_{EXPERIMENT}_{VARIANTS[short]}_seed{seed}.csv"


def input_array(test, temp=None, mode=None):
    """Ulaz za model kao što ga daje cv2.imread na PNG-u iz treninga (BGR redoslijed).

    mode=None: (T, T, T) kao u treningu bez templatea; kanali su jednaki, pa redoslijed BGR/RGB nije bitan.
    mode="ttd"/"tt": kanali iz eksperimenta 3 (make_channels); trening je čitao PNG pisan kao RGB, a Ultralytics BGR niz
    ponovo okreće u RGB, zato se niz ovdje predaje okrenut (isto kao u robustness_exp3.input_array).
    """
    if mode is None:
        chans = np.stack([test, test, test], axis=-1)
    else:
        from src.experiment_3_yolo_template.yolo_template import make_channels

        chans = make_channels(mode, test, temp)
    return np.ascontiguousarray(chans[..., ::-1])


def make_predict_fn(weights, mode=None, imgsz=640, conf=0.001, max_det=100, device=None):
    """Isti parametri predikcije kao u rtdetr.predict, da se "clean" red poklopi s rezultatima treniranja.

    RT-DETR nema NMS, pa nema ni praga 'iou'.
    """
    from ultralytics import RTDETR

    from .rtdetr import results_to_preds

    model = RTDETR(str(weights))

    def predict(test_img, temp_img, image_id):  # temp_img se koristi samo kad je mode zadan (ttd, tt)
        results = model.predict(source=input_array(test_img, temp_img, mode), imgsz=imgsz, conf=conf, max_det=max_det,
                                device=device, verbose=False)
        return results_to_preds(results, [image_id])[image_id]

    return predict


# ----------------------------------------------------------------------------- provjera i pokretanje

def reference_map50(results_csv, variant_name, seed, split):
    """mAP@0.5 iz results.csv / results_exp4.csv za isti model i skup (ili None)."""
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
    if limit:
        print("  (provjera s rezultatima treniranja preskočena: --limit)")
        return None
    if ref is None:
        print(f"  UPOZORENJE: nema reference za {variant_name}, seed {seed}, {split} u {results_csv}; "
              "provjera \"clean\" reda NIJE urađena (provjeri --results-csv)")
        return None
    diff = float(clean["mAP50"]) - ref
    status = "OK" if abs(diff) <= CHECK_TOLERANCE else "UPOZORENJE: ne poklapa se, provjeri parametre predikcije i ulaz"
    print(f"  clean mAP@0.5 = {float(clean['mAP50']):.4f}, referenca = {ref:.4f}, razlika {diff:+.4f}  {status}")
    return diff


def run(a):
    for short in a.variants:
        name = VARIANTS[short]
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
            rows = run_robustness(make_predict_fn(w, MODES[short], device=a.device), EXPERIMENT, name, split=a.split,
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
    names = [VARIANTS[v] for v in a.variants]
    rows = []
    for short in a.variants:
        for p in sorted(glob.glob(str(Path(a.out) / f"robustness_{EXPERIMENT}_{VARIANTS[short]}_seed*.csv"))):
            with open(p, newline="", encoding="utf-8") as f:
                rows.extend(csv.DictReader(f))
    if not rows:
        raise SystemExit(f"Nema robustness_{EXPERIMENT}_*_seed*.csv fajlova u {a.out}")
    agg = aggregate(rows)
    out = Path(a.out)

    with open(out / f"robustness_{EXPERIMENT}_summary.csv", "w", newline="", encoding="utf-8") as f:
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
              "Za rtdetr (bez templatea) je pomak samo kontrola; za template varijante pomak narušava poravnanje test i template slike.\n")
    (out / f"robustness_{EXPERIMENT}_summary.md").write_text(text, encoding="utf-8")
    print(text)
    _plot(agg, names, out / f"robustness_{EXPERIMENT}.png")
    print("Zapisano:", out / f"robustness_{EXPERIMENT}_summary.md", out / f"robustness_{EXPERIMENT}_summary.csv",
          out / f"robustness_{EXPERIMENT}.png")


_COLORS = {"rtdetr": "#B279A2", "yolo_baseline": "#4C78A8", "yolo_template_tt": "#54A24B", "yolo_template_ttd": "#F58518",
           "yolo_template_d": "#9D755D"}
_TITLES = {"noise": "šum (sigma)", "blur": "zamućenje (radijus)", "contrast": "kontrast (faktor)",
           "brightness": "svjetlina (faktor)", "shift": "horizontalni pomak (px)"}


def load_summary(path):
    """Učitaj robustness_*_summary.csv (prosjek i odstupanje po uslovu) u isti oblik kao aggregate()."""
    agg = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            key = (r["variant"], r["perturbation"], float(r["level"]))
            agg[key] = {m: (float(r[f"{m}_mean"]), float(r[f"{m}_std"]), int(r["n_seeds"])) for m in METRICS
                        if f"{m}_mean" in r}
    return agg


def _plot(agg, names, out_png):
    """Po jedan panel za svaku vrstu poremećaja; nivoi su ravnomjerno raspoređeni, a sjenčani pojas je odstupanje."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11})
    kinds = list(PERTURBATIONS)
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.4), sharey=True)
    for ax, kind in zip(axes.flat, kinds):
        levels = PERTURBATIONS[kind]["levels"]
        idx = list(range(len(levels)))
        for n in names:
            pts = [(i, agg.get((n, kind, float(lv)), {}).get("mAP50")) for i, lv in zip(idx, levels)]
            pts = [(i, v) for i, v in pts if v]
            if not pts:
                continue
            c = _COLORS.get(n, None)
            xs = [i for i, _ in pts]
            m = np.array([v[0] for _, v in pts])
            sd = np.array([v[1] for _, v in pts])
            ax.plot(xs, m, marker="o", color=c, label=n.replace("yolo_", "").replace("template_", ""), linewidth=1.8)
            ax.fill_between(xs, m - sd, m + sd, color=c, alpha=0.15, linewidth=0)
            clean = agg.get((n, "clean", 0.0), {}).get("mAP50")
            if clean:
                ax.axhline(clean[0], color=c, linestyle=":", linewidth=0.9, alpha=0.8)
        ax.set_xticks(idx, [f"{lv:g}" for lv in levels])
        ax.set_xlim(-0.3, len(levels) - 0.7)
        ax.set_title(_TITLES.get(kind, kind))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.3)
    axes.flat[len(kinds)].axis("off")
    h, l = axes.flat[0].get_legend_handles_labels()
    axes.flat[len(kinds)].legend(h, l, loc="center", fontsize=11, frameon=False,
                                 title="točkasta linija: neizmijenjene slike\nsjenka: odstupanje preko seedova")
    for a in (axes[0, 0], axes[1, 0]):
        a.set_ylabel("mAP@0.5 (test)")
    fig.suptitle("Robustnost na poremećaje testne slike", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def plot_from_summary(a):
    agg = load_summary(a.summary_csv)
    names = [VARIANTS[v] for v in a.variants]
    if a.baseline_summary:  # YOLO baseline na istom grafu (isti ulaz: samo test slika)
        base = load_summary(a.baseline_summary)
        agg.update({k: v for k, v in base.items() if k[0] == BASELINE_NAME})
        names = [BASELINE_NAME] + names
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    _plot(agg, names, a.out)
    print("Zapisano:", a.out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="vrti modele na pokvarenim slikama; jedan CSV po modelu i seedu")
    r.add_argument("--variants", nargs="+", default=["rtdetr"], choices=list(VARIANTS))
    r.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    r.add_argument("--runs-dir", required=True, help="folder s runs/exp4_rtdetr/seed<N>/weights/best.pt")
    r.add_argument("--split", default="test", choices=["val", "test"])
    r.add_argument("--out", default="results/exp4/robustness")
    r.add_argument("--results-csv", default="results/results.csv",
                   help="za provjeru 'clean' reda (kod tebe: <DRIVE>/results/results_exp4.csv)")
    r.add_argument("--limit", type=int, help="samo prvih N slika (brza proba)")
    r.add_argument("--force", action="store_true", help="ponovo izračunaj i ako CSV već postoji")
    r.add_argument("--device", default=None)
    s = sub.add_parser("summary", help="prosjek ± odstupanje preko seedova: tabela, CSV i graf")
    s.add_argument("--variants", nargs="+", default=["rtdetr"], choices=list(VARIANTS))
    s.add_argument("--out", default="results/exp4/robustness")
    pl = sub.add_parser("plot", help="nacrtaj graf iz robustness_exp4_summary.csv (bez GPU-a i bez pojedinačnih CSV-ova)")
    pl.add_argument("--summary-csv", default="results/exp4/robustness_summary.csv")
    pl.add_argument("--baseline-summary", help="robustness_exp3_summary.csv: dodaje YOLO baseline na isti graf")
    pl.add_argument("--variants", nargs="+", default=["rtdetr"], choices=list(VARIANTS))
    pl.add_argument("--out", default="results/exp4/figures/robustness_exp4.png")
    a = ap.parse_args()
    {"run": run, "summary": summary, "plot": plot_from_summary}[a.cmd](a)


if __name__ == "__main__":
    main()