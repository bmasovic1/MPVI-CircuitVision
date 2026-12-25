"""Mjerenje vremena inferencije, upis rezultata u results/results.csv i tabela poređenja eksperimenata.

Upis rezultata jednog eksperimenta iz fajla s predikcijama:
  python -m src.evaluation.compare add --experiment exp3 --variant yolo_template --seed 0 \
      --pred results/exp3/predictions_val.json --split val --ms 12.4 --hardware "Colab T4"
Tabela poređenja i grafovi:
  python -m src.evaluation.compare table --split val --out results/exp3 --plots-out results/exp3/figures --experiment exp3

Kolone results.csv prate docs/FORMAT.md. Precision, recall i F1 u njemu su pri pragu pouzdanosti s najboljim F1
(IoU 0.5), da ne zavise od proizvoljnog praga.

Vrijeme inferencije (iz koda adaptera):
  imgs = [ucitana_slika_1, ucitana_slika_2, ...]        # slike unaprijed učitane, učitavanje se ne mjeri
  t = measure_inference_time(lambda x: model(x), imgs)  # batch 1; na GPU-u proslijediti sync=torch.cuda.synchronize
  t["ms_mean"]
"""
import argparse
import csv
import platform
import subprocess
import time
from pathlib import Path

import numpy as np

from .metrics import evaluate, load_ground_truth, load_predictions, validate_predictions

COLUMNS = ["experiment", "variant", "seed", "split", "mAP50", "mAP50_95", "mAP33",
           "precision", "recall", "f1", "ms_per_image", "hardware", "commit"]
DEFAULT_CSV = "results/results.csv"


# ----------------------------------------------------------------------------- vrijeme inferencije

def describe_hardware():
    parts = []
    try:
        import torch  # type: ignore 
        if torch.cuda.is_available():
            parts.append(torch.cuda.get_device_name(0))
    except Exception:
        pass
    parts.append(platform.processor() or platform.machine())
    return ", ".join(p for p in parts if p)


def measure_inference_time(predict, images, warmup=10, runs=100, sync=None):
    """Prosječno vrijeme jedne inferencije u ms. Protokol za sve modele: batch 1, 10 zagrijavanja, prosjek 100 slika.

    predict: funkcija koja prima jedan element iz images; images: unaprijed učitani ulazi (ako ih je manje
    od 'runs', ciklično se ponavljaju); sync: funkcija za sinhronizaciju GPU-a (npr. torch.cuda.synchronize).
    """
    n = len(images)
    for i in range(warmup):
        predict(images[i % n])
    if sync:
        sync()
    times = []
    for i in range(runs):
        x = images[i % n]
        t0 = time.perf_counter()
        predict(x)
        if sync:
            sync()
        times.append((time.perf_counter() - t0) * 1000)
    return {"ms_mean": float(np.mean(times)), "ms_std": float(np.std(times)), "ms_median": float(np.median(times)),
            "runs": runs, "warmup": warmup, "hardware": describe_hardware()}


# ----------------------------------------------------------------------------- results.csv

def _git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              timeout=5).stdout.strip()
    except Exception:
        return ""


def result_row(experiment, variant, seed, split, res, ms_per_image=None, hardware=None):
    """Red za results.csv iz rezultata funkcije evaluate()."""
    best = res["best_f1_iou50"]
    return {
        "experiment": experiment, "variant": variant, "seed": seed, "split": split,
        "mAP50": round(res["mAP50"], 4), "mAP50_95": round(res["mAP50_95"], 4), "mAP33": round(res["mAP33"], 4),
        "precision": round(best["precision"], 4), "recall": round(best["recall"], 4), "f1": round(best["f1"], 4),
        "ms_per_image": "" if ms_per_image is None else round(float(ms_per_image), 2),
        "hardware": hardware or "", "commit": _git_commit(),
    }


def append_result(row, path=DEFAULT_CSV):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    new = not p.exists() or p.stat().st_size == 0
    with open(p, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        if new:
            w.writeheader()
        w.writerow({c: row.get(c, "") for c in COLUMNS})


def read_results(path=DEFAULT_CSV):
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            for k in ["mAP50", "mAP50_95", "mAP33", "precision", "recall", "f1", "ms_per_image"]:
                r[k] = float(r[k]) if r.get(k, "") != "" else None
            rows.append(r)
    return rows


# ----------------------------------------------------------------------------- tabela poređenja

METRICS = [("mAP50", "mAP@0.5"), ("mAP50_95", "mAP@0.5:0.95"), ("mAP33", "mAP@0.33"),
           ("precision", "P"), ("recall", "R"), ("f1", "F1"), ("ms_per_image", "ms/slika")]


def aggregate(rows, split):
    """Grupiše po (eksperiment, varijanta) i računa prosjek i odstupanje preko seedova."""
    groups = {}
    for r in rows:
        if r["split"] == split:
            groups.setdefault((r["experiment"], r["variant"]), []).append(r)
    out = []
    for (exp, var), rs in groups.items():
        entry = {"experiment": exp, "variant": var, "n": len(rs),
                 "hardware": sorted({r["hardware"] for r in rs if r["hardware"]})}
        for key, _ in METRICS:
            vals = [r[key] for r in rs if r[key] is not None]
            entry[key] = (float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else None) if vals else None
        out.append(entry)
    return sorted(out, key=lambda e: -(e["mAP50"][0] if e["mAP50"] else -1))


def _fmt(v, digits=3):
    if v is None:
        return "-"
    m, s = v
    return f"{m:.{digits}f}" if s is None else f"{m:.{digits}f} ± {s:.{digits}f}"


def comparison_table(rows, split):
    """Markdown tabela poređenja (prosjek ± odstupanje preko seedova)."""
    agg = aggregate(rows, split)
    head = ["Eksperiment", "Varijanta", "seedova"] + [n for _, n in METRICS]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for e in agg:
        cells = [e["experiment"], e["variant"], str(e["n"])]
        cells += [_fmt(e[k], 1 if k == "ms_per_image" else 3) for k, _ in METRICS]
        lines.append("| " + " | ".join(cells) + " |")
    hw = sorted({h for e in agg for h in e["hardware"]})
    notes = [f"\nSkup: `{split}`. Vrijednosti su prosjek ± odstupanje preko seedova; P, R i F1 su pri pragu pouzdanosti "
             "s najboljim F1 (IoU 0.5). Razlike manje od odstupanja između seedova ne treba tumačiti kao poboljšanje."]
    if hw:
        notes.append("Hardver: " + "; ".join(hw) + ".")
    if len(hw) > 1:
        notes.append("**Upozorenje:** vrijeme je mjereno na različitom hardveru, pa ms/slika nije uporediv.")
    return "\n".join(lines) + "\n" + "\n".join(notes) + "\n"


_PALETTE = ["#4C78A8", "#F58518", "#54A24B", "#B279A2", "#E45756", "#72B7B2", "#9D755D", "#BAB0AC"]


def _style(ax, grid="y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis=grid, alpha=0.3)
    ax.set_axisbelow(True)


def _experiment_colors(agg):
    exps = sorted({e["experiment"] for e in agg})
    return {x: _PALETTE[i % len(_PALETTE)] for i, x in enumerate(exps)}


def _label(e):
    return f"{e['variant']}\n({e['experiment']}, {e['n']} seeda)"


def filter_experiment(rows, experiment):
    """Samo redovi jednog eksperimenta (npr. exp3), da se grafikoni eksperimenata ne miješaju."""
    return [r for r in rows if r["experiment"] == experiment]


def plot_comparison(rows, split, out_dir):
    """Grafikoni poređenja: mAP po varijantama, pregled metrika, pojedinačni seedovi i tačnost naspram brzine.

    Boja označava eksperiment, osa počinje od nule (osim grafa pojedinačnih seedova, gdje je tačkama dovoljna lokalna
    skala), a crtice pokazuju odstupanje preko seedova.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11})
    agg = [e for e in aggregate(rows, split) if e["mAP50"]]
    if not agg:
        return
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    colors = _experiment_colors(agg)
    n = len(agg)
    xs = np.arange(n)

    # 1) mAP@0.5 i mAP@0.5:0.95 po varijantama (isti redoslijed u svim grafovima: od najboljeg mAP@0.5)
    fig, ax = plt.subplots(figsize=(max(6.5, 1.5 * n + 1.5), 4.8))
    w = 0.38
    for i, e in enumerate(agg):
        c = colors[e["experiment"]]
        for off, key, alpha in ((-w / 2, "mAP50", 1.0), (w / 2, "mAP50_95", 0.5)):
            if e[key]:
                m, sd = e[key]
                ax.bar(i + off, m, w, yerr=sd or 0, capsize=3, color=c, alpha=alpha)
                ax.text(i + off, m + (sd or 0) + 0.015, f"{m:.3f}", ha="center", va="bottom", fontsize=7.5, rotation=90)
    ax.set_xticks(xs, [_label(e) for e in agg], fontsize=8)
    ax.set_ylabel("vrijednost")
    ax.set_ylim(0, 1.22)
    ax.set_title(f"Poređenje varijanti, skup {split} (prosjek ± odstupanje preko seedova)")
    handles = [Patch(color="#555555", label="mAP@0.5"), Patch(color="#555555", alpha=0.5, label="mAP@0.5:0.95")]
    handles += [Patch(color=c, label=x) for x, c in colors.items()]
    ax.legend(handles=handles, fontsize=8, ncol=len(handles), loc="upper center", bbox_to_anchor=(0.5, -0.18), frameon=False)
    _style(ax)
    fig.tight_layout()
    fig.savefig(out / f"comparison_map_{split}.png", dpi=200)
    plt.close(fig)

    # 2) pregled metrika: mAP@0.5, mAP@0.5:0.95, odziv i F1, jedna grupa stubaca po metrici
    keys = [("mAP50", "mAP@0.5"), ("mAP50_95", "mAP@0.5:0.95"), ("recall", "Recall"), ("f1", "F1")]
    fig, ax = plt.subplots(figsize=(max(7, 1.6 * len(keys) + 0.55 * n), 4.8))
    bw = 0.8 / n
    for i, e in enumerate(agg):
        c = _PALETTE[i % len(_PALETTE)]
        pos = np.arange(len(keys)) + (i - (n - 1) / 2) * bw
        vals = [e[k][0] if e[k] else 0 for k, _ in keys]
        errs = [(e[k][1] or 0) if e[k] else 0 for k, _ in keys]
        ax.bar(pos, vals, bw, yerr=errs, capsize=2.5, color=c, label=f"{e['variant']} ({e['experiment']})")
        for xp, v, er in zip(pos, vals, errs):
            ax.text(xp, v + er + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=7, rotation=90)
    ax.set_xticks(np.arange(len(keys)), [name for _, name in keys])
    ax.set_ylim(0, 1.2)
    ax.set_ylabel("vrijednost")
    ax.set_title(f"Pregled metrika, skup {split} (prosjek ± odstupanje preko seedova)")
    ax.legend(fontsize=8, ncol=min(n, 4), loc="upper center", bbox_to_anchor=(0.5, -0.1), frameon=False)
    _style(ax)
    fig.tight_layout()
    fig.savefig(out / f"comparison_metrics_{split}.png", dpi=200)
    plt.close(fig)

    # 3) pojedinačni seedovi: koliko se rezultati razlikuju unutar iste varijante
    fig, ax = plt.subplots(figsize=(max(6.5, 1.4 * n + 1.5), 4.2))
    for i, e in enumerate(agg):
        vals = [r["mAP50"] for r in rows if r["split"] == split and r["experiment"] == e["experiment"]
                and r["variant"] == e["variant"] and r["mAP50"] is not None]
        jitter = np.linspace(-0.12, 0.12, len(vals)) if len(vals) > 1 else [0]
        ax.scatter(i + np.array(jitter), vals, s=28, color=colors[e["experiment"]], alpha=0.85, zorder=3)
        ax.scatter([i], [e["mAP50"][0]], marker="_", s=900, color="black", linewidths=2, zorder=4)
    ax.set_xticks(xs, [_label(e) for e in agg], fontsize=8)
    ax.set_ylabel("mAP@0.5")
    ax.set_title(f"mAP@0.5 po seedovima, skup {split} (crna crta je prosjek)")
    _style(ax)
    fig.tight_layout()
    fig.savefig(out / f"comparison_seeds_{split}.png", dpi=200)
    plt.close(fig)

    # 4) tačnost naspram brzine; vrijeme varira između pokretanja, pa su prikazana oba odstupanja
    timed = [e for e in agg if e["ms_per_image"]]
    if timed:
        fig, ax = plt.subplots(figsize=(10, 4.8))
        markers = "osD^v<>Pph*X"
        for i, e in enumerate(timed):
            c = colors[e["experiment"]]
            ax.errorbar(e["ms_per_image"][0], e["mAP50"][0], xerr=e["ms_per_image"][1] or 0, yerr=e["mAP50"][1] or 0,
                        fmt=markers[i % len(markers)], color=c, capsize=3,
                        label=f'{e["variant"]}  ({e["mAP50"][0]:.3f}, {e["ms_per_image"][0]:.1f} ms)')
        # legenda umjesto natpisa uz tačke, jer se natpisi bliskih modela preklapaju
        ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8, frameon=False,
                  title="varijanta (mAP@0.5, vrijeme)", title_fontsize=8)
        hw = sorted({h for e in timed for h in e["hardware"]})
        ax.set_xlabel("vrijeme po slici [ms]" + (f" ({'; '.join(hw)})" if hw else ""))
        ax.set_ylabel("mAP@0.5")
        ax.set_title(f"Tačnost naspram brzine, skup {split}")
        ax.text(0.99, 0.02, "vodoravne crtice: odstupanje vremena preko seedova (varira i zbog Colab GPU-a)", transform=ax.transAxes, ha="right", fontsize=7.5, color="#666666")
        _style(ax, grid="both")
        fig.tight_layout()
        fig.savefig(out / f"comparison_speed_{split}.png", dpi=200)
        plt.close(fig)


# ----------------------------------------------------------------------------- CLI

def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a_ = sub.add_parser("add", help="izračunaj metrike iz predikcija i upiši red u results.csv")
    a_.add_argument("--experiment", required=True)
    a_.add_argument("--variant", required=True)
    a_.add_argument("--seed", type=int, default=0)
    a_.add_argument("--pred", required=True)
    a_.add_argument("--split", default="val", choices=["val", "test"])
    a_.add_argument("--root", default="data/DeepPCB")
    a_.add_argument("--conf", type=float, default=0.25)
    a_.add_argument("--ms", type=float, help="vrijeme inferencije po slici u ms")
    a_.add_argument("--hardware", help="npr. 'Colab T4'")
    a_.add_argument("--csv", default=DEFAULT_CSV)
    t_ = sub.add_parser("table", help="tabela poređenja i grafovi iz results.csv")
    t_.add_argument("--csv", default=DEFAULT_CSV)
    t_.add_argument("--split", default="val", choices=["val", "test"])
    t_.add_argument("--out", default="results/comparison", help="folder za tabelu poređenja (.md)")
    t_.add_argument("--plots-out", help="folder za grafikone (zadano isto što i --out, npr. results/exp3/figures)")
    t_.add_argument("--experiment", help="samo ovaj eksperiment (npr. exp3); bez toga se porede svi eksperimenti u results.csv")
    a = ap.parse_args()

    if a.cmd == "add":
        gts = load_ground_truth(a.split, a.root)
        preds = load_predictions(a.pred)
        try:
            for w in validate_predictions(gts, preds):
                print("UPOZORENJE:", w)
            res = evaluate(gts, preds, conf=a.conf)
        except ValueError as e:
            raise SystemExit(f"GREŠKA: {e}")
        row = result_row(a.experiment, a.variant, a.seed, a.split, res, a.ms, a.hardware)
        append_result(row, a.csv)
        print(f"Upisano u {a.csv}: mAP@0.5 = {row['mAP50']}, mAP@0.5:0.95 = {row['mAP50_95']}, F1 = {row['f1']}")
    else:
        rows = read_results(a.csv)
        if a.experiment:
            rows = filter_experiment(rows, a.experiment)
            if not rows:
                raise SystemExit(f"Nema redova za eksperiment {a.experiment} u {a.csv}")
        md = comparison_table(rows, a.split)
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / f"comparison_{a.split}.md").write_text(md, encoding="utf-8")
        plot_comparison(rows, a.split, a.plots_out or out)
        print(md)


if __name__ == "__main__":
    main()
