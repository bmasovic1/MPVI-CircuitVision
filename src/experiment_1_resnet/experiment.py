"""Evaluacija, grafikoni i dokumentacija prema pravilima tima.

U repo (results/) idu results.csv, mali CSV-ovi s prefiksom exp1 i grafikoni u results/figures/exp1/.
Na Drive idu težine, predikcije po slici i slike grešaka.
"""
import csv
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.evaluation.compare import COLUMNS, measure_inference_time, read_results
from src.evaluation.metrics import (collect_matches, drop_images, evaluate, get_split_items, load_ground_truth,
                                    load_predictions, save_predictions)
from src.evaluation.robustness import PERTURBATIONS, run_robustness
from src.experiment_1_resnet.config import EXPERIMENT, Config
from src.experiment_1_resnet.opencv_pipeline import load_gray
from src.experiment_1_resnet.predict import Detector, predict_split
from src.experiment_1_resnet.train import weights_path

SENSITIVE_IMAGE = "44000020"  # test slika s ucrtanim oznakama (docs/DATASET.md)
ROBUSTNESS_VARIANTS = {  # ime: (ulaz, izmjene konfiguracije, svi seedovi)
    "resnet18_template": ("template", {}, True),
    "resnet18_test": ("test", {}, True),
    "resnet18_template_noalign": ("template", {"align": False}, False),
    "resnet18_template_nobinarize": ("template", {"binarize": False}, False),
}
COLORS = {"resnet18_template": "#54A24B", "resnet18_test": "#4C78A8",
          "resnet18_template_noalign": "#F58518", "resnet18_template_nobinarize": "#E45756"}
# različiti markeri i linije, da se vide i linije koje se preklapaju
STYLES = {"resnet18_template": {"marker": "o", "markersize": 9}, "resnet18_test": {"marker": "s", "linestyle": "--"},
          "resnet18_template_noalign": {"marker": "^"}, "resnet18_template_nobinarize": {"marker": "x"}}
TITLES = {"noise": "šum (sigma)", "blur": "zamućenje (radijus)", "contrast": "kontrast (faktor)",
          "brightness": "svjetlina (faktor)", "shift": "horizontalni pomak (px)"}


@dataclass(frozen=True)
class Paths:
    results: Path  # dio koji ide u repo
    drive: Path    # teški fajlovi

    @property
    def figures(self) -> Path:
        return self.results / "figures" / EXPERIMENT

    @property
    def csv(self) -> Path:
        return self.results / "results.csv"

    def run_dir(self, variant: str, seed: int) -> Path:
        return self.drive / "results" / f"{EXPERIMENT}_{variant}" / f"seed{seed}"


def team_command(*args) -> str:
    """Pokreće zajednički alat (python -m src.evaluation...)."""
    r = subprocess.run([sys.executable, "-m", *map(str, args)], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stdout[-2000:] + r.stderr[-3000:])
    return r.stdout


def remove_row(path: Path, variant: str, seed: int, split: str) -> None:
    """Briše stari red istog modela da ponovno pokretanje ne pravi duplikate."""
    if not path.exists():
        return
    key = (EXPERIMENT, variant, str(seed), split)
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    kept = [r for r in rows if (r["experiment"], r["variant"], r["seed"], r["split"]) != key]
    if len(kept) < len(rows):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
            w.writeheader()
            w.writerows(kept)


def evaluate_run(model, cfg: Config, seed: int, split: str, paths: Paths):
    """Predikcije -> Drive, vrijeme, pa upis reda komandom compare add. Vraća (predikcije, metrike, ms)."""
    detector = Detector(model, cfg)
    preds = predict_split(detector, split)
    pred_file = paths.run_dir(cfg.variant, seed) / f"predictions_{split}.json"
    save_predictions(preds, pred_file)

    pairs = [(load_gray(i["test"]), load_gray(i["temp"])) for i in get_split_items(split)[:100]]
    sync = torch.cuda.synchronize if torch.cuda.is_available() else None
    timing = measure_inference_time(lambda p: detector.predict(*p), pairs, sync=sync)

    remove_row(paths.csv, cfg.variant, seed, split)
    team_command("src.evaluation.compare", "add", "--experiment", EXPERIMENT, "--variant", cfg.variant,
                 "--seed", seed, "--pred", pred_file, "--split", split, "--ms", f"{timing['ms_mean']:.2f}",
                 "--hardware", timing["hardware"], "--csv", paths.csv)
    # results.csv u repou ima LF krajeve redova; bez ovoga git diff prikazuje sve redove kao izmijenjene
    paths.csv.write_bytes(paths.csv.read_bytes().replace(b"\r\n", b"\n"))
    return preds, evaluate(load_ground_truth(split), preds), timing["ms_mean"]


def error_analysis(cfg: Config, seed: int, split: str, paths: Paths) -> str:
    """Zajednička analiza grešaka: slike ostaju na Driveu, matrica konfuzije ide u figures."""
    run = paths.run_dir(cfg.variant, seed)
    out = run / f"analysis_{split}"
    team_command("src.evaluation.analysis", "--pred", run / f"predictions_{split}.json", "--split", split,
                 "--out", out)
    paths.figures.mkdir(parents=True, exist_ok=True)
    shutil.copy(out / "confusion_matrix.png", paths.figures / f"confusion_matrix_{cfg.variant}_{split}.png")
    return (out / "analysis.txt").read_text(encoding="utf-8")


def comparison_figures(split: str, paths: Paths) -> str:
    """Timska tabela i grafikoni za exp1 (kao results/figures/exp3)."""
    table = team_command("src.evaluation.compare", "table", "--csv", paths.csv, "--split", split,
                         "--experiment", EXPERIMENT, "--out", paths.drive / "results" / f"{EXPERIMENT}_tables",
                         "--plots-out", paths.figures)
    (paths.figures / f"comparison_map_{split}.png").unlink(missing_ok=True)  # sadržan u comparison_metrics
    return table


def plot_training(records: dict, paths: Paths) -> None:
    """records: {(varijanta, seed): zapis iz train_or_load}."""
    log = pd.DataFrame([{"variant": v, "seed": s, **row, "train_seconds": r["seconds"]}
                        for (v, s), r in records.items() for row in r["history"]])
    paths.figures.mkdir(parents=True, exist_ok=True)
    log.to_csv(paths.results / f"{EXPERIMENT}_training.csv", index=False)
    mean = log.groupby(["variant", "epoch"]).mean(numeric_only=True)
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
    for variant in log.variant.unique():
        m = mean.loc[variant]
        for a, column in zip(ax, ("train_loss", "val_loss", "val_f1")):
            a.plot(m.index, m[column], label=variant, color=COLORS.get(variant))
    for a, title in zip(ax, ("train loss", "val loss", "val macro-F1 (isječci)")):
        a.set_title(title)
        a.set_xlabel("epoha")
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(paths.figures / "training_curves.png", dpi=200)
    plt.show()


def plot_per_class(preds: dict, res: dict, variant: str, split: str, paths: Paths) -> None:
    gts = load_ground_truth(split)
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
    classes = res["per_class"]
    ax[0].bar([c["name"] for c in classes.values()], [c["ap50"] for c in classes.values()], color=COLORS.get(variant))
    ax[0].set(ylim=(0, 1.05), title=f"AP@0.5 po klasi ({variant}, {split})")
    for k, c in classes.items():
        scores, tps, n_gt = collect_matches(gts, preds, 0.5, int(k))
        tp = np.cumsum(tps[np.argsort(-scores)])
        ax[1].plot(tp / n_gt, tp / np.arange(1, len(tp) + 1), label=c["name"])
    ax[1].set(title="Precision-recall (IoU 0.5)", xlabel="recall", ylabel="precision", xlim=(0, 1), ylim=(0, 1.05))
    ax[1].legend()
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    paths.figures.mkdir(parents=True, exist_ok=True)
    fig.savefig(paths.figures / f"per_class_pr_{split}.png", dpi=200)
    plt.show()


def run_all_robustness(models: dict, cfg: Config, seeds, split: str, paths: Paths,
                       limit: int | None = None, overwrite: bool = False) -> None:
    """CSV po modelu i seedu ide na Drive; već izračunati se preskaču."""
    folder = paths.drive / "results" / f"robustness_{EXPERIMENT}"
    for name, (mode, changes, all_seeds) in ROBUSTNESS_VARIANTS.items():
        for seed in (seeds if all_seeds else seeds[:1]):
            out = folder / f"robustness_{EXPERIMENT}_{name}_{split}_seed{seed}.csv"
            weights = weights_path(replace(cfg, input_mode=mode), seed)
            if out.exists() and not overwrite and out.stat().st_mtime >= weights.stat().st_mtime:
                print(f"preskačem {name} seed {seed} (već postoji)")
                continue
            print(f"\n== {name}, seed {seed}, {split}")
            detector = Detector(models[mode, seed], replace(cfg, input_mode=mode, **changes))
            run_robustness(detector.predict, EXPERIMENT, name, split=split, out_csv=out, limit=limit)
            if limit is None and not changes:
                check_clean(out, name, seed, split, paths)


def check_clean(robustness_csv: Path, variant: str, seed: int, split: str, paths: Paths) -> None:
    """'clean' red mora se poklopiti s results.csv (tolerancija 0.005)."""
    clean = pd.read_csv(robustness_csv).query("perturbation == 'clean'").mAP50.iloc[0]
    ref = [r for r in read_results(paths.csv) if (r["experiment"], r["variant"], r["seed"], r["split"])
           == (EXPERIMENT, variant, str(seed), split)]
    if ref:
        diff = clean - ref[0]["mAP50"]
        print(f"  provjera s results.csv: razlika {diff:+.4f}", "OK" if abs(diff) <= 0.005 else "UPOZORENJE")


def summarize_robustness(seeds, split: str, paths: Paths) -> pd.DataFrame:
    """Prosjek i odstupanje preko seedova, isti stupci kao robustness_exp3_summary.csv."""
    folder = paths.drive / "results" / f"robustness_{EXPERIMENT}"
    files = [folder / f"robustness_{EXPERIMENT}_{name}_{split}_seed{seed}.csv"
             for name, (_, _, all_seeds) in ROBUSTNESS_VARIANTS.items()
             for seed in (seeds if all_seeds else seeds[:1])]
    data = pd.concat([pd.read_csv(f) for f in files])
    groups = data.groupby(["variant", "perturbation", "level"], sort=False)
    summary = groups.size().rename("n_seeds").to_frame()
    for metric in ("mAP50", "mAP50_95", "f1", "delta_mAP50"):
        summary[f"{metric}_mean"] = groups[metric].mean().round(4)
        summary[f"{metric}_std"] = groups[metric].std().fillna(0).round(4)
    summary = summary.reset_index()
    paths.results.mkdir(parents=True, exist_ok=True)
    summary.to_csv(paths.results / f"robustness_{EXPERIMENT}_summary.csv", index=False)
    plot_robustness_summary(summary, split, paths.figures / f"robustness_{EXPERIMENT}.png")
    return summary


def plot_robustness_summary(summary: pd.DataFrame, split: str, out_png: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.4), sharey=True)
    for ax, (kind, spec) in zip(axes.flat, PERTURBATIONS.items()):
        levels = spec["levels"]
        for name, color in COLORS.items():
            rows = summary[summary.variant == name]
            points = rows[rows.perturbation == kind].sort_values("level")
            if points.empty:
                continue
            x = np.arange(len(points))
            mean, std = points.mAP50_mean.to_numpy(), points.mAP50_std.to_numpy()
            ax.plot(x, mean, color=color, label=name.replace("resnet18_", ""), **STYLES[name])
            ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.15, linewidth=0)
            ax.axhline(rows[rows.perturbation == "clean"].mAP50_mean.iloc[0], color=color, linestyle=":", linewidth=0.9)
        ax.set_xticks(range(len(levels)), [f"{v:g}" for v in levels])
        ax.set_title(TITLES.get(kind, kind))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.3)
    legend_ax = axes.flat[len(PERTURBATIONS)]
    legend_ax.axis("off")
    legend_ax.legend(*axes.flat[0].get_legend_handles_labels(), loc="center", frameon=False,
                     title="točkasta linija: neizmijenjene slike\nsjenka: odstupanje preko seedova")
    for a in (axes[0, 0], axes[1, 0]):
        a.set_ylabel(f"mAP@0.5 ({split})")
    fig.suptitle("Eksperiment 1: robustnost (kvari se testna slika, template ostaje netaknut)")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200)
    plt.show()


def sensitivity(variants, seeds, paths: Paths) -> pd.DataFrame:
    """Test metrike na cijelom skupu i bez slike s ucrtanim oznakama."""
    gts = load_ground_truth("test")
    rows = []
    for variant in variants:
        for seed in seeds:
            preds = load_predictions(paths.run_dir(variant, seed) / "predictions_test.json")
            full = evaluate(gts, preds)
            without = evaluate(*drop_images(gts, preds, [SENSITIVE_IMAGE]))
            for metric in ("mAP50", "mAP50_95"):
                rows.append({"variant": variant, "seed": seed, "metric": metric, "all": full[metric],
                             "without": without[metric], "delta": without[metric] - full[metric]})
    table = pd.DataFrame(rows)
    table.to_csv(paths.results / f"{EXPERIMENT}_sensitivity_{SENSITIVE_IMAGE}.csv", index=False)
    return table.groupby(["variant", "metric"])[["all", "without", "delta"]].mean().round(4)


def _mean_std(rows: list, variant: str, split: str, key: str) -> tuple[float, float]:
    values = [r[key] for r in rows if (r["experiment"], r["variant"], r["split"]) == (EXPERIMENT, variant, split)]
    return float(np.mean(values)), float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


def _replace_block(text: str, block: str, before: str | None = None) -> str:
    """Zamijeni dio između exp1 oznaka ili ga dodaj (prije naslova 'before', inače na kraj)."""
    wrapped = f"<!-- exp1:start -->\n{block.strip()}\n<!-- exp1:end -->"
    pattern = re.compile(r"<!-- exp1:start -->.*?<!-- exp1:end -->", re.S)
    if pattern.search(text):
        return pattern.sub(lambda _: wrapped, text)
    if before and before in text:
        return text.replace(before, f"{wrapped}\n\n{before}", 1)
    return f"{text.rstrip()}\n\n{wrapped}\n"


def _extra_results(paths: Paths, split: str) -> str:
    """Tabela robusnosti i osjetljivost za dnevnik, iz već izračunatih CSV fajlova."""
    text = ""
    robustness = paths.results / f"robustness_{EXPERIMENT}_summary.csv"
    if robustness.exists():
        data = pd.read_csv(robustness)
        columns = {("clean", 0): "clean", ("noise", 20): "šum 20", ("blur", 2): "zamućenje 2",
                   ("contrast", 0.5): "kontrast 0.5", ("brightness", 0.7): "svjetlina 0.7", ("shift", 8): "pomak 8 px"}
        lines = ["| Varijanta | " + " | ".join(columns.values()) + " |", "|---|" + "---|" * len(columns)]
        for variant in data.variant.unique():
            rows = data[data.variant == variant].set_index(["perturbation", "level"]).mAP50_mean
            lines.append(f"| `{variant}` | " + " | ".join(f"{rows[k]:.3f}" for k in columns) + " |")
        text += f"\n\n**Robusnost (mAP@0.5, skup {split}; kvari se samo testna slika).**\n\n" + "\n".join(lines)
    sensitive = paths.results / f"{EXPERIMENT}_sensitivity_{SENSITIVE_IMAGE}.csv"
    if split == "test" and sensitive.exists():
        delta = pd.read_csv(sensitive).query("metric == 'mAP50'").groupby("variant").delta.mean()
        text += (f"\n\n**Bez slike `{SENSITIVE_IMAGE}`** mAP@0.5 se mijenja za "
                 f"{delta.min():+.4f} do {delta.max():+.4f} (prosjek po varijanti).")
    return text


def write_docs(root: Path, paths: Paths, split: str, drive_link: str, recall: pd.DataFrame, date: str) -> None:
    """Upisuje izmjerene rezultate u README, dnevnik i vodič."""
    rows = read_results(paths.csv)
    variants = ("resnet18_template", "resnet18_test")
    metrics = (("mAP50", "mAP@0.5"), ("mAP50_95", "mAP@0.5:0.95"), ("recall", "Recall"), ("f1", "F1"))
    stats = {v: {k: _mean_std(rows, v, split, k) for k, _ in metrics} for v in variants}
    n_seeds = len({r["seed"] for r in rows if r["experiment"] == EXPERIMENT and r["split"] == split})
    table = ["| Varijanta | " + " | ".join(n for _, n in metrics) + " |", "|---|" + "---|" * len(metrics)]
    for v in variants:
        table.append(f"| `{v}` | " + " | ".join(f"{m:.3f} ± {s:.3f}" for m, s in stats[v].values()) + " |")
    table = "\n".join(table)

    (m1, s1), (m2, s2) = (stats[v]["mAP50"] for v in variants)
    verdict = ("razlika je u granicama odstupanja između seedova" if abs(m1 - m2) <= s1 + s2
               else f"bolja je varijanta `{variants[0] if m1 > m2 else variants[1]}`")
    best_recall = recall.iloc[-1]["recall@0.5"]
    link = drive_link or "[dopuniti link na Drive]"
    note = ("OpenCV u obje varijante koristi template za pronalaženje kandidata; varijante se razlikuju samo po tome "
            "šta vidi mreža.")

    readme = root / "README.md"
    block = f"""## Rezultati eksperimenta 1 (OpenCV + ResNet-18, skup {split})

{table}

Prosjek ± odstupanje preko {n_seeds} seeda. {note} Poređenje mAP@0.5: {verdict}.
Grafikoni su u `results/figures/exp1/`; težine, predikcije i slike grešaka na Driveu: {link}"""
    text = _replace_block(readme.read_text(encoding="utf-8"), block, before="## Evaluacija modela")
    if split == "test":
        text = text.replace("- [ ] Eksperiment 1: OpenCV + ResNet-18", "- [x] Eksperiment 1: OpenCV + ResNet-18")
    readme.write_text(text, encoding="utf-8")

    journal = root / "docs" / "experiments.md"
    lines = [ln for ln in journal.read_text(encoding="utf-8").split("\n") if "| exp1 / `" not in ln]
    end = next(i for i, ln in enumerate(lines) if ln.startswith("| #"))  # tabela dnevnika
    while end < len(lines) and lines[end].startswith("|"):
        end += 1
    number = max((int(m.group(1)) for ln in lines if (m := re.match(r"\| (\d+) \|", ln))), default=0)
    commit = next((r["commit"] for r in rows if r["experiment"] == EXPERIMENT), "")
    new = []
    for i, v in enumerate(variants, 1):
        ulaz = "test, template, razlika" if v.endswith("template") else "samo testni isječak"
        result = []
        for s in ("val", "test"):
            if any((r["experiment"], r["variant"], r["split"]) == (EXPERIMENT, v, s) for r in rows):
                (a, b), (c, d) = _mean_std(rows, v, s, "mAP50"), _mean_std(rows, v, s, "f1")
                result.append(f"{s} {a:.3f} ± {b:.3f} / {c:.3f} ± {d:.3f}")
        new.append(f"| {number + i} | {date} | Nedim Džindo | exp1 / `{v}` | OpenCV kandidati + ResNet-18; ulaz: {ulaz} "
                   f"| {'; '.join(result)} | {verdict} ({split}) "
                   f"| `{commit}`, `notebooks/01_resnet18_colab.ipynb` |")
    lines[end:end] = new
    details = f"""## Eksperiment 1: detalji

OpenCV (Otsu binarizacija, poravnanje faznom korelacijom, razlika, morfologija, spajanje boxova) nalazi {best_recall:.1%}
defekata na validaciji (IoU 0.5). ResNet-18 (ImageNet težine) razvrstava isječke u pozadinu i 6 klasa. {note}

{table}

**Ograničenja.** Potreban je template iste ploče; recall je ograničen OpenCV korakom; vrijeme po slici uključuje cijeli
OpenCV dio, pa nije direktno uporedivo s eksperimentima koji mjere samo mrežu."""
    details += _extra_results(paths, split)
    journal.write_text(_replace_block("\n".join(lines), details), encoding="utf-8")

    guide = root / "docs" / "POKRETANJE.md"
    text = guide.read_text(encoding="utf-8")
    if drive_link:
        text = text.replace("[dopuniti link na Drive za eksperiment 1]", drive_link)
    guide.write_text(text, encoding="utf-8")
