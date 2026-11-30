"""Slike za izvještaj Eksperimenta 1 (PNG): pipeline, kandidati, važnost karakteristika, poređenje po klasama.

Šta se crta (CLI `--what`):
  pipeline          jedan par slika kroz sve korake: template, test, razlika, maska, kandidati s oznakama, ground truth
  crops             isječci (test i template) odabranih kandidata, tj. ono što klasifikator zaista "vidi"
  importances       važnost karakteristika Random Foresta (prosjek preko seedova): najvažnije pojedinačne i po grupama
  per-class         AP50, preciznost i recall po klasi: RF naspram SVM-a (iz metrics_<skup>_seed<N>.json, evaluate.py)
  candidate-recall  recall lokalizacije kandidata po klasi (train i val): gornja granica za klasifikator
  robustness        graf robusnosti iz results/robustness_exp1_*.csv (crta `src.evaluation.robustness.plot_robustness`)

Matrica konfuzije i primjeri grešaka se NE crtaju ovdje: nastaju u `evaluate.py --analysis` (`src.evaluation.analysis`).

Dizajn: slike se prave objektnim API-jem (`matplotlib.figure.Figure`), bez `pyplot` i bez mijenjanja backenda, pa
funkcije rade isto lokalno i u Colabu (prikaz u notebooku: `IPython.display.Image(putanja)`). Svaka funkcija
upisuje PNG i vraća putanju. Boje: fiksan redoslijed kategoričke palete (klase 1-6, RF = plava, SVM = narandžasta);
identitet se nikad ne prenosi samo bojom (naziv klase je ispisan na slici ili u legendi).

Primjer:  python -m src.experiment_1_classical.visualization --what all --split val
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterable, Sequence

import cv2
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Patch, Rectangle

from src.data.deeppcb import NAMES
from src.evaluation.metrics import iou_matrix

from .candidates import difference_mask
from .config import BACKGROUND, DEFECT_CLASSES, SPLITS, VARIANTS, ExperimentConfig
from .dataset import PcbPair, get_items, iter_pairs, load_pair
from .evaluate import metrics_path
from .features import feature_names
from .labeling import candidate_stats, label_pair
from .models import load_model

# Kategorička paleta (fiksan redoslijed, provjerena validatorom: razlika za daltonizam >= 9, naziv klase je uvijek ispisan)
CLASS_COLORS = {1: "#2a78d6", 2: "#eb6834", 3: "#1baf7a", 4: "#eda100", 5: "#e87ba4", 6: "#008300"}
BACKGROUND_COLOR = "#8a8a86"
MODEL_COLORS = {"rf": "#2a78d6", "svm": "#eb6834", "localization_only": BACKGROUND_COLOR}
INK, INK_MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
DPI = 150
WHATS = ("pipeline", "crops", "importances", "per-class", "candidate-recall", "robustness")
PER_CLASS_METRICS = (("ap50", "AP50"), ("precision", "preciznost"), ("recall", "recall"))
IMPORTANCE_GROUPS = (("geo_", "geometrija"), ("pol_", "polaritet"), ("topo_", "topologija"),
                     ("hog_test_", "HOG test"), ("hog_temp_", "HOG template"))


# ----------------------------------------------------------------------------- pomoćne funkcije

def _class_name(label: int) -> str:
    return "pozadina" if label == BACKGROUND else NAMES[int(label)]


def _color(label: int) -> str:
    return BACKGROUND_COLOR if label == BACKGROUND else CLASS_COLORS[int(label)]


def _nanmean(values: np.ndarray) -> np.ndarray:
    """Prosjek po seedovima (osa 0) koji preskače NaN; klasa bez primjera daje NaN bez upozorenja."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(values, axis=0)


def _save(fig: Figure, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=DPI)
    return p


def _style_axes(ax, grid_axis: str = "y") -> None:
    """Tihi okvir: bez gornje i desne ivice, blaga mreža, tekst u neutralnoj boji (ne u boji serije)."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_MUTED)
    ax.tick_params(colors=INK_MUTED, labelsize=8)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _show_image(ax, img: np.ndarray, title: str) -> None:
    ax.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    ax.set_title(title, fontsize=9, color=INK)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color(GRID)


def _show_crop(ax, crop: np.ndarray, title: str, color: str) -> None:
    """Isječak u stvarnoj srazmjeri unutar kvadratnog polja (sivi rub = izvan isječka), da su svi naslovi poravnati."""
    h, w = crop.shape
    side = max(h, w)
    ax.set_facecolor("#e9e8e4")
    ax.imshow(crop, cmap="gray", vmin=0, vmax=255, interpolation="nearest", extent=(0, w, h, 0))
    ax.set_xlim(0, side)
    ax.set_ylim(side, 0)
    ax.set_title(title, fontsize=9, color=INK)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color(color)
        spine.set_linewidth(2.0)


def _draw_boxes(ax, boxes: np.ndarray, labels: Sequence[int], names: bool) -> None:
    for (x1, y1, x2, y2), lab in zip(boxes, labels):
        positive = lab != BACKGROUND
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=_color(lab),
                               linewidth=1.6 if positive else 1.0, linestyle="-" if positive else (0, (3, 2))))
        if names and positive:
            ax.text(x1, max(y1 - 4, 8), _class_name(lab), color=INK, fontsize=7, va="bottom",
                    bbox={"boxstyle": "square,pad=0.1", "facecolor": "white", "edgecolor": "none", "alpha": 0.8})


def _legend_handles(labels: Iterable[int]) -> list[Patch]:
    return [Patch(facecolor="none", edgecolor=_color(k), linewidth=1.6, label=_class_name(k))
            for k in sorted(set(int(v) for v in labels))]


# ----------------------------------------------------------------------------- pipeline i isječci

def plot_pipeline(pair: PcbPair, cfg: ExperimentConfig, path: str | Path) -> Path:
    """Jedan par slika kroz korake: template, test, |razlika|, maska, kandidati s oznakama (puna linija = defekt,
    isprekidana = pozadina) i ground truth."""
    cand, labels = label_pair(pair, cfg)
    diff = cv2.absdiff(pair.test, pair.temp)
    mask = difference_mask(pair.test, pair.temp, cfg.candidates).astype(bool)
    kept = np.isin(cand.labels, cand.component_ids)
    mask_img = np.full(pair.test.shape, 255, dtype=np.uint8)
    mask_img[mask & ~kept] = 170  # komponente uklonjene filtrom površine
    mask_img[mask & kept] = 0  # komponente koje postaju kandidati

    fig = Figure(figsize=(13, 9.4), layout="constrained")
    axes = fig.subplots(2, 3).ravel()
    _show_image(axes[0], pair.temp, "1. template")
    _show_image(axes[1], pair.test, "2. test")
    _show_image(axes[2], 255 - diff, "3. razlika |test − template| (tamno = razlika)")
    _show_image(axes[3], mask_img, "4. maska nakon praga, otvaranja i zatvaranja\n(crno = kandidat, sivo = uklonjeno filtrom površine)")
    _show_image(axes[4], pair.test, f"5. kandidati ({len(cand)}), oznaka = klasa GT boxa s IoU ≥ {cfg.candidates.label_iou}")
    _draw_boxes(axes[4], cand.boxes, labels, names=True)
    _show_image(axes[5], pair.test, f"6. ground truth ({len(pair.boxes)})")
    _draw_boxes(axes[5], pair.boxes, pair.cls, names=True)
    iou = iou_matrix(pair.boxes, cand.boxes) if len(cand) and len(pair.boxes) else np.zeros((len(pair.boxes), 0))
    covered = int((iou.max(axis=1) >= 0.5).sum()) if iou.shape[1] else 0
    fig.suptitle(f"Pipeline Eksperimenta 1, slika {pair.image_id}: kandidata {len(cand)} "
                 f"(pozitivnih {int((labels != BACKGROUND).sum())}), GT defekata {len(pair.boxes)}, "
                 f"pokriveno kandidatom (IoU ≥ 0.5): {covered}", fontsize=10, color=INK)
    shown = list(labels) + list(pair.cls) or [BACKGROUND]
    fig.legend(handles=_legend_handles(shown), loc="outside lower center", ncol=7, frameon=False, fontsize=8)
    return _save(fig, path)


def plot_candidate_crops(pair: PcbPair, cfg: ExperimentConfig, path: str | Path, max_candidates: int = 8) -> Path:
    """Isječci kandidata (gore test, dolje template) s oznakom; prvo pozitivni, pa kandidati koji liče na pozadinu."""
    if max_candidates < 1:
        raise ValueError("max_candidates mora biti >= 1")
    cand, labels = label_pair(pair, cfg)
    if len(cand) == 0:
        raise ValueError(f"slika {pair.image_id} nema kandidata")
    order = np.concatenate([np.flatnonzero(labels != BACKGROUND), np.flatnonzero(labels == BACKGROUND)])[:max_candidates]
    fig = Figure(figsize=(1.9 * len(order) + 0.8, 4.6), layout="constrained")
    axes = np.asarray(fig.subplots(2, len(order), squeeze=False))
    for col, k in enumerate(order):
        x1, y1, x2, y2 = (int(v) for v in cand.boxes[k])
        for row, (img, name) in enumerate(((pair.test, "test"), (pair.temp, "template"))):
            ax = axes[row, col]
            _show_crop(ax, img[y1:y2, x1:x2], f"#{k} {_class_name(labels[k])}\nkomponenta {cand.areas[k]} px" if row == 0 else "",
                       _color(labels[k]))
            if col == 0:
                ax.set_ylabel(name, fontsize=9, color=INK_MUTED)
    fig.suptitle(f"Isječci kandidata, slika {pair.image_id} (okvir u boji klase, naziv klase u naslovu, pozadina = siva)",
                 fontsize=9, color=INK)
    return _save(fig, path)


# ----------------------------------------------------------------------------- važnost karakteristika

def mean_importances(models: Sequence[Any], names: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """Prosjek i std važnosti karakteristika preko modela (Random Forest u Pipeline-u s korakom 'clf')."""
    if not models:
        raise ValueError("potreban je bar jedan model")
    rows = []
    for m in models:
        clf = getattr(m, "named_steps", {}).get("clf")
        imp = getattr(clf, "feature_importances_", None)
        if imp is None:
            raise ValueError("model nema feature_importances_ (važnost karakteristika postoji samo za Random Forest)")
        if len(imp) != len(names):
            raise ValueError(f"model ima {len(imp)} karakteristika, a zadano je {len(names)} naziva")
        rows.append(np.asarray(imp, dtype=float))
    arr = np.stack(rows)
    return arr.mean(axis=0), arr.std(axis=0, ddof=1) if len(arr) > 1 else np.zeros(arr.shape[1])


def group_importances(names: Sequence[str], importances: Sequence[float]) -> dict[str, tuple[int, float]]:
    """Zbir važnosti i broj karakteristika po grupi: {grupa: (broj, zbir)}; ValueError za nepoznat naziv."""
    if len(names) != len(importances):
        raise ValueError("names i importances moraju biti iste dužine")
    out = {label: [0, 0.0] for _, label in IMPORTANCE_GROUPS}
    for name, imp in zip(names, importances):
        for prefix, label in IMPORTANCE_GROUPS:
            if name.startswith(prefix):
                out[label][0] += 1
                out[label][1] += float(imp)
                break
        else:
            raise ValueError(f"karakteristika {name!r} ne pripada nijednoj poznatoj grupi")
    return {k: (v[0], v[1]) for k, v in out.items() if v[0]}


def plot_feature_importances(models: Sequence[Any], names: Sequence[str], path: str | Path, top: int = 15) -> Path:
    """Lijevo: `top` najvažnijih pojedinačnih karakteristika (prosjek ± std preko modela); desno: zbir po grupama.

    Važnost je Gini važnost iz Random Foresta (pristrasna prema karakteristikama s mnogo vrijednosti), pa je to
    pokazatelj, a ne dokaz; ablacija po grupama je u docs/experiments.md.
    """
    if top < 1:
        raise ValueError("top mora biti >= 1")
    mean, std = mean_importances(models, names)
    order = np.argsort(-mean)[:top][::-1]
    groups = group_importances(names, mean)

    fig = Figure(figsize=(12, 0.34 * top + 2.6), layout="constrained")
    ax1, ax2 = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.5, 1]})
    ax1.barh(range(len(order)), mean[order], xerr=std[order] if len(models) > 1 else None, color=MODEL_COLORS["rf"],
             height=0.6, error_kw={"ecolor": INK_MUTED, "elinewidth": 0.8, "capsize": 2})
    ax1.set_yticks(range(len(order)), [names[i] for i in order], fontsize=8)
    ax1.set_xlabel("važnost (prosjek" + (f" ± std, {len(models)} seeda)" if len(models) > 1 else ")"), fontsize=9, color=INK_MUTED)
    ax1.set_title(f"{len(order)} najvažnijih karakteristika", fontsize=10, color=INK, loc="left")
    _style_axes(ax1, "x")

    labels = [f"{g}\n({n} kar.)" for g, (n, _) in groups.items()]
    totals = [s for _, s in groups.values()]
    ax2.bar(range(len(totals)), totals, color=MODEL_COLORS["rf"], width=0.6)
    for i, v in enumerate(totals):
        ax2.text(i, v, f"{v:.0%}", ha="center", va="bottom", fontsize=8, color=INK)
    ax2.set_xticks(range(len(totals)), labels, fontsize=8)
    ax2.set_ylabel("zbir važnosti grupe", fontsize=9, color=INK_MUTED)
    ax2.set_title("Važnost po grupama", fontsize=10, color=INK, loc="left")
    ax2.set_ylim(0, max(totals) * 1.15)
    _style_axes(ax2)
    return _save(fig, path)


# ----------------------------------------------------------------------------- poređenje po klasama

def per_class_values(results: Sequence[dict], metric: str) -> np.ndarray:
    """Matrica (broj seedova, 6): vrijednost metrike po klasi 1-6 iz rezultata `evaluate()` (ključevi mogu biti int ili str)."""
    rows = []
    for res in results:
        per_class = {int(k): v for k, v in res["per_class"].items()}
        missing = [k for k in DEFECT_CLASSES if k not in per_class]
        if missing:
            raise ValueError("rezultat nema metrike po klasama (varijanta bez klasa, cls 0?)")
        rows.append([per_class[k][metric] for k in DEFECT_CLASSES])
    return np.asarray(rows, dtype=float)


def per_class_table(results_by_variant: dict[str, Sequence[dict]]) -> str:
    """Markdown tabela po klasama (prosjek preko seedova): AP50, preciznost i recall za svaku varijantu."""
    heads = ["Klasa"] + [f"{label} {v}" for v in results_by_variant for _, label in PER_CLASS_METRICS]
    lines = ["| " + " | ".join(heads) + " |", "|" + "---|" * len(heads)]
    values = {(v, m): _nanmean(per_class_values(r, m)) for v, r in results_by_variant.items()
              for m, _ in PER_CLASS_METRICS}
    for i, k in enumerate(DEFECT_CLASSES):
        cells = [NAMES[k]] + [f"{values[(v, m)][i]:.3f}" for v in results_by_variant for m, _ in PER_CLASS_METRICS]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def plot_per_class_comparison(results_by_variant: dict[str, Sequence[dict]], path: str | Path, split: str = "val") -> Path:
    """AP50, preciznost i recall po klasi za svaku varijantu (stupci = prosjek preko seedova, crta = std)."""
    if not results_by_variant:
        raise ValueError("nema rezultata za crtanje")
    n_var = len(results_by_variant)
    width = 0.8 / n_var
    fig = Figure(figsize=(13, 4.2), layout="constrained")
    axes = fig.subplots(1, len(PER_CLASS_METRICS), sharey=True)
    for ax, (metric, title) in zip(axes, PER_CLASS_METRICS):
        for j, (variant, results) in enumerate(results_by_variant.items()):
            vals = per_class_values(results, metric)
            err = vals.std(axis=0, ddof=1) if len(vals) > 1 else None
            x = np.arange(len(DEFECT_CLASSES)) - 0.4 + width * (j + 0.5)
            ax.bar(x, _nanmean(vals), width=width, yerr=err, color=MODEL_COLORS.get(variant, BACKGROUND_COLOR),
                   edgecolor="white", linewidth=1.5, label=f"{variant} ({len(vals)} seed{'a' if len(vals) > 1 else ''})",
                   error_kw={"ecolor": INK_MUTED, "elinewidth": 0.8, "capsize": 2})
        ax.set_xticks(range(len(DEFECT_CLASSES)), [NAMES[k] for k in DEFECT_CLASSES], fontsize=8)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_ylim(0, 1.0)
        _style_axes(ax)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside lower center", ncol=n_var, frameon=False, fontsize=9)
    fig.suptitle(f"Poređenje po klasama, skup {split} (IoU 0.5; preciznost i recall pri pragu pouzdanosti iz evaluacije)",
                 fontsize=10, color=INK)
    return _save(fig, path)


# ----------------------------------------------------------------------------- recall kandidata

def plot_candidate_recall(stats_by_split: dict[str, dict], path: str | Path, iou: float = 0.5) -> Path:
    """Recall lokalizacije kandidata po klasi (`labeling.candidate_stats`) za svaki skup: gornja granica za klasifikator."""
    if not stats_by_split:
        raise ValueError("nema statistike za crtanje")
    names = ["all"] + [NAMES[k] for k in DEFECT_CLASSES]
    shown = ["sve"] + names[1:]
    n = len(stats_by_split)
    width = 0.8 / n
    fig = Figure(figsize=(9, 4.2), layout="constrained")
    ax = fig.subplots()
    palette = [MODEL_COLORS["rf"], MODEL_COLORS["svm"], "#1baf7a"]
    for j, (split, stats) in enumerate(stats_by_split.items()):
        if iou not in stats["recall"]:
            raise ValueError(f"statistika nema recall za IoU {iou}; ima {sorted(stats['recall'])}")
        vals = np.array([stats["recall"][iou][k] for k in names], dtype=float)
        x = np.arange(len(names)) - 0.4 + width * (j + 0.5)
        ax.bar(x, vals, width=width, color=palette[j % len(palette)], edgecolor="white", linewidth=1.5,
               label=f"{split} ({stats['n_gt']} defekata, {stats['candidates_per_image']:.1f} kandidata/slici)")
        for xi, v in zip(x, vals):
            if np.isfinite(v):
                ax.text(xi, v, f"{v * 100:.0f}", ha="center", va="bottom", fontsize=7, color=INK)
    ax.set_xticks(range(len(names)), shown, fontsize=9)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel(f"recall lokalizacije (IoU ≥ {iou})", fontsize=9, color=INK_MUTED)
    ax.set_title("Koliko defekata ima bar jedan kandidat (gornja granica za bilo koji klasifikator)", fontsize=10,
                 color=INK, loc="left")
    handles, names = ax.get_legend_handles_labels()
    fig.legend(handles, names, loc="outside lower center", ncol=n, frameon=False, fontsize=9)
    _style_axes(ax)
    return _save(fig, path)


# ----------------------------------------------------------------------------- učitavanje ulaza za CLI

def load_metrics(cfg: ExperimentConfig, variant: str, split: str, seeds: Sequence[int] | None = None) -> list[dict]:
    """Rezultati `evaluate()` po seedu iz metrics_<skup>_seed<N>.json koje piše evaluate.py."""
    if variant == "localization_only":
        raise ValueError("localization_only nema metrike po klasama")
    seeds = tuple(seeds) if seeds else (cfg.train.rf_seeds if variant == "rf" else cfg.train.svm_seeds)
    out = []
    for seed in seeds:
        p = metrics_path(cfg, variant, split, seed)
        if not p.is_file():
            raise FileNotFoundError(f"{p} ne postoji; prvo pokreni: python -m src.experiment_1_classical.evaluate "
                                    f"--variant {variant} --split {split} --seeds {seed}")
        data = json.loads(p.read_text(encoding="utf-8"))
        if data.get("limit"):
            raise ValueError(f"{p} je djelimična evaluacija (--limit {data['limit']}); ponovi evaluaciju bez --limit")
        out.append(data["result"])
    return out


def load_rf_models(cfg: ExperimentConfig, seeds: Sequence[int] | None = None) -> tuple[list[Any], list[str]]:
    """Istrenirani RF modeli i nazivi karakteristika (isti za sve seedove)."""
    models, names = [], None
    for seed in (tuple(seeds) if seeds else cfg.train.rf_seeds):
        model, meta = load_model(cfg.results_dir("rf") / f"model_seed{seed}")
        if names is not None and meta["feature_names"] != names:
            raise ValueError("modeli različitih seedova imaju različite karakteristike")
        models.append(model)
        names = meta["feature_names"]
    return models, list(names)


def pick_pair(cfg: ExperimentConfig, split: str, image_id: str | None = None) -> PcbPair:
    """Par slika za ilustraciju: zadani `image_id` ili prvi par skupa."""
    items = get_items(split, cfg)
    if image_id is None:
        return load_pair(items[0])
    for item in items:
        if item["ann"].stem == image_id:
            return load_pair(item)
    raise ValueError(f"slika {image_id!r} nije u skupu {split!r}")


# ----------------------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="slike za izvještaj Eksperimenta 1")
    ap.add_argument("--what", nargs="+", default=["all"], choices=("all",) + WHATS, help="šta crtati (all = sve što ima ulaze)")
    ap.add_argument("--split", default="val", choices=("train",) + SPLITS,
                    help="skup za pipeline, crops i per-class (per-class: val ili test)")
    ap.add_argument("--image-id", help="slika za pipeline i crops (inače prva u skupu)")
    ap.add_argument("--seeds", type=int, nargs="+", help="seedovi RF modela (inače iz konfiguracije)")
    ap.add_argument("--variants", nargs="+", default=["rf", "svm"], choices=[v for v in VARIANTS if v != "localization_only"])
    ap.add_argument("--max-candidates", type=int, default=8, help="broj isječaka u crops")
    ap.add_argument("--top", type=int, default=15, help="broj pojedinačnih karakteristika u importances")
    ap.add_argument("--config", help="JSON konfiguracija")
    ap.add_argument("--root", help="folder s DeepPCB-om")
    ap.add_argument("--results-root", help="folder s rezultatima i modelima")
    ap.add_argument("--out", help="folder za slike (inače <results-root>/exp1_figures)")
    a = ap.parse_args(argv)

    cfg = ExperimentConfig.load(a.config) if a.config else ExperimentConfig()
    cfg = replace(cfg, data_root=a.root or cfg.data_root, results_root=a.results_root or cfg.results_root)
    out = Path(a.out) if a.out else Path(cfg.results_root) / "exp1_figures"
    explicit = "all" not in a.what
    targets = WHATS if not explicit else tuple(a.what)

    def per_class() -> Path:
        results = {v: load_metrics(cfg, v, a.split, a.seeds if v == "rf" else None) for v in a.variants}
        print(per_class_table(results))
        return plot_per_class_comparison(results, out / f"per_class_{a.split}.png", a.split)

    def candidate_recall() -> Path:
        stats = {s: candidate_stats(iter_pairs(get_items(s, cfg)), cfg) for s in ("train", "val")}
        return plot_candidate_recall(stats, out / "candidate_recall.png")

    def robustness() -> Path:
        from src.evaluation.robustness import plot_robustness
        csvs = [p for v in VARIANTS if (p := Path(cfg.results_root) / f"robustness_exp1_{v}.csv").is_file()]
        if not csvs:
            raise FileNotFoundError("nema robustness_exp1_*.csv; prvo pokreni evaluate.py --robustness")
        plot_robustness([str(p) for p in csvs], str(out / "robustness.png"))
        return out / "robustness.png"

    jobs = {
        "pipeline": lambda: plot_pipeline(pick_pair(cfg, a.split, a.image_id), cfg, out / f"pipeline_{a.split}.png"),
        "crops": lambda: plot_candidate_crops(pick_pair(cfg, a.split, a.image_id), cfg, out / f"crops_{a.split}.png",
                                              a.max_candidates),
        "importances": lambda: plot_feature_importances(*_importance_inputs(cfg, a.seeds), out / "feature_importances.png",
                                                        a.top),
        "per-class": per_class,
        "candidate-recall": candidate_recall,
        "robustness": robustness,
    }
    for name in targets:
        try:
            print(f"{name}: {jobs[name]()}")
        except FileNotFoundError as e:
            if explicit:
                raise
            print(f"{name}: preskočeno ({e})")
    return 0


def _importance_inputs(cfg: ExperimentConfig, seeds: Sequence[int] | None) -> tuple[list[Any], list[str]]:
    models, names = load_rf_models(cfg, seeds)
    if names != feature_names(cfg.features):
        print("  napomena: nazivi karakteristika iz modela se razlikuju od konfiguracije; koriste se oni iz modela")
    return models, names


if __name__ == "__main__":
    sys.exit(main())
