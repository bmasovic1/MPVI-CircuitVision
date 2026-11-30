"""Evaluacija Eksperimenta 1: metrike, vrijeme inferencije, red u results/results.csv, analiza grešaka, robusnost.

Ovaj modul NE računa metrike sam: koristi zajednički evaluacijski modul `src/evaluation` (isti kod za sve
eksperimente), a ovdje samo spaja detektor iz `detector.py` s tim alatima:

  predikcije (detector.py) -> upis u predictions_<skup>_seed<N>.json -> ponovno učitavanje iz fajla
  -> `evaluate` -> metrics_<skup>_seed<N>.json -> red u results/results.csv (+ vrijeme inferencije)

Evaluira se ono što je zaista upisano u fajl s predikcijama (format docs/FORMAT.md), pa je rezultat provjerljiv
alatima ostalih članova tima (`python -m src.evaluation.evaluate --pred ...`).

Pravila:
  * hiperparametri se biraju na `val` skupu; `test` se koristi samo za konačno poređenje (kad je sve odlučeno);
  * red u results.csv je jedinstven po (experiment, variant, seed, split): ponovno pokretanje ZAMJENJUJE stari red
    (ne dodaje duplikat, jer bi duplikati iskrivili prosjek preko seedova u `src.evaluation.compare`);
  * `--limit` (brza provjera na prvih N slika) ništa ne upisuje u results.csv ni u robusnost CSV;
  * analiza grešaka i robusnost rade se za PRVI seed u listi (RF: 0), ne za svaki;
  * vrijeme inferencije je cijeli detektor (kandidati + karakteristike + klasifikator + NMS) po slici, batch 1,
    10 zagrijavanja, prosjek 100 poziva (protokol iz docs/FORMAT.md), bez učitavanja slika s diska.

Primjeri:
  python -m src.experiment_1_classical.evaluate --variant rf --split val --analysis --robustness
  python -m src.experiment_1_classical.evaluate --variant localization_only --split val
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from src.evaluation.analysis import analyze, draw_errors, format_analysis, plot_confusion_matrix, worst_images
from src.evaluation.compare import COLUMNS, describe_hardware, measure_inference_time, result_row
from src.evaluation.metrics import (evaluate, format_report, image_id, load_ground_truth, load_predictions,
                                    validate_predictions)
from src.evaluation.robustness import run_robustness

from .config import EXPERIMENT, SPLITS, VARIANTS, ExperimentConfig, SplitConfig
from .dataset import get_items, iter_pairs
from .detector import Detector, load_detectors, predict_split, write_predictions

LOCALIZATION_SEED = 0  # localization_only nema treninga (deterministički), pa je u results.csv seed 0


# ----------------------------------------------------------------------------- results.csv

def upsert_result(row: dict[str, Any], path: str | Path) -> Path:
    """Upisuje red u results.csv; red s istim (experiment, variant, seed, split) se zamjenjuje, ostali ostaju netaknuti.

    Fajl dijele svi eksperimenti, pa se piše atomski (privremeni fajl + `os.replace`) i odbija se fajl čija
    zaglavlja ne odgovaraju `src.evaluation.compare.COLUMNS` (umjesto da se tiho pokvari).
    """
    p = Path(path)
    existing: list[dict[str, str]] = []
    if p.is_file() and p.stat().st_size > 0:
        with open(p, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != COLUMNS:
                raise ValueError(f"{p} ima neočekivana zaglavlja {reader.fieldnames}, očekivano {COLUMNS}")
            existing = list(reader)
    key = ("experiment", "variant", "seed", "split")
    same = lambda r: all(str(r.get(k, "")) == str(row.get(k, "")) for k in key)  # noqa: E731
    rows = [r for r in existing if not same(r)] + [row]

    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=p.parent, prefix=p.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS)
            w.writeheader()
            w.writerows({c: r.get(c, "") for c in COLUMNS} for r in rows)
        os.replace(tmp, p)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return p


def metrics_path(cfg: ExperimentConfig, variant: str, split: str, seed: int | None = None) -> Path:
    """Putanja fajla s metrikama (`metrics_<skup>[_seed<N>].json`), pored fajla s predikcijama istog seeda."""
    pred = cfg.predictions_path(variant, split, seed)
    return pred.with_name(pred.name.replace("predictions_", "metrics_", 1))


# ----------------------------------------------------------------------------- vrijeme inferencije

def time_detector(detector: Detector, split: str, n_images: int = 100, warmup: int = 10, runs: int = 100) -> dict[str, Any]:
    """Vrijeme jednog poziva `detector.predict` u ms (protokol: batch 1, 10 zagrijavanja, prosjek 100 poziva).

    Slike se unaprijed učitaju u memoriju (najviše `n_images` parova skupa `split`), pa se učitavanje s diska ne mjeri.
    """
    if n_images < 1 or runs < 1 or warmup < 0:
        raise ValueError("n_images i runs moraju biti >= 1, a warmup >= 0")
    items = get_items(split, detector.cfg)[:n_images]
    images = [(p.test, p.temp) for p in iter_pairs(items)]
    return measure_inference_time(lambda pair: detector.predict(*pair), images, warmup=warmup, runs=runs)


# ----------------------------------------------------------------------------- evaluacija jednog modela

def evaluate_detector(detector: Detector, variant: str, seed: int | None, split: str, *, conf: float = 0.25,
                      limit: int | None = None, timing: bool = True, timing_runs: int = 100) -> dict[str, Any]:
    """Predikcije -> fajl -> evaluacija. Vraća {res, row, preds, gts, pred_path, metrics_path, timing}.

    Ništa se ne upisuje u results.csv (to radi `run`), da bi ova funkcija ostala bez nuspojava osim fajlova s
    predikcijama i metrikama.
    """
    cfg = detector.cfg
    pred_path = write_predictions(predict_split(detector, split, limit), cfg.predictions_path(variant, split, seed))
    preds = load_predictions(pred_path)  # evaluira se ono što je zapisano u fajlu

    gts = load_ground_truth(split, cfg.data_root, cfg.split.val_fraction, cfg.split.seed)
    if limit:
        gts = {k: v for k, v in gts.items() if k in preds}
    for w in validate_predictions(gts, preds):
        print(f"  UPOZORENJE: {w}")
    res = evaluate(gts, preds, conf=conf)

    t = time_detector(detector, split, runs=timing_runs) if timing else None
    row = result_row(EXPERIMENT, variant, LOCALIZATION_SEED if seed is None else seed, split, res,
                     ms_per_image=t["ms_mean"] if t else None, hardware=describe_hardware())
    metrics_file = metrics_path(cfg, variant, split, seed)
    metrics_file.write_text(json.dumps({"result": res, "timing": t, "limit": limit}, indent=2, ensure_ascii=False),
                            encoding="utf-8")
    return {"res": res, "row": row, "preds": preds, "gts": gts, "pred_path": pred_path,
            "metrics_path": metrics_file, "timing": t}


# ----------------------------------------------------------------------------- analiza grešaka i robusnost

def run_error_analysis(preds, gts, split: str, cfg: ExperimentConfig, out_dir: str | Path, *, conf: float = 0.25,
                       n_examples: int = 6) -> dict[str, Any]:
    """Matrica konfuzije, najčešće zamjene, recall po veličini i slike s najviše grešaka (`src.evaluation.analysis`)."""
    an = analyze(gts, preds, 0.5, conf)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    text = format_analysis(an)
    (out / "analysis.txt").write_text(text, encoding="utf-8")
    plot_confusion_matrix(an, out / "confusion_matrix.png")
    items = {image_id(i): i for i in get_items(split, cfg)}
    for img_id in worst_images(an, n_examples):
        draw_errors(items[img_id], gts, preds, out / "errors" / f"{img_id}.png", 0.5, conf)
    print(text)
    print(f"  analiza -> {out}/")
    return an


def run_robustness_check(detector: Detector, variant: str, split: str, out_csv: str | Path | None, *,
                         conf: float = 0.25, limit: int | None = None) -> list[dict[str, Any]]:
    """Robusnost na šum, zamućenje, kontrast, svjetlinu i pomak (`src.evaluation.robustness`)."""
    if detector.cfg.split != SplitConfig():
        # run_robustness ne prima parametre podjele, nego uvijek koristi zajedničku (val_fraction 0.2, seed 42)
        raise ValueError("robusnost se može računati samo s podrazumijevanom podjelom podataka (split.val_fraction i "
                         f"split.seed), dobijeno {detector.cfg.split}")
    return run_robustness(detector.predict, EXPERIMENT, variant, split=split, root=detector.cfg.data_root,
                          out_csv=out_csv, limit=limit, conf=conf)


# ----------------------------------------------------------------------------- cijela evaluacija varijante

def run(base: ExperimentConfig, variant: str, split: str, *, seeds: list[int] | None = None, conf: float = 0.25,
        limit: int | None = None, timing: bool = True, timing_runs: int = 100, analysis: bool = False,
        robustness: bool = False, results_csv: str | Path | None = None,
        **detect_overrides: float) -> list[dict[str, Any]]:
    """Evaluira sve seedove varijante i upisuje redove u results.csv (osim kad je zadan `limit`)."""
    if not 0.0 <= conf <= 1.0:
        raise ValueError(f"conf mora biti u [0, 1], dobijeno {conf!r}")
    if limit is not None and limit < 1:
        raise ValueError(f"limit mora biti >= 1, dobijeno {limit!r}")
    csv_path = Path(results_csv) if results_csv else Path(base.results_root) / "results.csv"
    outputs = []
    for n, (seed, det) in enumerate(load_detectors(base, variant, seeds, **detect_overrides)):
        label = f"{variant}{'' if seed is None else f' seed {seed}'}"
        print(f"== {label} ({split}) ==")
        out = evaluate_detector(det, variant, seed, split, conf=conf, limit=limit, timing=timing,
                                timing_runs=timing_runs)
        print(format_report(out["res"]))
        if out["timing"]:
            t = out["timing"]
            print(f"Vrijeme inferencije: {t['ms_mean']:.1f} ms/slika (std {t['ms_std']:.1f}, {t['hardware']})")
        if limit:
            print(f"  --limit {limit}: djelimična evaluacija, results.csv se NE mijenja")
        else:
            upsert_result(out["row"], csv_path)
            print(f"  red upisan u {csv_path}")
        if n == 0 and analysis:
            if variant == "localization_only":
                print("  analiza grešaka se preskače: varijanta nema klase (cls 0)")
            else:
                run_error_analysis(out["preds"], out["gts"], split, det.cfg,
                                   det.cfg.results_dir(variant) / f"analysis_{split}", conf=conf)
        if n == 0 and robustness:
            run_robustness_check(det, variant, split,
                                 None if limit else Path(base.results_root) / f"robustness_{EXPERIMENT}_{variant}.csv",
                                 conf=conf, limit=limit)
        outputs.append(out)

    if len(outputs) > 1:
        print(f"== {variant}: prosjek ± std preko {len(outputs)} seedova ({split}) ==")
        for key in ("mAP50", "mAP50_95", "mAP33", "f1"):
            v = [o["row"][key] for o in outputs]
            print(f"  {key:9s} {np.mean(v):.4f} ± {np.std(v, ddof=1):.4f}")
    return outputs


# ----------------------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="evaluacija Eksperimenta 1 (metrike, vrijeme, results.csv, analiza, robusnost)")
    ap.add_argument("--variant", required=True, choices=VARIANTS)
    ap.add_argument("--split", required=True, choices=SPLITS, help="test samo za konačno poređenje")
    ap.add_argument("--seeds", type=int, nargs="+", help="seedovi modela (inače iz konfiguracije)")
    ap.add_argument("--config", help="JSON konfiguracija (za localization_only i podrazumijevane putanje)")
    ap.add_argument("--root", help="folder s DeepPCB-om")
    ap.add_argument("--results-root", help="folder s rezultatima i modelima")
    ap.add_argument("--results-csv", help="putanja results.csv (inače <results-root>/results.csv)")
    ap.add_argument("--conf", type=float, default=0.25, help="prag pouzdanosti za P/R/F1 i analizu grešaka")
    ap.add_argument("--nms-iou", type=float, help="prag NMS-a (inače iz konfiguracije modela)")
    ap.add_argument("--min-score", type=float, help="najmanji score koji se upisuje")
    ap.add_argument("--limit", type=int, help="samo prvih N slika (brza provjera; ništa se ne upisuje u results.csv)")
    ap.add_argument("--no-timing", action="store_true", help="ne mjeri vrijeme inferencije")
    ap.add_argument("--timing-runs", type=int, default=100, help="broj mjerenih poziva (protokol: 100)")
    ap.add_argument("--analysis", action="store_true", help="analiza grešaka za prvi seed (rf/svm)")
    ap.add_argument("--robustness", action="store_true", help="robusnost za prvi seed (sporo: 16 prolaza kroz skup)")
    a = ap.parse_args(argv)

    base = ExperimentConfig.load(a.config) if a.config else ExperimentConfig()
    base = replace(base, data_root=a.root or base.data_root, results_root=a.results_root or base.results_root)
    overrides = {k: v for k, v in (("nms_iou", a.nms_iou), ("min_score", a.min_score)) if v is not None}
    run(base, a.variant, a.split, seeds=a.seeds, conf=a.conf, limit=a.limit, timing=not a.no_timing,
        timing_runs=a.timing_runs, analysis=a.analysis, robustness=a.robustness,
        results_csv=a.results_csv, **overrides)
    return 0


if __name__ == "__main__":
    sys.exit(main())
