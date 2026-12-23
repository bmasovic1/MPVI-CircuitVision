"""Komandna linija za eksperiment 1 (isti koraci kao notebook 01_resnet18_colab.ipynb).

    python -m src.experiment_1_resnet.run recall
    python -m src.experiment_1_resnet.run train --seeds 0 1 2
    python -m src.experiment_1_resnet.run evaluate --split val
    python -m src.experiment_1_resnet.run robustness --split test
    python -m src.experiment_1_resnet.run all --test
"""
import argparse
import matplotlib

matplotlib.use("Agg")  # grafikoni se samo snimaju, bez prozora

from dataclasses import replace  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.data.deeppcb import read_ann  # noqa: E402
from src.evaluation.metrics import get_split_items, iou_matrix  # noqa: E402
from src.experiment_1_resnet.config import Config  # noqa: E402
from src.experiment_1_resnet.dataset import build_samples  # noqa: E402
from src.experiment_1_resnet.experiment import (Paths, comparison_figures, error_analysis, evaluate_run,  # noqa: E402
                                                plot_per_class, plot_training, run_all_robustness, sensitivity,
                                                summarize_robustness)
from src.experiment_1_resnet.opencv_pipeline import load_gray, preprocess  # noqa: E402
from src.experiment_1_resnet.train import train_or_load, weights_path  # noqa: E402

MODES = ("template", "test")


def candidate_recall(split: str, cfg: Config) -> dict:
    hit50 = hit33 = total = n = 0
    items = get_split_items(split)
    for it in items:
        _, _, boxes = preprocess(load_gray(it["test"]), load_gray(it["temp"]), cfg)
        gt = np.array(read_ann(it["ann"]), float)[:, :4]
        best = iou_matrix(gt, boxes).max(1) if len(boxes) else np.zeros(len(gt))
        hit50 += (best >= 0.5).sum()
        hit33 += (best >= 0.33).sum()
        total += len(gt)
        n += len(boxes)
    return {"recall@0.5": hit50 / total, "recall@0.33": hit33 / total, "kandidata/slici": n / len(items)}


def setup(args):
    quick = args.quick
    results, drive = (Path("runs/quick_run/results"), Path("runs/quick_run/drive")) if quick else (Path(args.results), Path(args.drive))
    cfg = Config(epochs=2 if quick else args.epochs, runs_dir=str(drive / "runs"))
    seeds = (0,) if quick else tuple(args.seeds)
    paths = Paths(results, drive)
    paths.figures.mkdir(parents=True, exist_ok=True)
    return cfg, seeds, paths


def get_models(cfg: Config, seeds, args):
    """Trenira modele kojih nema (ili sve uz --overwrite); postojeće učitava s diska."""
    train_data = val_data = None
    models, records = {}, {}
    limit = 16 if args.quick else None
    for mode in MODES:
        for seed in seeds:
            mode_cfg = replace(cfg, input_mode=mode)
            if train_data is None and (args.overwrite or args.quick or not weights_path(mode_cfg, seed).exists()):
                train_data = build_samples("train", cfg, add_gt=True, limit=limit)
                val_data = build_samples("val", cfg, limit=4 if args.quick else None)
            print(f"\n=== ulaz: {mode}, seed {seed} ===")
            models[mode, seed], records[mode, seed] = train_or_load(
                train_data, val_data, mode_cfg, seed, overwrite=args.overwrite or args.quick)
    return models, records


def cmd_recall(args):
    cfg, _, paths = setup(args)
    recall = pd.DataFrame({
        "osnovno": candidate_recall("val", replace(cfg, align=False, merge_boxes=False)),
        "+ poravnanje": candidate_recall("val", replace(cfg, merge_boxes=False)),
        "+ spajanje boxova": candidate_recall("val", cfg)}).T
    recall.round(4).to_csv(paths.results / "exp1" / "opencv_recall.csv", index_label="postupak")
    print(recall.round(4))


def cmd_train(args):
    cfg, seeds, paths = setup(args)
    _, records = get_models(cfg, seeds, args)
    plot_training({(f"resnet18_{m}", s): r for (m, s), r in records.items()}, paths)
    print(f"ukupno treniranje: {sum(r['seconds'] for r in records.values()) / 60:.1f} min")


def evaluate_split(models, cfg, seeds, split, paths):
    results = {(mode, seed): evaluate_run(model, replace(cfg, input_mode=mode), seed, split, paths)
               for (mode, seed), model in models.items()}
    print(comparison_figures(split, paths))
    preds, res, _ = results["template", seeds[0]]
    plot_per_class(preds, res, "resnet18_template", split, paths)
    for mode in MODES:
        print(f"\n=== greške: resnet18_{mode}, seed {seeds[0]} ===")
        print(error_analysis(replace(cfg, input_mode=mode), seeds[0], split, paths))


def cmd_evaluate(args):
    cfg, seeds, paths = setup(args)
    models, _ = get_models(cfg, seeds, args)
    evaluate_split(models, cfg, seeds, args.split, paths)


def cmd_robustness(args):
    cfg, seeds, paths = setup(args)
    models, _ = get_models(cfg, seeds, args)
    run_all_robustness(models, cfg, seeds, args.split, paths, limit=20 if args.quick else None,
                       overwrite=args.overwrite or args.quick)
    summary = summarize_robustness(seeds, args.split, paths)
    print(summary.pivot_table(index=["perturbation", "level"], columns="variant", values="mAP50_mean",
                              sort=False).round(3))


def cmd_sensitivity(args):
    _, seeds, paths = setup(args)
    print(sensitivity(["resnet18_template", "resnet18_test"], seeds, paths))


def cmd_all(args):
    cfg, seeds, paths = setup(args)
    models, records = get_models(cfg, seeds, args)
    plot_training({(f"resnet18_{m}", s): r for (m, s), r in records.items()}, paths)
    evaluate_split(models, cfg, seeds, "val", paths)
    split = "val"
    if args.test:
        split = "test"
        evaluate_split(models, cfg, seeds, "test", paths)
    run_all_robustness(models, cfg, seeds, split, paths, limit=20 if args.quick else None,
                       overwrite=args.overwrite or args.quick)
    summarize_robustness(seeds, split, paths)
    if args.test:
        print(sensitivity(["resnet18_template", "resnet18_test"], seeds, paths))
    cmd_recall(args)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    common.add_argument("--epochs", type=int, default=Config.epochs)
    common.add_argument("--results", default="results", help="dio koji ide u repo (CSV-ovi, grafikoni)")
    common.add_argument("--drive", default="runs/exp1", help="teški fajlovi (težine, predikcije, slike grešaka); runs/ je u .gitignore")
    common.add_argument("--overwrite", action="store_true", help="trenira i računa ponovo iako rezultati postoje")
    common.add_argument("--quick", action="store_true",
                        help="brza proba (2 epohe, 1 seed, malo slika) u runs/quick_run/; results.csv se ne dira")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("recall", parents=[common], help="recall OpenCV kandidata (validacija)").set_defaults(func=cmd_recall)
    sub.add_parser("train", parents=[common], help="trenira 6 modela (postojeće učitava)").set_defaults(func=cmd_train)
    for name, func, text in (("evaluate", cmd_evaluate, "predikcije, results.csv, tabele, analiza grešaka"),
                             ("robustness", cmd_robustness, "robusnost i kontrole noalign / nobinarize")):
        p = sub.add_parser(name, parents=[common], help=text)
        p.add_argument("--split", choices=("val", "test"), default="val")
        p.set_defaults(func=func)
    sub.add_parser("sensitivity", parents=[common], help="test bez slike 44000020").set_defaults(func=cmd_sensitivity)
    p = sub.add_parser("all", parents=[common], help="sve redom (uz --test i konačna evaluacija na testu)")
    p.add_argument("--test", action="store_true", help="dodaje test skup, robusnost na testu i osjetljivost")
    p.set_defaults(func=cmd_all)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
