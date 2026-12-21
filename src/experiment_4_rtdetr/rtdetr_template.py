"""Eksperiment 4, varijante s template slikom: RT-DETR s ulazom (T, P, D) ili (T, P, T).

Isti model, iste epohe, rezolucija, podjela, augmentacije i seedovi kao RT-DETR bez templatea (rtdetr.py); mijenja se samo ulaz.
Dataset s tri kanala pravi se istom funkcijom kao za YOLO (src/experiment_3_yolo_template/yolo_template.py), pa se
folderi data/yolo_template_<mode>/ dijele s eksperimentom 3 (ako su već napravljeni, ne prave se ponovo).

  mode   kanali           varijanta u results.csv
  ttd    (T, P, D)        rtdetr_template_ttd   (test, template, |T - P|)
  tt     (T, P, T)        rtdetr_template_tt    (test i template, mreža sama računa razliku)

Redoslijed (iz korijena projekta); epohe i batch moraju biti isti kao za rtdetr bez templatea (50 i 8):
  python -m src.data.to_yolo
  python -m src.experiment_4_rtdetr.rtdetr_template run --mode ttd --seeds 0 1 2 --epochs 50 --batch 8 \\
      --project <DRIVE>/runs/exp4_rtdetr_template_ttd --results-dir <DRIVE>/results/exp4_rtdetr_template_ttd \\
      --csv <DRIVE>/results/results_exp4.csv --splits val test
"""
import argparse
from pathlib import Path

from src.experiment_3_yolo_template.yolo_template import MODES, dataset_dir, ensure_prepared

from .rtdetr import (EXPERIMENT, VARIANT, add_train_args, check_not_overwriting, evaluate_and_log, predict, tagged,
                     time_inference, train)

TEMPLATE_MODES = ("ttd", "tt")  # "d" (samo razlika) nije dio eksperimenta 4


def variant_name(mode, tag=""):
    return tagged(f"{VARIANT}_template_{mode}", tag)


def run(a):
    from src.evaluation.compare import describe_hardware

    d = ensure_prepared(a.mode)
    variant = variant_name(a.mode, a.tag)
    hardware = describe_hardware()
    results_dir = Path(a.results_dir) if a.results_dir else Path("results") / f"{EXPERIMENT}_{variant}"
    check_not_overwriting(a.project, a.seeds, a.overwrite)
    for seed in a.seeds:
        print(f"\n===== {variant}, seed {seed} =====")
        best = train(a.model, seed, a.epochs, a.imgsz, a.batch, a.device, a.project, str(d / "dataset.yaml"), a.patience,
                     a.workers, a.fraction, deterministic=not a.no_deterministic)
        ms = None
        if not a.no_time:
            t = time_inference(best, imgsz=a.imgsz, conf=a.conf, device=a.device, yolo_dir=d)
            ms = t["ms_mean"]
            print(f"Vrijeme inferencije: {ms:.1f} ms po slici ({t['hardware']})")
        for split in a.splits:
            out = results_dir / f"seed{seed}" / f"predictions_{split}.json"
            predict(best, split, out, a.imgsz, a.conf, batch=a.pred_batch, device=a.device, yolo_dir=d)
            evaluate_and_log(out, split, seed, ms, hardware, a.csv, variant=variant)


def main():
    ap = argparse.ArgumentParser(description="RT-DETR s template slikom")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare", help="samo pravljenje dataseta s tri kanala")
    p.add_argument("--mode", choices=TEMPLATE_MODES, required=True)
    r = sub.add_parser("run", help="priprema (ako treba) + trening + vrijeme + predikcije + evaluacija za svaki seed")
    add_train_args(r)
    r.add_argument("--mode", choices=TEMPLATE_MODES, required=True)
    r.add_argument("--seeds", type=int, nargs="+", default=[0])
    r.add_argument("--splits", nargs="+", default=["val"], choices=["val", "test"],
                   help="test samo za konačno poređenje, ne za podešavanje")
    r.add_argument("--conf", type=float, default=0.001)
    r.add_argument("--pred-batch", type=int, default=16, help="veličina paketa pri predikciji (ne utiče na rezultate)")
    r.add_argument("--no-time", action="store_true")
    r.add_argument("--results-dir", default=None, help="zadano: results/exp4_rtdetr_template_<mode>[_<tag>]")
    r.add_argument("--csv", default="results/results.csv")
    a = ap.parse_args()
    if a.cmd == "run" and a.data != "data/yolo/dataset.yaml":
        print("UPOZORENJE: --data se ovdje ne koristi; dataset se uzima iz data/yolo_template_<mode>/")
    if a.cmd == "prepare":
        from src.experiment_3_yolo_template.yolo_template import prepare

        prepare(a.mode)
    else:
        if a.project == "runs/exp4_rtdetr":  # zadana putanja bi pomiješala težine različitih varijanti
            a.project = f"runs/{EXPERIMENT}_{variant_name(a.mode, a.tag)}"
        run(a)


if __name__ == "__main__":
    main()
