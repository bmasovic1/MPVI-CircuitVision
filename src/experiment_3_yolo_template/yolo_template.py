"""Eksperiment 3, varijante (b) i (c): YOLO s template slikom i ablacija ulaza.

Isti YOLO model, iste epohe, rezolucija, podjela, augmentacije i seedovi kao baseline; mijenja se samo ulaz.
Slika s tri kanala se sastavlja od test slike (T), template slike (P) i apsolutne razlike (D = |T - P|):

  mode   kanali           šta ispituje
  ttd    (T, P, D)        glavna varijanta: test, template i razlika
  tt     (T, P, T)        test i template bez eksplicitne razlike (mreža sama računa razliku); treći kanal ponavlja T
  d      (D, D, D)        samo razlika (nema izvorne slike)
  baseline (T, T, T)      kontrola, vidi yolo_baseline.py

Slike se pišu kao PNG (bez gubitaka; JPEG bi pokvario razliku), a oznake su iste kao u data/yolo.

Redoslijed (iz korijena projekta):
  python -m src.data.to_yolo                       # preduslov: oznake i podjela
  python -m src.experiment_3_yolo_template.yolo_template run --mode ttd --seeds 0 1 2 --splits val
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from src.data.deeppcb import DEFAULT_ROOT, read_split, split_by_group
from src.data.to_yolo import write_split

from .yolo_baseline import (DATA_YAML, EXPERIMENT, add_train_args, check_not_overwriting, evaluate_and_log, predict, tagged,
                            time_inference, train)

MODES = ("ttd", "tt", "d")


def make_channels(mode, test, temp):
    """Tri kanala (H, W, 3) uint8 za zadani mode iz test i template slike (sivi tonovi, H x W)."""
    diff = np.abs(test.astype(np.int16) - temp.astype(np.int16)).astype(np.uint8)
    if mode == "ttd":
        chans = (test, temp, diff)
    elif mode == "tt":
        chans = (test, temp, test)
    elif mode == "d":
        chans = (diff, diff, diff)
    else:
        raise ValueError(f"nepoznat mode {mode!r}; dozvoljeno: {MODES}")
    return np.stack(chans, axis=-1)


def dataset_dir(mode):
    return Path("data") / f"yolo_template_{mode}"


def variant_name(mode, tag=""):
    return tagged(f"yolo_template_{mode}", tag)


def prepare(mode, root=DEFAULT_ROOT, val_fraction=0.2, seed=42, out=None):
    """Pravi data/yolo_template_<mode>/ (train/val/test, PNG slike, YOLO oznake, dataset.yaml). Isti split kao to_yolo."""
    out = Path(out) if out else dataset_dir(mode)
    train_items, val_items = split_by_group(read_split("trainval", root), val_fraction, seed)
    splits = [(train_items, "train"), (val_items, "val"), (read_split("test", root), "test")]
    for items, split in splits:
        write_split(items, out, split)  # iste oznake i imena kao baseline (jpg slika se zatim zamjenjuje)
        for it in items:
            stem = it["test"].stem
            test = np.array(Image.open(it["test"]).convert("L"))
            temp = np.array(Image.open(it["temp"]).convert("L"))
            Image.fromarray(make_channels(mode, test, temp), "RGB").save(out / "images" / split / f"{stem}.png")
            (out / "images" / split / f"{stem}.jpg").unlink()
        print(f"{split}: {len(items)} slika")
    base = Path(DATA_YAML).read_text()
    yaml = []
    for line in base.splitlines():
        yaml.append(f"path: {out.resolve()}" if line.startswith("path:") else line)
    (out / "dataset.yaml").write_text("\n".join(yaml) + "\n")
    print("Zapisano:", out / "dataset.yaml")
    return out


def ensure_prepared(mode):
    d = dataset_dir(mode)
    if not (d / "dataset.yaml").exists():
        if not Path(DATA_YAML).exists():
            raise FileNotFoundError("prvo pokrenuti: python -m src.data.to_yolo")
        prepare(mode)
    return d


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
                     a.workers, a.fraction)
        ms = None
        if not a.no_time:
            t = time_inference(best, imgsz=a.imgsz, device=a.device, yolo_dir=d)
            ms = t["ms_mean"]
            print(f"Vrijeme inferencije: {ms:.1f} ms po slici ({t['hardware']})")
        for split in a.splits:
            out = results_dir / f"seed{seed}" / f"predictions_{split}.json"
            predict(best, split, out, a.imgsz, a.conf, device=a.device, yolo_dir=d)
            evaluate_and_log(out, split, seed, ms, hardware, a.csv, variant=variant)


def main():
    ap = argparse.ArgumentParser(description="YOLO s template slikom i ablacija ulaza")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare", help="samo pravljenje dataseta s tri kanala")
    p.add_argument("--mode", choices=MODES, required=True)
    r = sub.add_parser("run", help="priprema (ako treba) + treniranje + predikcije + vrijeme + evaluacija za svaki seed")
    add_train_args(r)
    r.add_argument("--mode", choices=MODES, required=True)
    r.add_argument("--seeds", type=int, nargs="+", default=[0])
    r.add_argument("--splits", nargs="+", default=["val"], choices=["val", "test"],
                   help="test samo za konačno poređenje, ne za podešavanje")
    r.add_argument("--conf", type=float, default=0.001)
    r.add_argument("--no-time", action="store_true")
    r.add_argument("--results-dir", default=None, help="zadano: results/exp3_yolo_template_<mode>[_<tag>]")
    r.add_argument("--csv", default="results/results.csv")
    a = ap.parse_args()
    if a.cmd == "run" and a.data != DATA_YAML:
        print("UPOZORENJE: --data se ovdje ne koristi; dataset se uzima iz data/yolo_template_<mode>/")
    if a.cmd == "prepare":
        prepare(a.mode)
    else:
        if a.project == "runs/exp3_yolo_baseline":  # zadana putanja iz baselinea bi pomiješala težine različitih varijanti
            a.project = f"runs/exp3_{variant_name(a.mode, a.tag)}"
        run(a)


if __name__ == "__main__":
    main()
