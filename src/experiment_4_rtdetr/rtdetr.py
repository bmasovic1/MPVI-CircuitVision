"""Eksperiment 4: RT-DETR (ulaz je samo test slika, bez template slike).

U poređenju je kontrola za YOLO + template, a služi i za pitanje 4 iz docs/PLAN.md (ponašanje na sitnim defektima).
Konvencije prate src/experiment_3_yolo_template/yolo_baseline.py (isti format predikcija, imena varijanti i putanje,
ista verzija Ultralyticsa i iste augmentacije). Treniranje treba GPU (Google Colab); ostalo radi i lokalno.

Ovaj fajl se gradi korak po korak. Za sada: pomoćne funkcije, treniranje, predikcije, vrijeme inferencije,
evaluacija i upis u results/results.csv.

Iz korijena projekta:
  python scripts/download_data.py
  python -m src.data.to_yolo
  python -m src.experiment_4_rtdetr.rtdetr train --seed 0
  python -m src.experiment_4_rtdetr.rtdetr predict --weights runs/exp4_rtdetr/seed0/weights/best.pt --split val
  python -m src.experiment_4_rtdetr.rtdetr run --seeds 0 --splits val   # sve odjednom, po seedu

Uz težine se upisuje train_info.json (trajanje, sekunde po epohi, vršna GPU memorija, hiperparametri, hardver) jer
docs/PLAN.md traži da se to dokumentuje za RT-DETR.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

EXPERIMENT = "exp4"
# Ista verzija Ultralyticsa kao u eksperimentu 3 (src/experiment_3_yolo_template/yolo_baseline.py), radi uporedivosti.
ULTRALYTICS_VERSION = "8.4.204"
VARIANT = "rtdetr"
DATA_YAML = "data/yolo/dataset.yaml"
# Iste augmentacije kao u eksperimentu 3; sve ostalo su zadane vrijednosti Ultralyticsa.
AUG = {"hsv_h": 0.0, "hsv_s": 0.0}
YOLO_DIR = "data/yolo"
RESULTS_DIR = Path("results") / f"{EXPERIMENT}_{VARIANT}"
# RT-DETR nema NMS pa nema ni 'iou' praga; max_det je isti kao kod YOLO baselinea radi jednakih uslova
# (DeepPCB ima najviše 15 defekata po slici).
MAX_DET = 100


# ----------------------------------------------------------------------------- pomoćne funkcije

def image_id_from_path(path):
    """Ime slike u FORMAT.md obliku: bez nastavka i bez _test (npr. 20085000_test.jpg -> 20085000)."""
    return Path(path).stem.removesuffix("_test")


def results_to_preds(results, image_ids):
    """Ultralytics rezultati -> {image_id: (boxes Nx4 pikseli x1y1x2y2, scores N, cls N u rasponu 1-6)}.

    Ultralytics klase broji od 0 (open = 0), a zajednički format od 1, zato + 1. RT-DETR ne reže boxove na sliku, pa se
    ovdje režu na [0, 640], a degenerisani (širina ili visina < 1 px) izbacuju: neispravan box PREKIDA evaluaciju
    (docs/FORMAT.md).
    """
    preds = {}
    for img_id, r in zip(image_ids, results):
        b = r.boxes
        boxes = np.clip(b.xyxy.cpu().numpy().astype(float).reshape(-1, 4), 0, 640).round(2)
        scores = np.clip(b.conf.cpu().numpy().astype(float).reshape(-1), 0, 1).round(4)
        cls = b.cls.cpu().numpy().astype(int).reshape(-1) + 1
        ok = ((boxes[:, 2] - boxes[:, 0]) >= 1) & ((boxes[:, 3] - boxes[:, 1]) >= 1)
        preds[img_id] = (boxes[ok], scores[ok], cls[ok])
    return preds


def check_ultralytics_version():
    """Ispisuje verziju Ultralyticsa i upozorava ako se razlikuje od dogovorene."""
    import ultralytics

    v = getattr(ultralytics, "__version__", "?")
    print(f"Ultralytics {v}")
    if v != ULTRALYTICS_VERSION:
        print(f"UPOZORENJE: dogovorena verzija je {ULTRALYTICS_VERSION}; rezultati različitih verzija nisu uporedivi.")


def _split_paths(split, yolo_dir=YOLO_DIR):
    folder = Path(yolo_dir) / "images" / split
    paths = sorted([*folder.glob("*.jpg"), *folder.glob("*.png")])
    if not paths:
        raise FileNotFoundError(f"nema slika u {folder}; pokrenuti: python -m src.data.to_yolo")
    return paths


def tagged(name, tag=""):
    """Dodaje oznaku eksperimenta imenu varijante: ("rtdetr", "960") -> "rtdetr_960"."""
    return f"{name}_{tag}" if tag else name


def check_not_overwriting(project, seeds, overwrite=False):
    """Prekida ako bi trening prepisao već postojeće težine (Ultralytics ih tiho prepiše zbog exist_ok=True)."""
    if overwrite:
        return
    existing = [str(Path(project) / f"seed{s}" / "weights" / "best.pt") for s in seeds
                if (Path(project) / f"seed{s}" / "weights" / "best.pt").exists()]
    if existing:
        raise SystemExit("Težine već postoje i bile bi prepisane:\n  " + "\n  ".join(existing)
                         + "\nKoristi --tag za novi eksperiment (npr. --tag 960) ili --overwrite ako je prepisivanje namjerno.")


# ----------------------------------------------------------------------------- treniranje

def train(model="rtdetr-l.pt", seed=0, epochs=100, imgsz=640, batch=16, device=None, project="runs/exp4_rtdetr",
          data=DATA_YAML, patience=100, workers=2, fraction=1.0, deterministic=True):
    """Trenira RT-DETR samo na test slikama (data/yolo) i vraća putanju do best.pt (bira se po validaciji).

    Zapisuje train_info.json pored težina (docs/PLAN.md: trajanje, memorija, hiperparametri, seed, hardver).
    """
    import torch
    from ultralytics import RTDETR

    from src.evaluation.compare import describe_hardware

    check_ultralytics_version()
    project = str(Path(project).resolve())  # apsolutna putanja, da Ultralytics ne ubaci svoj runs/detect folder
    m = RTDETR(model)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    m.train(data=str(Path(data).resolve()), epochs=epochs, imgsz=imgsz, batch=batch, seed=seed,
            deterministic=deterministic, device=device, project=project, name=f"seed{seed}", exist_ok=True,
            patience=patience, workers=workers, fraction=fraction, **AUG)
    seconds = time.time() - t0
    save_dir = Path(m.trainer.save_dir)
    done = int(getattr(m.trainer, "epoch", epochs - 1)) + 1  # ranije zaustavljanje (patience) skraćuje trening
    info = {"experiment": EXPERIMENT, "model": model, "seed": seed, "epochs_requested": epochs, "epochs_done": done,
            "imgsz": imgsz, "batch": batch, "patience": patience, "fraction": fraction, "deterministic": deterministic,
            "augmentation": AUG, "ultralytics": ULTRALYTICS_VERSION, "train_seconds": round(seconds, 1),
            "seconds_per_epoch": round(seconds / max(done, 1), 1), "hardware": describe_hardware(),
            "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else None}
    (save_dir / "train_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(info, indent=2, ensure_ascii=False))
    return save_dir / "weights" / "best.pt"


# ----------------------------------------------------------------------------- predikcije

def predict(weights, split="val", out=None, imgsz=640, conf=0.001, batch=16, device=None, yolo_dir=YOLO_DIR,
            max_det=MAX_DET):
    """Predikcije na validaciji ili testu u formatu iz docs/FORMAT.md.

    Pouzdanost se spušta na 0.001 da evaluacija vidi i slabe predikcije (potrebno za mAP); prag 0.25 za P/R/F1
    primjenjuje sama evaluacija.
    """
    from ultralytics import RTDETR

    from src.evaluation.metrics import save_predictions

    paths = _split_paths(split, yolo_dir)
    ids = [image_id_from_path(p) for p in paths]
    model = RTDETR(str(weights))
    preds = {}
    for i in range(0, len(paths), batch):
        chunk_paths = [str(p) for p in paths[i : i + batch]]
        chunk_ids = ids[i : i + batch]
        results = model.predict(source=chunk_paths, imgsz=imgsz, conf=conf, batch=len(chunk_paths),
                                device=device, max_det=max_det, verbose=False, stream=True)
        preds.update(results_to_preds(results, chunk_ids))
    out = Path(out) if out else RESULTS_DIR / f"predictions_{split}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    save_predictions(preds, out)
    print(f"Predikcije ({len(preds)} slika) zapisane u {out}")
    return out


def time_inference(weights, split="val", n=110, imgsz=640, conf=0.001, device=None, yolo_dir=YOLO_DIR):
    """Vrijeme inferencije po slici (batch 1, 10 zagrijavanja, prosjek 100 slika) prema protokolu iz FORMAT.md."""
    from PIL import Image
    from ultralytics import RTDETR

    from src.evaluation.compare import measure_inference_time

    model = RTDETR(str(weights))
    # slike se učitavaju unaprijed i ne mjere se; Ultralytics za numpy nizove očekuje BGR redoslijed kanala
    imgs = [np.array(Image.open(p).convert("RGB"))[:, :, ::-1].copy() for p in _split_paths(split, yolo_dir)[:n]]
    sync = None
    try:
        import torch

        if torch.cuda.is_available():
            sync = torch.cuda.synchronize
    except Exception:
        pass
    return measure_inference_time(lambda x: model.predict(x, imgsz=imgsz, conf=conf, max_det=MAX_DET, device=device,
                                                          verbose=False), imgs, warmup=10, runs=100, sync=sync)


# ----------------------------------------------------------------------------- evaluacija i upis rezultata

def evaluate_and_log(pred_path, split, seed, ms_per_image=None, hardware=None, csv_path="results/results.csv",
                     variant=VARIANT):
    """Zajednička evaluacija nad fajlom s predikcijama + red u results.csv."""
    from src.evaluation.compare import append_result, result_row
    from src.evaluation.metrics import evaluate, format_report, load_ground_truth, load_predictions, validate_predictions

    gts = load_ground_truth(split)
    preds = load_predictions(pred_path)
    for w in validate_predictions(gts, preds):
        print("UPOZORENJE:", w)
    res = evaluate(gts, preds)
    print(format_report(res))
    row = result_row(EXPERIMENT, variant, seed, split, res, ms_per_image, hardware)
    append_result(row, csv_path)
    print(f"Red upisan u {csv_path}")
    return res


def run(a):
    """Za svaki seed: trening, vrijeme inferencije, predikcije, evaluacija i red u results.csv."""
    from src.evaluation.compare import describe_hardware

    hardware = describe_hardware()
    variant = tagged(VARIANT, a.tag)
    check_not_overwriting(a.project, a.seeds, a.overwrite)
    for seed in a.seeds:
        print(f"\n===== seed {seed} =====")
        best = train(a.model, seed, a.epochs, a.imgsz, a.batch, a.device, a.project, a.data, a.patience, a.workers,
                     a.fraction, deterministic=not a.no_deterministic)
        ms = None
        if not a.no_time:
            t = time_inference(best, imgsz=a.imgsz, conf=a.conf, device=a.device)
            ms = t["ms_mean"]
            print(f"Vrijeme inferencije: {ms:.1f} ms po slici ({t['hardware']})")
        for split in a.splits:
            out = Path(a.results_dir) / f"seed{seed}" / f"predictions_{split}.json"
            predict(best, split, out, a.imgsz, a.conf, batch=a.pred_batch, device=a.device)
            evaluate_and_log(out, split, seed, ms, hardware, a.csv, variant=variant)


# ----------------------------------------------------------------------------- CLI

def add_train_args(p):
    p.add_argument("--model", default="rtdetr-l.pt", help="predtrenirane težine (npr. rtdetr-l.pt, rtdetr-x.pt)")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16, help="ako ponestane GPU memorije (OOM), smanji na 8")
    p.add_argument("--device", default=None, help="npr. 0 za prvi GPU; zadano: Ultralytics bira sam")
    p.add_argument("--project", default="runs/exp4_rtdetr", help="gdje se spremaju težine (na Colabu: Google Drive)")
    p.add_argument("--data", default=DATA_YAML)
    p.add_argument("--patience", type=int, default=100)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--fraction", type=float, default=1.0, help="udio trening skupa (za brzu probu, npr. 0.1)")
    p.add_argument("--tag", default="", help="oznaka eksperimenta (npr. 960): dodaje se imenu varijante i foldera s težinama")
    p.add_argument("--overwrite", action="store_true", help="dozvoli prepisivanje postojećih težina")
    p.add_argument("--no-deterministic", action="store_true", help="isključi deterministic=True ako ga RT-DETR ne podnosi")


def main():
    ap = argparse.ArgumentParser(description="RT-DETR (samo test slika)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="samo treniranje")
    add_train_args(t)
    t.add_argument("--seed", type=int, default=0)

    p = sub.add_parser("predict", help="predikcije iz gotovih težina")
    p.add_argument("--weights", required=True)
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--out")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=float, default=0.001)
    p.add_argument("--device", default=None)

    r = sub.add_parser("run", help="treniranje + vrijeme + predikcije + evaluacija + results.csv za svaki seed")
    add_train_args(r)
    r.add_argument("--seeds", type=int, nargs="+", default=[0])
    r.add_argument("--splits", nargs="+", default=["val"], choices=["val", "test"],
                   help="test samo za konačno poređenje, ne za podešavanje")
    r.add_argument("--conf", type=float, default=0.001)
    r.add_argument("--pred-batch", type=int, default=16, help="veličina paketa pri predikciji (ne utiče na rezultate)")
    r.add_argument("--no-time", action="store_true", help="preskoči mjerenje vremena")
    r.add_argument("--results-dir", default=str(RESULTS_DIR), help="gdje idu predikcije (za probu: privremeni folder)")
    r.add_argument("--csv", default="results/results.csv", help="gdje se upisuje red s rezultatima (za probu: privremeni fajl)")

    a = ap.parse_args()
    if a.cmd in ("train", "run") and a.tag and a.project == "runs/exp4_rtdetr":
        a.project = f"runs/{EXPERIMENT}_{tagged(VARIANT, a.tag)}"  # zadana putanja dobija oznaku; izričito zadana se ne dira
    if a.cmd == "run" and a.tag and a.results_dir == str(RESULTS_DIR):
        a.results_dir = str(Path("results") / f"{EXPERIMENT}_{tagged(VARIANT, a.tag)}")
    if a.cmd == "train":
        check_not_overwriting(a.project, [a.seed], a.overwrite)
        best = train(a.model, a.seed, a.epochs, a.imgsz, a.batch, a.device, a.project, a.data, a.patience, a.workers,
                     a.fraction, deterministic=not a.no_deterministic)
        print("Najbolje težine:", best)
    elif a.cmd == "predict":
        predict(a.weights, a.split, a.out, a.imgsz, a.conf, device=a.device)
    else:
        run(a)


if __name__ == "__main__":
    main()
