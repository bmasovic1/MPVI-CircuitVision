"""Eksperiment 4: RT-DETR (ulaz je samo test slika, bez template slike).

U poređenju je kontrola za YOLO + template, a služi i za pitanje 4 iz docs/PLAN.md (ponašanje na sitnim defektima).
Konvencije prate src/experiment_3_yolo_template/yolo_baseline.py (isti format predikcija, imena varijanti i putanje).

Ovaj fajl se gradi korak po korak. Za sada sadrži samo pomoćne funkcije koje ne trebaju GPU ni Ultralytics:
pretvaranje Ultralytics rezultata u zajednički format (docs/FORMAT.md), imena varijanti i zaštitu od prepisivanja težina.
"""
from pathlib import Path

import numpy as np

EXPERIMENT = "exp4"
VARIANT = "rtdetr"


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
