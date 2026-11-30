"""Detektor Eksperimenta 1: par slika (test, template) -> detekcije, i upis predikcija u formatu docs/FORMAT.md.

Za jedan par slika:
  1. kandidati iz razlike slika (candidates.py) i njihove karakteristike (features.py)
  2. model daje vjerovatnoće klasa 0-6; za svaki kandidat se uzima NAJBOLJI TIP DEFEKTA (1-6), a score je njegova
     vjerovatnoća. Kandidati koji liče na pozadinu tako dobiju mali score (umjesto da se odbace), pa ih rangiranje
     u evaluaciji (mAP, prag pouzdanosti) samo stavi na dno; odbacuju se tek ispod `detect.min_score`.
  3. NMS (nezavisan od klase) uklanja duplikate iste regije

Varijanta `localization_only` nema model: svi kandidati se upisuju s `cls: 0` i `score: 1.0` (FORMAT.md).

`Detector.predict(test, temp, image_id)` ima potpis koji traži `src/evaluation/robustness.run_robustness` i vraća
`(boxes, scores, cls)`, pa se isti objekt koristi za predikcije, robusnost i mjerenje vremena inferencije.

Predikcije: python -m src.experiment_1_classical.detector --variant rf --split val
(test skup se koristi samo za konačno poređenje, kad su hiperparametri već izabrani na val skupu).
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from src.evaluation.metrics import iou_matrix, prediction_errors, save_predictions

from .candidates import extract_candidates
from .config import BACKGROUND, DetectConfig, ExperimentConfig, SPLITS, VARIANTS
from .dataset import get_items, iter_pairs
from .features import extract_features, feature_names
from .models import load_model

Detections = tuple[np.ndarray, np.ndarray, np.ndarray]  # boxes (M, 4) float, scores (M,) float, cls (M,) int


def _empty() -> Detections:
    return np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=int)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> np.ndarray:
    """Indeksi zadržanih boxova (opadajući score; pri izjednačenju ostaje raniji): greedy NMS, nezavisan od klase."""
    if not 0.0 < iou_thr <= 1.0:
        raise ValueError(f"iou_thr mora biti u (0, 1], dobijeno {iou_thr!r}")
    order = np.argsort(-np.asarray(scores, dtype=float), kind="stable")
    keep: list[int] = []
    while len(order):
        i = int(order[0])
        keep.append(i)
        if len(order) == 1:
            break
        rest = order[1:]
        order = rest[iou_matrix(boxes[i:i + 1], boxes[rest])[0] <= iou_thr]
    return np.array(keep, dtype=int)


class Detector:
    """Kandidati + klasifikator -> detekcije. `model=None` je varijanta samo s lokalizacijom (cls 0, score 1.0)."""

    def __init__(self, model, cfg: ExperimentConfig | None = None):
        self.cfg = cfg or ExperimentConfig()
        self.model = model
        if model is not None:
            if model.n_features_in_ != len(feature_names(self.cfg.features)):
                raise ValueError(f"model očekuje {model.n_features_in_} karakteristika, a konfiguracija daje "
                                 f"{len(feature_names(self.cfg.features))}; koristi konfiguraciju kojom je model treniran")
            # RF se trenira s n_jobs=-1, ali na ~17 kandidata po slici paralelizacija samo dodaje trošak niti
            # (izmjereno: 74 -> 27 ms po slici, isti rezultati). Mijenja se model koji je predan detektoru.
            if hasattr(model, "get_params") and "clf__n_jobs" in model.get_params():
                model.set_params(clf__n_jobs=1)
            self._classes = np.asarray(model.classes_, dtype=int)
            self._defect_cols = np.flatnonzero(self._classes != BACKGROUND)
            if len(self._defect_cols) == 0:
                raise ValueError("model nema nijednu klasu defekta")

    @classmethod
    def from_dir(cls, model_dir: str | Path, detect: DetectConfig | None = None) -> "Detector":
        """Učitava model s konfiguracijom kojom je treniran (kandidati i karakteristike moraju biti isti)."""
        model, meta = load_model(model_dir)
        cfg = ExperimentConfig.from_dict(meta["config"])
        return cls(model, replace(cfg, detect=detect) if detect else cfg)

    def predict(self, test: np.ndarray, temp: np.ndarray, image_id: str | None = None) -> Detections:
        """Detekcije za jedan par (uint8, 640x640, sivi tonovi). `image_id` se ne koristi (potpis za robusnost)."""
        cand = extract_candidates(test, temp, self.cfg.candidates)
        if len(cand) == 0:
            return _empty()
        if self.model is None:
            boxes, scores, cls = cand.boxes, np.ones(len(cand)), np.full(len(cand), BACKGROUND, dtype=int)
        else:
            proba = self.model.predict_proba(extract_features(test, temp, cand, self.cfg.features))
            best = self._defect_cols[proba[:, self._defect_cols].argmax(axis=1)]
            scores = np.clip(proba[np.arange(len(proba)), best], 0.0, 1.0)
            cls, boxes = self._classes[best], cand.boxes
            keep = scores >= self.cfg.detect.min_score
            boxes, scores, cls = boxes[keep], scores[keep], cls[keep]
        if len(boxes) == 0:
            return _empty()
        keep = nms(boxes, scores, self.cfg.detect.nms_iou)
        return boxes[keep], scores[keep], cls[keep]


def load_detectors(base: ExperimentConfig, variant: str, seeds: tuple[int, ...] | list[int] | None = None,
                   **detect_overrides: float) -> list[tuple[int | None, Detector]]:
    """Detektori varijante kao lista (seed, detektor); za `localization_only` jedan detektor sa seedom None.

    `base` daje putanje (data_root, results_root) i, za localization_only, cijelu konfiguraciju; za rf/svm se
    konfiguracija kandidata i karakteristika uzima iz modela. `detect_overrides` (nms_iou, min_score) zamjenjuju
    vrijednosti iz konfiguracije modela.
    """
    if variant not in VARIANTS:
        raise ValueError(f"nepoznata varijanta {variant!r}; dozvoljeno: {VARIANTS}")
    if variant == "localization_only":
        return [(None, Detector(None, replace(base, detect=replace(base.detect, **detect_overrides))))]
    seeds = tuple(seeds) if seeds else (base.train.rf_seeds if variant == "rf" else base.train.svm_seeds)
    out = []
    for seed in seeds:
        det = Detector.from_dir(base.results_dir(variant) / f"model_seed{seed}")
        det.cfg = replace(det.cfg, data_root=base.data_root, results_root=base.results_root,
                          detect=replace(det.cfg.detect, **detect_overrides))
        out.append((seed, det))
    return out


def predict_split(detector: Detector, split: str, limit: int | None = None) -> dict[str, Detections]:
    """Predikcije za sve slike skupa: {image_id: (boxes, scores, cls)}; i slika bez detekcija dobija zapis."""
    items = get_items(split, detector.cfg)
    if limit:
        items = items[:limit]
    preds = {pair.image_id: detector.predict(pair.test, pair.temp, pair.image_id) for pair in iter_pairs(items)}
    errors = prediction_errors(preds)
    if errors:
        raise ValueError("neispravne predikcije:\n  - " + "\n  - ".join(errors))
    return preds


def write_predictions(preds: dict[str, Detections], path: str | Path) -> Path:
    """Upisuje predikcije u predictions_<skup>.json (docs/FORMAT.md) koristeći evaluacijski modul."""
    save_predictions(preds, path)
    return Path(path)


# ----------------------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="predikcije Eksperimenta 1 u formatu docs/FORMAT.md")
    ap.add_argument("--variant", required=True, choices=VARIANTS)
    ap.add_argument("--split", required=True, choices=SPLITS)
    ap.add_argument("--seeds", type=int, nargs="+", help="seedovi modela (inače iz konfiguracije); za localization_only se ignoriše")
    ap.add_argument("--config", help="JSON konfiguracija (za localization_only i podrazumijevane putanje)")
    ap.add_argument("--root", help="folder s DeepPCB-om")
    ap.add_argument("--results-root", help="folder s rezultatima i modelima")
    ap.add_argument("--nms-iou", type=float, help="prag NMS-a (inače iz konfiguracije modela)")
    ap.add_argument("--min-score", type=float, help="najmanji score koji se upisuje")
    ap.add_argument("--limit", type=int, help="samo prvih N slika (brza provjera)")
    a = ap.parse_args(argv)

    base = ExperimentConfig.load(a.config) if a.config else ExperimentConfig()
    base = replace(base, data_root=a.root or base.data_root, results_root=a.results_root or base.results_root)
    overrides = {k: v for k, v in (("nms_iou", a.nms_iou), ("min_score", a.min_score)) if v is not None}

    for seed, det in load_detectors(base, a.variant, a.seeds, **overrides):
        preds = predict_split(det, a.split, a.limit)
        path = write_predictions(preds, base.predictions_path(a.variant, a.split, seed))
        n = sum(len(p[0]) for p in preds.values())
        print(f"{a.variant}{'' if seed is None else f' seed {seed}'}: {len(preds)} slika, {n} detekcija -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
