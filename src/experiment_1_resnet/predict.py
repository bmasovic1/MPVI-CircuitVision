"""Detektor: OpenCV kandidati -> ResNet-18 -> NMS, izlaz u formatu docs/FORMAT.md."""
import numpy as np
import torch

from src.evaluation.metrics import get_split_items, image_id, iou_matrix
from src.experiment_1_resnet.config import Config
from src.experiment_1_resnet.dataset import to_input
from src.experiment_1_resnet.opencv_pipeline import load_gray, make_crop, preprocess


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> np.ndarray:
    order = np.argsort(-scores, kind="stable")
    keep = []
    while len(order):
        i, order = order[0], order[1:]
        keep.append(i)
        order = order[iou_matrix(boxes[i:i + 1], boxes[order])[0] <= iou_thr]
    return np.array(keep, dtype=int)


class Detector:
    def __init__(self, model, cfg: Config):
        self.cfg = cfg
        self.device = next(model.parameters()).device
        self.model = model.eval()

    @torch.no_grad()
    def predict(self, test: np.ndarray, temp: np.ndarray, image_id: str | None = None):
        """Vraća (boxes (M, 4), scores (M,), cls (M,) 1-6). Potpis odgovara run_robustness."""
        empty = np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=int)
        test, temp, boxes = preprocess(test, temp, self.cfg)
        if len(boxes) == 0:
            return empty
        crops = np.stack([make_crop(test, temp, b, self.cfg) for b in boxes])
        x = to_input(crops, self.cfg.input_mode).to(self.device)
        probs = self.model(x).softmax(1)[:, 1:].cpu().numpy()  # bez klase pozadine
        scores, cls = probs.max(1).astype(float), probs.argmax(1) + 1
        keep = np.flatnonzero(scores >= self.cfg.min_score)
        if len(keep) == 0:
            return empty
        keep = keep[nms(boxes[keep], scores[keep], self.cfg.nms_iou)]
        return boxes[keep], np.clip(scores[keep], 0, 1), cls[keep]


def predict_split(detector: Detector, split: str, limit: int | None = None) -> dict:
    preds = {}
    for item in get_split_items(split, detector.cfg.data_root)[:limit]:
        preds[image_id(item)] = detector.predict(load_gray(item["test"]), load_gray(item["temp"]))
    return preds
