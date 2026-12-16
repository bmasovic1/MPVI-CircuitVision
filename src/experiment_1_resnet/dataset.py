"""Priprema isječaka za ResNet-18. Podjela train/val/test ista je kao za sve eksperimente."""
import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.deeppcb import read_ann
from src.evaluation.metrics import get_split_items, iou_matrix
from src.experiment_1_resnet.config import IGNORE, Config
from src.experiment_1_resnet.opencv_pipeline import load_gray, make_crop, preprocess

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def label_boxes(boxes: np.ndarray, gt_boxes: np.ndarray, gt_cls: np.ndarray, cfg: Config) -> np.ndarray:
    """IoU >= pos_iou: klasa defekta; IoU < neg_iou: pozadina; između: IGNORE."""
    labels = np.zeros(len(boxes), dtype=np.int64)
    if len(boxes) == 0 or len(gt_boxes) == 0:
        return labels
    iou = iou_matrix(boxes, gt_boxes)
    best, overlap = iou.argmax(axis=1), iou.max(axis=1)
    labels[overlap >= cfg.neg_iou] = IGNORE
    labels[overlap >= cfg.pos_iou] = gt_cls[best[overlap >= cfg.pos_iou]]
    return labels


def jitter_boxes(boxes: np.ndarray, amount: float, rng: np.random.Generator) -> np.ndarray:
    size = np.tile(boxes[:, 2:] - boxes[:, :2], 2)
    return np.clip(boxes + rng.uniform(-amount, amount, boxes.shape) * size, 0, 640)


def build_samples(split: str, cfg: Config, add_gt: bool = False, limit: int | None = None,
                  seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Vraća (isječci uint8 (N, 3, S, S), oznake (N,)). add_gt dodaje pomjerene GT boxove (samo za trening)."""
    rng = np.random.default_rng(seed)
    crops, labels = [], []
    for item in get_split_items(split, cfg.data_root)[:limit]:
        test = load_gray(item["test"])
        test, temp, boxes = preprocess(test, load_gray(item["temp"]), cfg)
        ann = np.array(read_ann(item["ann"]), dtype=float).reshape(-1, 5)
        gt_boxes, gt_cls = ann[:, :4], ann[:, 4].astype(int)
        y = label_boxes(boxes, gt_boxes, gt_cls, cfg)
        boxes, y = boxes[y != IGNORE], y[y != IGNORE]
        if add_gt:
            for _ in range(cfg.gt_jitter_copies):
                boxes = np.concatenate([boxes, jitter_boxes(gt_boxes, cfg.gt_jitter, rng)])
                y = np.concatenate([y, gt_cls])
        crops += [make_crop(test, temp, b, cfg) for b in boxes]
        labels += y.tolist()
    return np.stack(crops), np.array(labels, dtype=np.int64)


def to_input(crop: np.ndarray | torch.Tensor, input_mode: str) -> torch.Tensor:
    x = torch.as_tensor(crop).float() / 255.0
    if input_mode == "test":
        x = x[..., :1, :, :].expand_as(x)
    return (x - MEAN) / STD


class CropDataset(Dataset):
    def __init__(self, crops: np.ndarray, labels: np.ndarray, cfg: Config, augment: bool = False):
        self.crops, self.labels, self.cfg, self.augment = crops, labels, cfg, augment

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        x = to_input(self.crops[i], self.cfg.input_mode)
        if self.augment:
            # flip i rotacija za 90° ne mijenjaju tip defekta
            if torch.rand(1) < 0.5:
                x = x.flip(-1)
            x = torch.rot90(x, int(torch.randint(4, (1,))), dims=(-2, -1))
            x = x + torch.randn_like(x) * self.cfg.noise_std
        return x.contiguous(), int(self.labels[i])
