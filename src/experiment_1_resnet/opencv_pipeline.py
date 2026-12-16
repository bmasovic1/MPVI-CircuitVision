"""OpenCV obrada: učitavanje, poravnanje templatea, razlika slika, kandidati i isječci."""
from pathlib import Path

import cv2
import numpy as np

from src.experiment_1_resnet.config import Config


def load_gray(path: str | Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"slika se ne može pročitati: {path}")
    return img


def binarize(img: np.ndarray, cfg: Config) -> np.ndarray:
    """Otsu prag uklanja razlike u svjetlini i kontrastu; gotovo jednolične slike ostaju iste."""
    if int(img.max()) - int(img.min()) < cfg.min_contrast:
        return img
    return cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]


def align_template(test: np.ndarray, temp: np.ndarray, cfg: Config) -> tuple[np.ndarray, tuple[int, int]]:
    """Fazna korelacija; pomak se prihvata samo ako dovoljno smanji razliku slika."""
    (dx, dy), _ = cv2.phaseCorrelate(temp.astype(np.float32), test.astype(np.float32))
    dx, dy = int(round(dx)), int(round(dy))
    if (dx, dy) == (0, 0) or max(abs(dx), abs(dy)) > cfg.max_shift:
        return temp, (0, 0)
    matrix = np.float32([[1, 0, dx], [0, 1, dy]])
    moved = cv2.warpAffine(temp, matrix, temp.shape[::-1], flags=cv2.INTER_NEAREST,
                           borderMode=cv2.BORDER_REPLICATE)
    before = np.count_nonzero(cv2.absdiff(test, temp) > cfg.diff_threshold)
    after = np.count_nonzero(cv2.absdiff(test, moved) > cfg.diff_threshold)
    if after < (1 - cfg.align_min_gain) * before:
        return moved, (dx, dy)
    return temp, (0, 0)


def difference_mask(test: np.ndarray, temp: np.ndarray, cfg: Config) -> np.ndarray:
    mask = (cv2.absdiff(test, temp) > cfg.diff_threshold).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((cfg.open_kernel,) * 2, np.uint8))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((cfg.close_kernel,) * 2, np.uint8))


def extract_candidates(test: np.ndarray, temp: np.ndarray, cfg: Config) -> np.ndarray:
    """Boxovi (N, 4) x1, y1, x2, y2 povezanih komponenti maske razlike."""
    _, _, stats, _ = cv2.connectedComponentsWithStats(difference_mask(test, temp, cfg), connectivity=8)
    stats = stats[1:]
    stats = stats[(stats[:, cv2.CC_STAT_AREA] >= cfg.min_area) & (stats[:, cv2.CC_STAT_AREA] <= cfg.max_area)]
    x, y, w, h = stats[:, 0], stats[:, 1], stats[:, 2], stats[:, 3]
    pad, (height, width) = cfg.box_padding, test.shape
    return np.stack([np.maximum(x - pad, 0), np.maximum(y - pad, 0),
                     np.minimum(x + w + pad, width), np.minimum(y + h + pad, height)], axis=1).astype(float)


def add_merged_boxes(boxes: np.ndarray) -> np.ndarray:
    """Dodaje uniju preklopljenih boxova (isprekidan defekt daje više sitnih komponenti)."""
    groups = [list(b) for b in boxes]
    i = 0
    while i < len(groups):
        a = groups[i]
        for j in range(i + 1, len(groups)):
            b = groups[j]
            if a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]:
                groups[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                del groups[j]
                break
        else:
            i += 1
    original = {tuple(b) for b in boxes}
    new = [g for g in groups if tuple(g) not in original]
    return np.concatenate([boxes, np.array(new, float).reshape(-1, 4)])


def make_crop(test: np.ndarray, temp: np.ndarray, box: np.ndarray, cfg: Config) -> np.ndarray:
    """Kvadratni isječak (3, S, S): test, template i apsolutna razlika."""
    x1, y1, x2, y2 = box
    side = int(round(max(max(x2 - x1, y2 - y1) * cfg.context, cfg.min_side)))
    left, top = int(round((x1 + x2) / 2 - side / 2)), int(round((y1 + y2) / 2 - side / 2))
    pad = side
    channels = []
    for img in (test, temp):
        padded = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        patch = padded[top + pad: top + pad + side, left + pad: left + pad + side]
        channels.append(cv2.resize(patch, (cfg.crop_size, cfg.crop_size), interpolation=cv2.INTER_LINEAR))
    channels.append(cv2.absdiff(channels[0], channels[1]))
    return np.stack(channels)


def preprocess(test: np.ndarray, temp: np.ndarray, cfg: Config) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vraća (test, template, boxovi kandidata) nakon binarizacije i poravnanja."""
    if cfg.binarize:
        test, temp = binarize(test, cfg), binarize(temp, cfg)
    if cfg.align:
        temp, _ = align_template(test, temp, cfg)
    boxes = extract_candidates(test, temp, cfg)
    return test, temp, add_merged_boxes(boxes) if cfg.merge_boxes else boxes
