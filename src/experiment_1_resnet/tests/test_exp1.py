from dataclasses import replace

import cv2
import numpy as np
import pandas as pd
import pytest

from src.evaluation.compare import append_result, read_results
from src.evaluation.metrics import get_split_items, iou_matrix, prediction_errors
from src.experiment_1_resnet.config import IGNORE, Config
from src.experiment_1_resnet.dataset import CropDataset, label_boxes
from src.experiment_1_resnet.experiment import Paths, remove_row, write_docs
from src.experiment_1_resnet.model import build_model
from src.experiment_1_resnet.opencv_pipeline import add_merged_boxes, align_template, binarize, extract_candidates, make_crop
from src.experiment_1_resnet.predict import Detector, nms
from src.experiment_1_resnet.train import train_model, train_or_load

CFG = Config(pretrained=False, workers=0, crop_size=64)
DEFECT = np.array([355, 355, 385, 385], float)


def synthetic_pair():
    temp = np.full((640, 640), 255, np.uint8)
    for x in range(40, 600, 90):
        cv2.rectangle(temp, (x, 40 + x % 130), (x + 25, 500), 0, -1)
    test = temp.copy()
    cv2.rectangle(test, (360, 360), (379, 379), 0, -1)
    return test, temp


def test_candidate_found():
    boxes = extract_candidates(*synthetic_pair(), CFG)
    assert iou_matrix(DEFECT[None], boxes).max() > 0.5


def test_identical_images_have_no_candidates():
    _, temp = synthetic_pair()
    assert extract_candidates(temp, temp, CFG).shape == (0, 4)


def test_alignment_fixes_shift():
    _, temp = synthetic_pair()
    shifted = np.roll(temp, (2, 3), axis=(0, 1))
    aligned, shift = align_template(shifted, temp, CFG)
    assert shift == (3, 2)
    assert len(extract_candidates(shifted, aligned, CFG)) == 0


def test_binarize_removes_brightness_change():
    test, _ = synthetic_pair()
    darker = (test * 0.6).astype(np.uint8)
    assert np.array_equal(binarize(darker, CFG), test)


def test_merged_boxes():
    boxes = np.array([[0, 0, 20, 20], [15, 0, 35, 20], [100, 100, 120, 120]], float)
    assert add_merged_boxes(boxes).tolist() == boxes.tolist() + [[0, 0, 35, 20]]


def test_labels():
    boxes = np.array([[355, 355, 385, 385], [368, 355, 398, 385], [0, 0, 30, 30]], float)
    labels = label_boxes(boxes, DEFECT[None], np.array([5]), CFG)
    assert labels.tolist() == [5, IGNORE, 0]


def test_crop_and_dataset():
    test, temp = synthetic_pair()
    crop = make_crop(test, temp, np.array([0, 0, 20, 20], float), CFG)
    assert crop.shape == (3, 64, 64) and crop.dtype == np.uint8
    for mode in ("template", "test"):
        x, y = CropDataset(crop[None], np.array([1]), replace(CFG, input_mode=mode))[0]
        assert x.shape == (3, 64, 64) and y == 1


def test_nms():
    boxes = np.array([[0, 0, 10, 10], [1, 0, 11, 10], [50, 50, 60, 60]], float)
    assert nms(boxes, np.array([0.8, 0.9, 0.5]), 0.5).tolist() == [1, 2]


def test_train_and_predict(tmp_path):
    test, temp = synthetic_pair()
    good = make_crop(temp, temp, DEFECT, CFG)
    bad = make_crop(test, temp, DEFECT, CFG)
    data = np.stack([good, bad] * 8), np.array([0, 5] * 8)
    cfg = replace(CFG, epochs=4, batch_size=8, lr=1e-3, runs_dir=str(tmp_path))
    model, history = train_model(data, data, cfg, verbose=False)
    assert history[-1]["train_loss"] < history[0]["train_loss"]
    boxes, scores, cls = Detector(model, replace(cfg, min_score=0.0)).predict(test, temp)
    assert len(boxes) >= 1
    assert prediction_errors({"x": (boxes, scores, cls)}) == []


def test_model_output():
    import torch

    assert build_model(pretrained=False)(torch.zeros(2, 3, 64, 64)).shape == (2, 7)


@pytest.mark.skipif(not (__import__("pathlib").Path(CFG.data_root) / "PCBData").exists(),
                    reason="DeepPCB nije preuzet")
def test_data_complete_and_no_group_leak():
    splits = {s: get_split_items(s, CFG.data_root) for s in ("train", "val", "test")}
    assert [len(v) for v in splits.values()] == [752, 248, 500]
    assert not {i["group"] for i in splits["train"]} & {i["group"] for i in splits["val"]}
    assert all(i[k].exists() for v in splits.values() for i in v for k in ("test", "temp", "ann"))


def test_rows_are_replaced_not_duplicated(tmp_path):
    path = tmp_path / "results.csv"
    for experiment, seed in (("exp3", 0), ("exp1", 0), ("exp1", 1)):
        append_result({"experiment": experiment, "variant": "resnet18_template", "seed": seed, "split": "val"}, path)
    remove_row(path, "resnet18_template", 0, "val")
    assert [(r["experiment"], r["seed"]) for r in read_results(path)] == [("exp3", "0"), ("exp1", "1")]


def test_write_docs_is_repeatable(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "README.md").write_text("- [ ] Eksperiment 1: OpenCV + ResNet-18\n\n## Evaluacija modela\n")
    (tmp_path / "docs" / "EXPERIMENTS.md").write_text("| # | x |\n|---|---|\n| 6 | staro |\n")
    (tmp_path / "docs" / "POKRETANJE.md").write_text("[dopuniti link na Drive za eksperiment 1]\n")
    paths = Paths(tmp_path / "results", tmp_path / "drive")
    for variant in ("resnet18_template", "resnet18_test"):
        append_result({"experiment": "exp1", "variant": variant, "seed": 0, "split": "test",
                       "mAP50": 0.9, "mAP50_95": 0.6, "recall": 0.9, "f1": 0.9}, paths.csv)
    recall = pd.DataFrame({"recall@0.5": [0.97]})
    for _ in range(2):
        write_docs(tmp_path, paths, "test", "http://drive", recall, "14.12.2026.")
    journal = (tmp_path / "docs" / "EXPERIMENTS.md").read_text(encoding="utf-8")
    assert journal.count("| exp1 / `") == 2 and journal.count("## Eksperiment 1: detalji") == 1
    assert "| 7 |" in journal and "| 8 |" in journal and "| 6 | staro |" in journal
    readme = (tmp_path / "README.md").read_text(encoding="utf-8")
    assert readme.count("## Rezultati eksperimenta 1") == 1 and "- [x] Eksperiment 1" in readme
    assert (tmp_path / "docs" / "POKRETANJE.md").read_text(encoding="utf-8") == "http://drive\n"


def test_saved_model_is_reused_only_with_same_config(tmp_path):
    test, temp = synthetic_pair()
    data = np.stack([make_crop(test, temp, DEFECT, CFG)] * 8), np.array([5] * 8)
    cfg = replace(CFG, epochs=1, batch_size=8, runs_dir=str(tmp_path))
    _, first = train_or_load(data, data, cfg, verbose=False)
    _, second = train_or_load(data, data, cfg, verbose=False)
    assert second == first
    with pytest.raises(ValueError):
        train_or_load(data, data, replace(cfg, epochs=2), verbose=False)
