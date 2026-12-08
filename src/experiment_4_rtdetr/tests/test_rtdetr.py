"""Testovi za eksperiment 4: pretvaranje predikcija, imena varijanti, zaštita od prepisivanja i popis slika.

Ne trebaju GPU ni Ultralytics. Pokretanje (iz korijena projekta):  python -m pytest src/experiment_4_rtdetr/tests
"""
import numpy as np
import pytest

from src.evaluation.metrics import prediction_errors
from src.experiment_4_rtdetr.rtdetr import (_split_paths, check_not_overwriting, image_id_from_path, results_to_preds,
                                            tagged)


class _T:  # lažni torch tenzor
    def __init__(self, a):
        self.a = np.array(a)

    def cpu(self):
        return self

    def numpy(self):
        return self.a


class _Boxes:
    def __init__(self, xyxy, conf, cls):
        self.xyxy, self.conf, self.cls = _T(xyxy), _T(conf), _T(cls)


class _Result:
    def __init__(self, xyxy, conf, cls):
        self.boxes = _Boxes(xyxy, conf, cls)


def test_image_id_strips_test_suffix():
    assert image_id_from_path("data/yolo/images/val/20085000_test.jpg") == "20085000"


def test_class_offset_is_plus_one():
    b, s, c = results_to_preds([_Result([[10, 10, 40, 40]], [0.9], [0])], ["a"])["a"]
    assert c.tolist() == [1] and s.tolist() == [0.9] and b.tolist() == [[10.0, 10.0, 40.0, 40.0]]


def test_boxes_are_clipped_to_image():
    b, _, _ = results_to_preds([_Result([[-5, 600, 20, 700]], [0.5], [2])], ["a"])["a"]
    assert b.tolist() == [[0.0, 600.0, 20.0, 640.0]]


def test_degenerate_boxes_are_dropped_and_output_is_valid():
    res = _Result([[10, 10, 40, 40], [100, 100, 100.2, 130], [700, 10, 720, 40]], [0.9, 0.5, 0.4], [0, 1, 2])
    preds = results_to_preds([res], ["a"])
    assert len(preds["a"][0]) == 1  # druga (širina 0.2) i treća (potpuno izvan slike -> širina 0) izbačene
    assert prediction_errors(preds) == []


def test_image_without_detections_gives_empty_arrays():
    preds = results_to_preds([_Result(np.zeros((0, 4)), [], [])], ["a"])
    assert preds["a"][0].shape == (0, 4) and len(preds["a"][1]) == 0 and len(preds["a"][2]) == 0
    assert prediction_errors(preds) == []


def test_tagged():
    assert tagged("rtdetr") == "rtdetr" and tagged("rtdetr", "960") == "rtdetr_960"


def test_check_not_overwriting(tmp_path):
    check_not_overwriting(tmp_path, [0])  # nema težina -> u redu
    w = tmp_path / "seed0" / "weights"
    w.mkdir(parents=True)
    (w / "best.pt").write_bytes(b"x")
    with pytest.raises(SystemExit):
        check_not_overwriting(tmp_path, [0])
    check_not_overwriting(tmp_path, [0], overwrite=True)


def test_split_paths_sorted(tmp_path):
    d = tmp_path / "images" / "val"
    d.mkdir(parents=True)
    for n in ["20085002_test.jpg", "20085000_test.jpg", "20085001_test.jpg"]:
        (d / n).write_bytes(b"x")
    assert [p.name for p in _split_paths("val", tmp_path)] == ["20085000_test.jpg", "20085001_test.jpg", "20085002_test.jpg"]


def test_split_paths_missing_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        _split_paths("val", tmp_path)
