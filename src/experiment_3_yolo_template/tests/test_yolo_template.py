"""Testovi za eksperiment 3: sastavljanje kanala, imena varijanti, zaštita od prepisivanja i pretvaranje predikcija.

Ne trebaju GPU ni Ultralytics. Pokretanje (iz korijena projekta):  python -m pytest src/experiment_3_yolo_template/tests
"""
import numpy as np
import pytest

from src.experiment_3_yolo_template.yolo_baseline import check_not_overwriting, image_id_from_path, results_to_preds, tagged
from src.experiment_3_yolo_template.yolo_template import MODES, make_channels, variant_name


def _pair():
    test = np.array([[0, 255, 100], [255, 0, 50]], dtype=np.uint8)
    temp = np.array([[255, 255, 40], [0, 0, 200]], dtype=np.uint8)
    return test, temp


# ----------------------------------------------------------------------------- make_channels

def test_ttd_channels_are_test_template_diff():
    test, temp = _pair()
    out = make_channels("ttd", test, temp)
    assert out.shape == (2, 3, 3) and out.dtype == np.uint8
    np.testing.assert_array_equal(out[..., 0], test)
    np.testing.assert_array_equal(out[..., 1], temp)
    np.testing.assert_array_equal(out[..., 2], np.abs(test.astype(int) - temp.astype(int)))


def test_diff_has_no_uint8_wraparound():
    test = np.zeros((1, 1), dtype=np.uint8)
    temp = np.full((1, 1), 255, dtype=np.uint8)
    assert make_channels("ttd", test, temp)[0, 0, 2] == 255  # |0 - 255|, a ne 1 (što bi dalo uint8 oduzimanje)
    assert make_channels("ttd", temp, test)[0, 0, 2] == 255


def test_tt_repeats_test_as_third_channel():
    test, temp = _pair()
    out = make_channels("tt", test, temp)
    np.testing.assert_array_equal(out[..., 0], test)
    np.testing.assert_array_equal(out[..., 1], temp)
    np.testing.assert_array_equal(out[..., 2], test)


def test_d_is_difference_three_times():
    test, temp = _pair()
    out = make_channels("d", test, temp)
    diff = np.abs(test.astype(int) - temp.astype(int))
    for c in range(3):
        np.testing.assert_array_equal(out[..., c], diff)


def test_identical_images_give_zero_difference():
    test, _ = _pair()
    assert make_channels("ttd", test, test)[..., 2].max() == 0


def test_unknown_mode_raises():
    test, temp = _pair()
    with pytest.raises(ValueError):
        make_channels("xyz", test, temp)


def test_all_declared_modes_work():
    test, temp = _pair()
    for mode in MODES:
        assert make_channels(mode, test, temp).shape == (2, 3, 3)


# ----------------------------------------------------------------------------- imena varijanti i zaštita

def test_variant_names_with_and_without_tag():
    assert variant_name("ttd") == "yolo_template_ttd"
    assert variant_name("ttd", "960") == "yolo_template_ttd_960"
    assert tagged("yolo_baseline") == "yolo_baseline"
    assert tagged("yolo_baseline", "960") == "yolo_baseline_960"


def test_tagged_variant_differs_from_original():
    """Novi eksperiment ne smije dobiti isto ime kao postojeći, inače bi se miješali redovi u results.csv."""
    assert variant_name("ttd", "960") != variant_name("ttd")


def test_overwrite_guard(tmp_path):
    project = tmp_path / "runs"
    check_not_overwriting(project, [0, 1, 2])  # ništa ne postoji: prolazi
    weights = project / "seed1" / "weights"
    weights.mkdir(parents=True)
    (weights / "best.pt").write_bytes(b"x")
    with pytest.raises(SystemExit):
        check_not_overwriting(project, [0, 1, 2])
    check_not_overwriting(project, [0, 2])  # seed 1 nije u pitanju
    check_not_overwriting(project, [1], overwrite=True)  # izričito dozvoljeno


# ----------------------------------------------------------------------------- pretvaranje predikcija

def test_image_id_from_path():
    assert image_id_from_path("data/yolo/images/val/20085000_test.jpg") == "20085000"
    assert image_id_from_path("20085000_test.png") == "20085000"


class _Arr:
    def __init__(self, a):
        self.a = np.asarray(a)

    def cpu(self):
        return self

    def numpy(self):
        return self.a


class _Boxes:
    def __init__(self, xyxy, conf, cls):
        self.xyxy, self.conf, self.cls = _Arr(xyxy), _Arr(conf), _Arr(cls)


class _Result:
    def __init__(self, boxes):
        self.boxes = boxes


def test_results_to_preds_shifts_classes_to_one_based():
    r = _Result(_Boxes([[10.123, 20, 30, 40]], [0.87654], [0]))
    boxes, scores, cls = results_to_preds([r], ["a"])["a"]
    assert cls.tolist() == [1]  # Ultralytics klasa 0 (open) -> zajednički format 1
    assert boxes.shape == (1, 4) and scores.shape == (1,)
    assert scores[0] == pytest.approx(0.8765)


def test_results_to_preds_handles_empty_detections():
    r = _Result(_Boxes(np.zeros((0, 4)), np.zeros(0), np.zeros(0)))
    boxes, scores, cls = results_to_preds([r], ["a"])["a"]
    assert boxes.shape == (0, 4) and len(scores) == 0 and len(cls) == 0
