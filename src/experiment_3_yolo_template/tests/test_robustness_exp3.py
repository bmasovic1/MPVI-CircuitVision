"""Testovi za robusnost, sažetak preko seedova, izuzimanje slika i analizu osjetljivosti (bez GPU-a i Ultralyticsa)."""
import argparse
import csv

import numpy as np
import pytest
from PIL import Image

from src.evaluation.metrics import drop_images
from src.experiment_3_yolo_template import robustness_exp3 as rb
from src.experiment_3_yolo_template.sensitivity import compare_full_vs_excluded
from src.experiment_3_yolo_template.yolo_template import make_channels


def _pair():
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, (8, 8), dtype=np.uint8), rng.integers(0, 256, (8, 8), dtype=np.uint8)


# ----------------------------------------------------------------------------- redoslijed kanala

@pytest.mark.parametrize("mode", ["ttd", "tt", "d"])
def test_input_array_equals_what_cv2_reads_from_training_png(mode, tmp_path):
    """Trening: PIL piše RGB PNG, cv2 ga čita kao BGR. Robusnost mora modelu dati isti niz."""
    test, temp = _pair()
    path = tmp_path / "x.png"
    Image.fromarray(make_channels(mode, test, temp), "RGB").save(path)
    cv2_like = np.array(Image.open(path).convert("RGB"))[..., ::-1]  # RGB -> BGR kao cv2.imread
    np.testing.assert_array_equal(rb.input_array(mode, test, temp), cv2_like)


def test_ttd_array_is_reversed_so_model_sees_test_template_diff():
    test, temp = _pair()
    arr = rb.input_array("ttd", test, temp)
    np.testing.assert_array_equal(arr[..., 2], test)  # Ultralytics okreće BGR u RGB: R = test
    np.testing.assert_array_equal(arr[..., 1], temp)
    np.testing.assert_array_equal(arr[..., 0], np.abs(test.astype(int) - temp.astype(int)))


def test_baseline_input_repeats_test_image():
    test, temp = _pair()
    arr = rb.input_array(None, test, temp)
    assert arr.shape == (8, 8, 3) and arr.flags["C_CONTIGUOUS"]
    for c in range(3):
        np.testing.assert_array_equal(arr[..., c], test)


# ----------------------------------------------------------------------------- putanje i referenca

def test_paths(tmp_path):
    assert str(rb.weights_path("D/runs", "tt", 2)).replace("\\", "/") == "D/runs/exp3_yolo_template_tt/seed2/weights/best.pt"
    assert rb.csv_path("out", "baseline", 1).name == "robustness_exp3_yolo_baseline_seed1.csv"


def test_reference_map50_and_check(tmp_path, capsys):
    p = tmp_path / "results.csv"
    p.write_text("experiment,variant,seed,split,mAP50\nexp3,yolo_template_tt,1,test,0.9852\nexp3,yolo_template_tt,1,val,0.9732\n")
    assert rb.reference_map50(p, "yolo_template_tt", 1, "test") == pytest.approx(0.9852)
    assert rb.reference_map50(p, "yolo_template_tt", 2, "test") is None
    assert rb.reference_map50(tmp_path / "nema.csv", "x", 0, "test") is None
    ok = [{"perturbation": "clean", "mAP50": "0.9850"}]
    assert abs(rb.check_clean(ok, "yolo_template_tt", 1, "test", p)) < rb.CHECK_TOLERANCE
    bad = [{"perturbation": "clean", "mAP50": "0.7000"}]
    assert abs(rb.check_clean(bad, "yolo_template_tt", 1, "test", p)) > rb.CHECK_TOLERANCE
    assert "UPOZORENJE" in capsys.readouterr().out


# ----------------------------------------------------------------------------- sažetak preko seedova

def _fake_rows(variant, seed, base):
    rows = [{"variant": variant, "perturbation": "clean", "level": "0", "mAP50": base, "mAP50_95": base - 0.2, "f1": base,
             "delta_mAP50": 0.0}]
    for kind, p in rb.PERTURBATIONS.items():
        for lv in p["levels"]:
            rows.append({"variant": variant, "perturbation": kind, "level": lv, "mAP50": base - 0.1, "mAP50_95": base - 0.3,
                         "f1": base - 0.1, "delta_mAP50": -0.1})
    return rows


def test_aggregate_mean_and_sample_std():
    rows = _fake_rows("v", 0, 0.9) + _fake_rows("v", 1, 0.8) + _fake_rows("v", 2, 1.0)
    agg = rb.aggregate(rows)
    mean, std, n = agg[("v", "clean", 0.0)]["mAP50"]
    assert mean == pytest.approx(0.9) and std == pytest.approx(0.1) and n == 3  # ddof=1


def test_aggregate_single_seed_has_zero_std():
    agg = rb.aggregate(_fake_rows("v", 0, 0.9))
    assert agg[("v", "shift", 4.0)]["mAP50"][1] == 0.0


def test_summary_writes_table_csv_and_plot(tmp_path):
    for short, base in [("baseline", 0.96), ("tt", 0.98)]:
        for seed in range(2):
            rows = _fake_rows(rb.VARIANTS[short][0], seed, base - 0.01 * seed)
            with open(rb.csv_path(tmp_path, short, seed), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["variant", "perturbation", "level", "mAP50", "mAP50_95", "f1", "delta_mAP50"])
                w.writeheader()
                w.writerows(rows)
    rb.summary(argparse.Namespace(variants=["baseline", "tt"], out=str(tmp_path)))
    md = (tmp_path / "robustness_exp3_summary.md").read_text(encoding="utf-8")
    assert "yolo_baseline" in md and "yolo_template_tt" in md and "shift" in md and "±" in md
    assert (tmp_path / "robustness_exp3.png").stat().st_size > 1000
    assert len(list(csv.reader(open(tmp_path / "robustness_exp3_summary.csv")))) > 10


# ----------------------------------------------------------------------------- izuzimanje slike i osjetljivost

def _data():
    box = np.array([[10.0, 10, 50, 50]])
    gts = {"A": (box, np.array([1])), "B": (box, np.array([2])), "44000020": (box, np.array([3]))}
    preds = {"A": (box, np.array([0.9]), np.array([1])), "B": (box, np.array([0.9]), np.array([2])),
             "44000020": (box, np.array([0.9]), np.array([6]))}  # pogrešna klasa samo na izuzetoj slici
    return gts, preds


def test_drop_images_removes_from_both():
    gts, preds = _data()
    g, p = drop_images(gts, preds, ["44000020"])
    assert set(g) == {"A", "B"} and set(p) == {"A", "B"} and "44000020" in gts  # original nije izmijenjen


def test_sensitivity_excluded_image_changes_result_in_the_expected_direction():
    gts, preds = _data()
    full, part = compare_full_vs_excluded(gts, preds)
    assert part["mAP50"] == pytest.approx(1.0)
    assert full["mAP50"] < part["mAP50"]


def test_sensitivity_without_effect_when_image_is_perfect():
    gts, preds = _data()
    preds["44000020"] = (gts["44000020"][0], np.array([0.9]), np.array([3]))
    full, part = compare_full_vs_excluded(gts, preds)
    assert full["mAP50"] == pytest.approx(part["mAP50"])


def test_skipped_model_still_gets_clean_check(tmp_path, capsys):
    """Nastavak prekinute sesije: gotov model se preskače, ali se njegov "clean" red ipak provjerava."""
    with open(rb.csv_path(tmp_path, "tt", 1), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["variant", "perturbation", "level", "mAP50"])
        w.writeheader()
        w.writerow({"variant": "yolo_template_tt", "perturbation": "clean", "level": 0, "mAP50": 0.5})
    ref = tmp_path / "results.csv"
    ref.write_text("experiment,variant,seed,split,mAP50\nexp3,yolo_template_tt,1,test,0.9852\n")
    rb.run(argparse.Namespace(variants=["tt"], seeds=[1], out=str(tmp_path), force=False, split="test",
                              results_csv=str(ref), limit=None, runs_dir="nema", device=None))
    out = capsys.readouterr().out
    assert "preskačem" in out and "UPOZORENJE" in out
