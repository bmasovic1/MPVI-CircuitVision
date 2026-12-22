"""Testovi za robusnost eksperimenta 4: ulaz, putanje, provjera "clean" reda, sažetak i graf (bez GPU-a i Ultralyticsa)."""
import csv

import numpy as np
import pytest

from src.experiment_4_rtdetr import robustness_exp4 as rb
from src.experiment_4_rtdetr.sensitivity import prediction_path


def test_input_array_repeats_test_image():
    test = np.random.default_rng(0).integers(0, 256, (8, 8), dtype=np.uint8)
    arr = rb.input_array(test)
    assert arr.shape == (8, 8, 3) and arr.dtype == np.uint8 and arr.flags["C_CONTIGUOUS"]
    for c in range(3):
        np.testing.assert_array_equal(arr[..., c], test)


def test_paths():
    assert str(rb.weights_path("D/runs", "rtdetr", 2)).replace("\\", "/") == "D/runs/exp4_rtdetr/seed2/weights/best.pt"
    assert rb.csv_path("out", "rtdetr", 1).name == "robustness_exp4_rtdetr_seed1.csv"
    assert str(prediction_path("D/results", "rtdetr", 0)).replace("\\", "/") == "D/results/exp4_rtdetr/seed0/predictions_test.json"


def test_reference_and_check(tmp_path, capsys):
    p = tmp_path / "results_exp4.csv"
    p.write_text("experiment,variant,seed,split,mAP50\nexp4,rtdetr,0,test,0.9618\nexp4,rtdetr,0,val,0.958\n")
    assert rb.reference_map50(p, "rtdetr", 0, "test") == pytest.approx(0.9618)
    assert rb.reference_map50(p, "rtdetr", 1, "test") is None
    assert rb.reference_map50(tmp_path / "nema.csv", "rtdetr", 0, "test") is None
    rows = [{"perturbation": "clean", "mAP50": "0.9620"}]
    assert rb.check_clean(rows, "rtdetr", 0, "test", p) == pytest.approx(0.0002)
    assert "OK" in capsys.readouterr().out
    rb.check_clean([{"perturbation": "clean", "mAP50": "0.90"}], "rtdetr", 0, "test", p)
    assert "UPOZORENJE" in capsys.readouterr().out
    assert rb.check_clean(rows, "rtdetr", 5, "test", p) is None  # nema reference: glasno upozorenje, ne tiho preskakanje
    assert "UPOZORENJE" in capsys.readouterr().out


def _fake_csv(path, clean, shift8):
    cols = ["experiment", "variant", "perturbation", "level", "mAP50", "mAP50_95", "mAP33", "f1", "delta_mAP50"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for name, lv, v in [("clean", 0, clean), ("noise", 5, clean - 0.01), ("shift", 8, shift8)]:
            w.writerow(dict(experiment="exp4", variant="rtdetr", perturbation=name, level=lv, mAP50=v, mAP50_95=0.7,
                            mAP33=0.97, f1=0.94, delta_mAP50=round(v - clean, 4)))


def test_summary_and_plot_with_baseline(tmp_path):
    for s, (c, sh) in enumerate([(0.96, 0.95), (0.97, 0.96), (0.98, 0.97)]):
        _fake_csv(tmp_path / f"robustness_exp4_rtdetr_seed{s}.csv", c, sh)
    a = type("A", (), {"variants": ["rtdetr"], "out": str(tmp_path)})()
    rb.summary(a)
    summ = tmp_path / "robustness_exp4_summary.csv"
    assert summ.exists() and (tmp_path / "robustness_exp4_summary.md").exists() and (tmp_path / "robustness_exp4.png").exists()
    agg = rb.load_summary(summ)
    m, sd, n = agg[("rtdetr", "clean", 0.0)]["mAP50"]
    assert m == pytest.approx(0.97) and sd == pytest.approx(0.01) and n == 3
    # graf s baselineom iz drugog summary CSV-a (isti oblik kao Berinov robustness_exp3_summary.csv)
    base = tmp_path / "base.csv"
    base.write_text("variant,perturbation,level,n_seeds,mAP50_mean,mAP50_std,mAP50_95_mean,mAP50_95_std,f1_mean,f1_std,"
                    "delta_mAP50_mean,delta_mAP50_std\nyolo_baseline,clean,0,3,0.9618,0.0039,0.7,0.0,0.93,0.0,0.0,0.0\n"
                    "yolo_baseline,noise,10,3,0.9179,0.0088,0.7,0.0,0.93,0.0,-0.04,0.0\n")
    b = type("A", (), {"summary_csv": str(summ), "baseline_summary": str(base), "variants": ["rtdetr"],
                       "out": str(tmp_path / "f" / "g.png")})()
    rb.plot_from_summary(b)
    assert (tmp_path / "f" / "g.png").exists()


def test_template_input_matches_exp3_and_paths():
    from src.experiment_3_yolo_template import robustness_exp3 as rb3

    rng = np.random.default_rng(1)
    test = rng.integers(0, 256, (8, 8), dtype=np.uint8)
    temp = rng.integers(0, 256, (8, 8), dtype=np.uint8)
    for short in ("ttd", "tt"):
        np.testing.assert_array_equal(rb.input_array(test, temp, rb.MODES[short]), rb3.input_array(short, test, temp))
    np.testing.assert_array_equal(rb.input_array(test), rb3.input_array(None, test, temp))  # bez templatea nepromijenjeno
    assert str(rb.weights_path("D/runs", "ttd", 1)).replace("\\", "/") == "D/runs/exp4_rtdetr_template_ttd/seed1/weights/best.pt"
    assert rb.csv_path("out", "tt", 0).name == "robustness_exp4_rtdetr_template_tt_seed0.csv"
