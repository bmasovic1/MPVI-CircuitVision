"""Testovi za grafikone poređenja (src/evaluation/compare.py) i graf robustnosti (robustness_exp3.py)."""
import pytest

pytest.importorskip("matplotlib")

from src.evaluation.compare import filter_experiment, plot_comparison
from src.experiment_3_yolo_template import robustness_exp3 as rb


def _rows(with_time=True):
    rows = []
    for variant, base in [("yolo_baseline", 0.96), ("yolo_template_tt", 0.985)]:
        for seed in range(3):
            v = base - 0.002 * seed
            rows.append({"experiment": "exp3", "variant": variant, "seed": str(seed), "split": "test", "mAP50": v,
                         "mAP50_95": v - 0.23, "mAP33": v, "precision": v, "recall": v - 0.02, "f1": v - 0.01,
                         "ms_per_image": (8.0 + seed) if with_time else None, "hardware": "Tesla T4"})
    return rows


def test_comparison_writes_all_four_plots(tmp_path):
    plot_comparison(_rows(), "test", tmp_path)
    for name in ["map", "metrics", "seeds", "speed"]:
        assert (tmp_path / f"comparison_{name}_test.png").stat().st_size > 2000


def test_comparison_without_timing_skips_only_speed_plot(tmp_path):
    plot_comparison(_rows(with_time=False), "test", tmp_path)
    assert (tmp_path / "comparison_map_test.png").exists()
    assert not (tmp_path / "comparison_speed_test.png").exists()


def test_comparison_with_no_rows_for_split_writes_nothing(tmp_path):
    plot_comparison(_rows(), "val", tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_load_summary_and_plot(tmp_path):
    header = "variant,perturbation,level,n_seeds,mAP50_mean,mAP50_std,mAP50_95_mean,mAP50_95_std,f1_mean,f1_std,delta_mAP50_mean,delta_mAP50_std"
    lines = [header, "yolo_baseline,clean,0,3,0.96,0.004,0.74,0.017,0.93,0.004,0.0,0.0",
             "yolo_baseline,shift,4,3,0.96,0.003,0.74,0.017,0.93,0.004,0.0,0.0",
             "yolo_template_tt,clean,0,3,0.986,0.001,0.75,0.018,0.97,0.002,0.0,0.0",
             "yolo_template_tt,shift,4,3,0.943,0.005,0.7,0.02,0.9,0.004,-0.04,0.005"]
    p = tmp_path / "summary.csv"
    p.write_text("\n".join(lines) + "\n")
    agg = rb.load_summary(p)
    assert agg[("yolo_template_tt", "shift", 4.0)]["mAP50"] == (0.943, 0.005, 3)
    out = tmp_path / "f" / "r.png"
    out.parent.mkdir()
    rb._plot(agg, ["yolo_baseline", "yolo_template_tt"], out)
    assert out.stat().st_size > 2000


def test_filter_experiment_keeps_only_that_experiment():
    rows = _rows() + [dict(r, experiment="exp1") for r in _rows()]
    assert {r["experiment"] for r in filter_experiment(rows, "exp3")} == {"exp3"}
    assert len(filter_experiment(rows, "exp3")) == len(_rows())
    assert filter_experiment(rows, "exp9") == []
