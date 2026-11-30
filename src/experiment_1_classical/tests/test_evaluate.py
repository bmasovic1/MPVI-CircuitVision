"""Testovi evaluacije Eksperimenta 1 (lažni dataset u kojem je GT box tačno box kandidata, bez pravog dataseta)."""
import csv
import json
from dataclasses import replace

import numpy as np
import pytest

from src.evaluation.compare import COLUMNS, aggregate, read_results
from src.evaluation.robustness import PERTURBATIONS
from src.experiment_1_classical import detector as det
from src.experiment_1_classical import evaluate as ev
from src.experiment_1_classical import train as tr
from src.experiment_1_classical.config import ExperimentConfig, SplitConfig

from .synthetic import make_dataset

TRAINVAL = {"group00041": 3, "group13000": 3, "group20085": 3, "group44000": 3, "group50600": 3}
TEST = {"group12100": 2}
FAST = {"random_forest": {"n_estimators": 10, "n_jobs": 1}}


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    return make_dataset(tmp_path_factory.mktemp("DeepPCB"), TRAINVAL, TEST, gt=(290, 290, 340, 340, 5), spurious=True)


@pytest.fixture(scope="module")
def trained(root, tmp_path_factory):
    """Folder s rezultatima u kojem su istrenirana dva RF modela (seed 0 i 1)."""
    res = tmp_path_factory.mktemp("res")
    cfg_path = res / "cfg.json"
    ExperimentConfig.from_dict(FAST).save(cfg_path)
    assert tr.main(["--model", "rf", "--config", str(cfg_path), "--root", str(root), "--results-root", str(res),
                    "--seeds", "0", "1"]) == 0
    return res


@pytest.fixture()
def base(root, trained, tmp_path):
    """Svaki test dobija svoj folder s rezultatima (kopija modela), da se predikcije i CSV ne miješaju među testovima."""
    import shutil
    res = tmp_path / "res"
    shutil.copytree(trained, res)
    return ExperimentConfig.from_dict({**FAST, "data_root": str(root), "results_root": str(res)})


def _row(variant="rf", seed=0, split="val", map50=0.5, experiment="exp1"):
    r = {c: "" for c in COLUMNS}
    r.update(experiment=experiment, variant=variant, seed=seed, split=split, mAP50=map50)
    return r


def _read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ----------------------------------------------------------------------------- results.csv

def test_upsert_creates_file_with_header_and_parent_dirs(tmp_path):
    p = ev.upsert_result(_row(), tmp_path / "a" / "b" / "results.csv")
    rows = _read(p)
    assert len(rows) == 1 and list(rows[0]) == COLUMNS and rows[0]["variant"] == "rf"
    assert [f.name for f in p.parent.iterdir()] == ["results.csv"]  # nema zaostalih privremenih fajlova


def test_upsert_replaces_same_key_and_keeps_other_rows_untouched(tmp_path):
    p = tmp_path / "results.csv"
    ev.upsert_result(_row(experiment="exp3", variant="yolo", map50=0.9), p)  # red kolege
    ev.upsert_result(_row(seed=0, map50=0.5), p)
    ev.upsert_result(_row(seed=1, map50=0.6), p)
    ev.upsert_result(_row(seed=0, map50=0.7), p)  # ponovljeno mjerenje zamjenjuje stari red
    rows = _read(p)
    assert len(rows) == 3
    exp1 = {int(r["seed"]): float(r["mAP50"]) for r in rows if r["experiment"] == "exp1"}
    assert exp1 == {0: 0.7, 1: 0.6}
    assert [r for r in rows if r["experiment"] == "exp3"][0]["mAP50"] == "0.9"


def test_upsert_distinguishes_split_and_variant(tmp_path):
    p = tmp_path / "results.csv"
    for variant, split in [("rf", "val"), ("rf", "test"), ("svm", "val")]:
        ev.upsert_result(_row(variant=variant, split=split), p)
    assert len(_read(p)) == 3


def test_upsert_rejects_foreign_header_and_leaves_file_intact(tmp_path):
    p = tmp_path / "results.csv"
    p.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="zaglavlja"):
        ev.upsert_result(_row(), p)
    assert p.read_text(encoding="utf-8") == "a,b\n1,2\n"
    assert [f.name for f in tmp_path.iterdir()] == ["results.csv"]


def test_upsert_output_is_readable_by_shared_compare_module(tmp_path):
    p = tmp_path / "results.csv"
    for seed, m in [(0, 0.5), (1, 0.7)]:
        ev.upsert_result({**_row(seed=seed, map50=m), "f1": 0.4, "precision": 0.4, "recall": 0.4, "mAP50_95": 0.3,
                          "mAP33": 0.6}, p)
    (entry,) = aggregate(read_results(p), "val")
    assert entry["n"] == 2 and entry["mAP50"][0] == pytest.approx(0.6)


# ----------------------------------------------------------------------------- vrijeme inferencije

def test_time_detector_follows_protocol_and_validates(base):
    (_, d), = det.load_detectors(base, "rf", [0])
    t = ev.time_detector(d, "val", warmup=2, runs=5)
    assert t["runs"] == 5 and t["warmup"] == 2 and t["ms_mean"] > 0 and t["hardware"]
    with pytest.raises(ValueError):
        ev.time_detector(d, "val", runs=0)
    with pytest.raises(ValueError):
        ev.time_detector(d, "val", n_images=0)


# ----------------------------------------------------------------------------- evaluacija jednog modela

def test_evaluate_detector_scores_file_and_writes_metrics(base):
    (seed, d), = det.load_detectors(base, "rf", [1])
    out = ev.evaluate_detector(d, "rf", seed, "val", timing=False)
    assert out["res"]["mAP50"] == pytest.approx(1.0)
    assert out["pred_path"].name == "predictions_val_seed1.json" and out["pred_path"].is_file()
    assert out["metrics_path"].name == "metrics_val_seed1.json"
    saved = json.loads(out["metrics_path"].read_text(encoding="utf-8"))
    assert saved["result"]["mAP50"] == pytest.approx(1.0) and saved["timing"] is None and saved["limit"] is None
    row = out["row"]
    assert (row["experiment"], row["variant"], row["seed"], row["split"]) == ("exp1", "rf", 1, "val")
    assert row["ms_per_image"] == "" and row["hardware"]  # bez mjerenja vremena nema ni vrijednosti


def test_evaluate_detector_measures_time_when_requested(base):
    (seed, d), = det.load_detectors(base, "rf", [0])
    out = ev.evaluate_detector(d, "rf", seed, "val", timing=True, timing_runs=3)
    assert out["row"]["ms_per_image"] > 0 and out["timing"]["runs"] == 3


def test_evaluate_detector_limit_restricts_ground_truth_to_evaluated_images(base):
    (seed, d), = det.load_detectors(base, "rf", [0])
    out = ev.evaluate_detector(d, "rf", seed, "val", timing=False, limit=1)
    assert len(out["preds"]) == 1 and set(out["gts"]) == set(out["preds"])
    assert out["res"]["mAP50"] == pytest.approx(1.0)  # bez ograničenja GT-a ostale slike bi se računale kao promašaji


def test_evaluate_detector_localization_only_is_class_agnostic(base):
    (seed, d), = det.load_detectors(base, "localization_only")
    out = ev.evaluate_detector(d, "localization_only", seed, "val", timing=False)
    assert seed is None and "lokalizacija" in out["res"]["mode"]
    assert out["res"]["iou50"]["recall"] == pytest.approx(1.0)
    assert out["row"]["seed"] == ev.LOCALIZATION_SEED
    assert out["pred_path"].name == "predictions_val.json"


# ----------------------------------------------------------------------------- run()

def test_run_writes_one_row_per_seed_and_rerun_does_not_duplicate(base):
    csv_path = ev.Path(base.results_root) / "results.csv"
    ev.upsert_result(_row(experiment="exp3", variant="yolo"), csv_path)
    for _ in range(2):  # ponovno pokretanje
        outs = ev.run(base, "rf", "val", seeds=[0, 1], timing=False)
    assert len(outs) == 2
    rows = _read(csv_path)
    exp1 = [r for r in rows if r["experiment"] == "exp1"]
    assert sorted(int(r["seed"]) for r in exp1) == [0, 1] and len(rows) == 3
    assert all(float(r["mAP50"]) == pytest.approx(1.0) for r in exp1)


def test_run_prints_mean_and_std_over_seeds(base, capsys):
    ev.run(base, "rf", "val", seeds=[0, 1], timing=False)
    out = capsys.readouterr().out
    assert "prosjek ± std preko 2 seedova" in out and "mAP50" in out


def test_run_with_limit_leaves_results_csv_untouched(base, capsys):
    ev.run(base, "rf", "val", seeds=[0], timing=False, limit=1, robustness=True)
    assert not (ev.Path(base.results_root) / "results.csv").exists()
    assert not (ev.Path(base.results_root) / "robustness_exp1_rf.csv").exists()
    assert "results.csv se NE mijenja" in capsys.readouterr().out


def test_run_custom_results_csv_and_split_test(base):
    custom = ev.Path(base.results_root) / "moj" / "r.csv"
    ev.run(base, "rf", "test", seeds=[0], timing=False, results_csv=custom)
    (r,) = _read(custom)
    assert r["split"] == "test" and float(r["mAP50"]) == pytest.approx(1.0)


def test_run_localization_only_row_and_analysis_is_skipped(base, capsys):
    ev.run(base, "localization_only", "val", timing=False, analysis=True)
    (r,) = _read(ev.Path(base.results_root) / "results.csv")
    assert (r["variant"], r["seed"]) == ("localization_only", "0")
    assert "analiza grešaka se preskače" in capsys.readouterr().out
    assert not (ev.Path(base.results_root) / "exp1_localization_only" / "analysis_val").exists()


def test_run_analysis_and_robustness_only_for_first_seed(base):
    ev.run(base, "rf", "val", seeds=[1, 0], timing=False, analysis=True, robustness=True)
    res = ev.Path(base.results_root)
    an = res / "exp1_rf" / "analysis_val"
    assert (an / "analysis.txt").is_file() and (an / "confusion_matrix.png").is_file()
    assert "Matrica konfuzije" in (an / "analysis.txt").read_text(encoding="utf-8")
    rob = _read(res / "robustness_exp1_rf.csv")
    assert rob[0]["perturbation"] == "clean" and rob[0]["variant"] == "rf" and rob[0]["experiment"] == "exp1"
    assert float(rob[0]["mAP50"]) == pytest.approx(1.0) and len(rob) == 1 + sum(len(p["levels"]) for p in PERTURBATIONS.values())  # clean + sve razine


def test_run_validates_arguments(base):
    with pytest.raises(ValueError, match="conf"):
        ev.run(base, "rf", "val", conf=1.5)
    with pytest.raises(ValueError, match="limit"):
        ev.run(base, "rf", "val", limit=0)
    with pytest.raises(ValueError, match="varijanta"):
        ev.run(base, "knn", "val")
    with pytest.raises(FileNotFoundError):
        ev.run(base, "svm", "val", timing=False)  # svm nije treniran


def test_robustness_rejects_nondefault_split(base):
    d = det.Detector(None, replace(base, split=SplitConfig(seed=7)))
    with pytest.raises(ValueError, match="podjelom"):
        ev.run_robustness_check(d, "localization_only", "val", None)


def test_error_analysis_counts_match_ground_truth(base):
    (seed, d), = det.load_detectors(base, "rf", [0])
    out = ev.evaluate_detector(d, "rf", seed, "val", timing=False)
    an = ev.run_error_analysis(out["preds"], out["gts"], "val", d.cfg, base.results_root + "/an", conf=0.25)
    n_gt = sum(len(g[0]) for g in out["gts"].values())
    assert an["n_gt"] == n_gt == an["correct"] + an["wrong_class"] + an["missed"]
    assert np.array(an["confusion_matrix"]).shape == (7, 7)


# ----------------------------------------------------------------------------- CLI

def test_cli_end_to_end(base, capsys):
    args = ["--variant", "rf", "--split", "val", "--root", base.data_root, "--results-root", base.results_root,
            "--seeds", "0", "--timing-runs", "3", "--analysis"]
    assert ev.main(args) == 0
    out = capsys.readouterr().out
    assert "== rf seed 0 (val) ==" in out and "Vrijeme inferencije" in out and "Matrica konfuzije" in out
    (r,) = _read(ev.Path(base.results_root) / "results.csv")
    assert r["experiment"] == "exp1" and float(r["ms_per_image"]) > 0 and float(r["mAP50"]) == pytest.approx(1.0)


def test_cli_no_timing_leaves_time_empty(base):
    assert ev.main(["--variant", "rf", "--split", "val", "--root", base.data_root, "--results-root", base.results_root,
                    "--seeds", "0", "--no-timing"]) == 0
    (r,) = _read(ev.Path(base.results_root) / "results.csv")
    assert r["ms_per_image"] == ""


def test_cli_errors(base):
    with pytest.raises(SystemExit):
        ev.main(["--variant", "knn", "--split", "val"])
    with pytest.raises(SystemExit):
        ev.main(["--variant", "rf", "--split", "train"])  # evaluira se samo val i test
    with pytest.raises(ValueError):
        ev.main(["--variant", "rf", "--split", "val", "--root", base.data_root, "--results-root", base.results_root,
                 "--conf", "2"])
