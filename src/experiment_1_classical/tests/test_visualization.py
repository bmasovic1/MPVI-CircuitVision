"""Testovi vizualizacija Eksperimenta 1 (lažni dataset; provjerava se da su PNG-ovi ispravni i da ulazi budu validirani)."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.experiment_1_classical import evaluate as ev
from src.experiment_1_classical import train as tr
from src.experiment_1_classical import visualization as vz
from src.experiment_1_classical.config import ExperimentConfig
from src.experiment_1_classical.dataset import PcbPair, get_items, iter_pairs, load_pair
from src.experiment_1_classical.features import feature_names
from src.experiment_1_classical.labeling import candidate_stats
from src.experiment_1_classical.models import build_model

from .synthetic import make_dataset, make_template

TRAINVAL = {"group00041": 3, "group13000": 3, "group20085": 3, "group44000": 3, "group50600": 3}
TEST = {"group12100": 2}
FAST = {"random_forest": {"n_estimators": 10, "n_jobs": 1}}
REPO = Path(__file__).resolve().parents[3]


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    return make_dataset(tmp_path_factory.mktemp("DeepPCB"), TRAINVAL, TEST, gt=(290, 290, 340, 340, 5), spurious=True)


@pytest.fixture(scope="module")
def trained(root, tmp_path_factory):
    res = tmp_path_factory.mktemp("res")
    cfg_path = res / "cfg.json"
    ExperimentConfig.from_dict({**FAST, "train": {"rf_seeds": [0, 1]}}).save(cfg_path)
    assert tr.main(["--model", "rf", "--config", str(cfg_path), "--root", str(root), "--results-root", str(res)]) == 0
    return res


@pytest.fixture()
def cfg(root, trained, tmp_path):
    """Svaki test dobija svoju kopiju rezultata (modeli), da se izlazi ne miješaju."""
    res = tmp_path / "res"
    shutil.copytree(trained, res)
    return ExperimentConfig.from_dict({**FAST, "train": {"rf_seeds": [0, 1]}, "data_root": str(root),
                                       "results_root": str(res)})


@pytest.fixture(scope="module")
def pair(root):
    c = ExperimentConfig.from_dict({"data_root": str(root)})
    return load_pair(get_items("val", c)[0])


def assert_valid_png(path: Path, min_size=(300, 200)):
    """PNG koji se može dekodirati, dovoljno velik i koji nije jednobojan."""
    assert Path(path).is_file()
    with Image.open(path) as im:
        im.load()
        assert im.format == "PNG" and im.width >= min_size[0] and im.height >= min_size[1]
        assert np.asarray(im.convert("L")).std() > 5, "slika je prazna (jednobojna)"


# ----------------------------------------------------------------------------- čiste funkcije

def test_group_importances_sums_counts_and_rejects_unknown():
    names = ["geo_area", "geo_width", "pol_added", "topo_black_cc_test", "hog_test_0", "hog_test_1", "hog_temp_0"]
    imp = [0.1, 0.2, 0.05, 0.15, 0.2, 0.2, 0.1]
    g = vz.group_importances(names, imp)
    assert g["geometrija"] == (2, pytest.approx(0.3)) and g["HOG test"] == (2, pytest.approx(0.4))
    assert g["HOG template"][0] == 1 and "polaritet" in g and sum(s for _, s in g.values()) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="nijednoj"):
        vz.group_importances(["xyz_1"], [1.0])
    with pytest.raises(ValueError):
        vz.group_importances(["geo_area"], [0.5, 0.5])


def test_group_importances_cover_every_real_feature_name():
    names = feature_names()
    g = vz.group_importances(names, np.full(len(names), 1.0 / len(names)))
    assert sum(n for n, _ in g.values()) == len(names) and sum(s for _, s in g.values()) == pytest.approx(1.0)


def test_mean_importances_over_rf_models_and_validation(cfg):
    models, names = vz.load_rf_models(cfg)
    assert len(models) == 2 and names == feature_names(cfg.features)
    mean, std = vz.mean_importances(models, names)
    assert mean.shape == std.shape == (len(names),) and mean.sum() == pytest.approx(1.0) and (std >= 0).all()
    m1, s1 = vz.mean_importances(models[:1], names)
    assert (s1 == 0).all()
    with pytest.raises(ValueError, match="potreban"):
        vz.mean_importances([], names)
    with pytest.raises(ValueError, match="naziva"):
        vz.mean_importances(models, names[:-1])
    svm = build_model("svm", cfg).fit(np.random.default_rng(0).random((30, len(names))), np.arange(30) % 3)
    with pytest.raises(ValueError, match="Random Forest"):
        vz.mean_importances([svm], names)


def _res(ap=None):
    """Rezultat kao iz evaluate() poslije JSON-a (ključevi klasa su stringovi)."""
    ap = ap or [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    return {"per_class": {str(k): {"name": str(k), "ap50": a, "precision": a - 0.1, "recall": a + 0.05}
                          for k, a in zip(range(1, 7), ap)}}


def test_per_class_values_accepts_str_and_int_keys_and_rejects_class_agnostic():
    v = vz.per_class_values([_res(), _res([0.1] * 6)], "ap50")
    assert v.shape == (2, 6) and v[0, 0] == 0.5 and v[1, 5] == 0.1
    as_int = {"per_class": {int(k): d for k, d in _res()["per_class"].items()}}
    assert vz.per_class_values([as_int], "recall")[0, 5] == pytest.approx(1.05)
    with pytest.raises(ValueError, match="po klasama"):
        vz.per_class_values([{"per_class": {"0": {"ap50": 0.4}}}], "ap50")


def test_per_class_table_has_one_row_per_class_with_mean_over_seeds():
    table = vz.per_class_table({"rf": [_res([0.4] * 6), _res([0.6] * 6)], "svm": [_res([0.9] * 6)]})
    lines = table.splitlines()
    assert len(lines) == 2 + 6 and lines[0].startswith("| Klasa | AP50 rf |") and "AP50 svm" in lines[0]
    assert lines[2].split("|")[2].strip() == "0.500" and lines[2].split("|")[5].strip() == "0.900"


# ----------------------------------------------------------------------------- slike

def test_plot_pipeline_and_crops_write_valid_png(cfg, pair, tmp_path):
    assert_valid_png(vz.plot_pipeline(pair, cfg, tmp_path / "a" / "pipeline.png"), (1000, 700))
    assert_valid_png(vz.plot_candidate_crops(pair, cfg, tmp_path / "crops.png", max_candidates=4))


def test_plot_candidate_crops_validates_input(cfg, pair, tmp_path):
    with pytest.raises(ValueError, match="max_candidates"):
        vz.plot_candidate_crops(pair, cfg, tmp_path / "x.png", max_candidates=0)
    same = make_template()
    no_diff = PcbPair("nema", "g", same, same.copy(), np.zeros((0, 4)), np.zeros(0, dtype=int))
    with pytest.raises(ValueError, match="nema kandidata"):
        vz.plot_candidate_crops(no_diff, cfg, tmp_path / "x.png")
    vz.plot_pipeline(no_diff, cfg, tmp_path / "p.png")  # pipeline radi i bez kandidata i bez GT-a
    assert_valid_png(tmp_path / "p.png", (1000, 700))


def test_plot_feature_importances_for_one_and_several_models(cfg, tmp_path):
    models, names = vz.load_rf_models(cfg)
    assert_valid_png(vz.plot_feature_importances(models, names, tmp_path / "i2.png", top=10), (800, 400))
    assert_valid_png(vz.plot_feature_importances(models[:1], names, tmp_path / "i1.png", top=5), (800, 300))
    with pytest.raises(ValueError, match="top"):
        vz.plot_feature_importances(models, names, tmp_path / "x.png", top=0)


def test_plot_per_class_comparison_handles_missing_classes_and_validates(tmp_path):
    nan_res = {"per_class": {str(k): {"ap50": float("nan") if k != 5 else 1.0, "precision": 0.0, "recall": 0.0}
                             for k in range(1, 7)}}  # kao na lažnom datasetu: samo klasa 5 ima primjere
    out = vz.plot_per_class_comparison({"rf": [nan_res, nan_res], "svm": [nan_res]}, tmp_path / "pc.png")
    assert_valid_png(out, (800, 300))
    with pytest.raises(ValueError, match="nema rezultata"):
        vz.plot_per_class_comparison({}, tmp_path / "x.png")


def test_plot_candidate_recall_from_real_stats(cfg, tmp_path):
    stats = {s: candidate_stats(iter_pairs(get_items(s, cfg)), cfg) for s in ("train", "val")}
    assert_valid_png(vz.plot_candidate_recall(stats, tmp_path / "r.png"), (700, 300))
    assert_valid_png(vz.plot_candidate_recall(stats, tmp_path / "r33.png", iou=0.33), (700, 300))
    with pytest.raises(ValueError, match="IoU"):
        vz.plot_candidate_recall(stats, tmp_path / "x.png", iou=0.7)
    with pytest.raises(ValueError, match="nema statistike"):
        vz.plot_candidate_recall({}, tmp_path / "x.png")


def test_plotting_does_not_touch_pyplot_or_backend():
    """Funkcije crtaju preko Figure objekta: ne smiju učitati pyplot ni promijeniti backend (Colab prikazuje inline)."""
    code = ("import sys\n"
            "from src.experiment_1_classical import visualization as vz\n"
            "stats = {'val': {'n_gt': 1, 'candidates_per_image': 1.0, 'recall': {0.5: {k: 0.5 for k in "
            "['all','open','short','mousebite','spur','copper','pin-hole']}}}}\n"
            "vz.plot_candidate_recall(stats, sys.argv[1])\n"
            "assert 'matplotlib.pyplot' not in sys.modules, 'pyplot je učitan'\n")
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        r = subprocess.run([sys.executable, "-c", code, str(Path(d) / "r.png")], cwd=REPO, capture_output=True, text=True,
                           env={**__import__("os").environ, "PYTHONPATH": str(REPO)})
    assert r.returncode == 0, r.stderr


# ----------------------------------------------------------------------------- ulazi iz evaluacije

def test_load_metrics_reads_files_written_by_evaluate(cfg):
    ev.run(cfg, "rf", "val", seeds=[0, 1], timing=False)
    res = vz.load_metrics(cfg, "rf", "val")
    assert len(res) == 2 and all(r["mAP50"] == pytest.approx(1.0) for r in res)
    assert len(vz.load_metrics(cfg, "rf", "val", seeds=[1])) == 1
    assert_valid_png(vz.plot_per_class_comparison({"rf": res}, Path(cfg.results_root) / "pc.png"), (800, 300))


def test_load_metrics_errors(cfg):
    with pytest.raises(FileNotFoundError, match="evaluate"):
        vz.load_metrics(cfg, "svm", "val")  # nije evaluirano
    with pytest.raises(ValueError, match="localization_only"):
        vz.load_metrics(cfg, "localization_only", "val")
    ev.run(cfg, "rf", "val", seeds=[0], timing=False, limit=1)  # djelimična evaluacija upisuje metrics s 'limit'
    with pytest.raises(ValueError, match="djelimična"):
        vz.load_metrics(cfg, "rf", "val", seeds=[0])


def test_pick_pair(cfg):
    first = vz.pick_pair(cfg, "val")
    assert vz.pick_pair(cfg, "val", first.image_id).image_id == first.image_id
    with pytest.raises(ValueError, match="nije u skupu"):
        vz.pick_pair(cfg, "val", "nepostojeca")


# ----------------------------------------------------------------------------- CLI

def _args(cfg, out, *extra):
    """Argumenti CLI-ja; modeli su istrenirani samo za seedove 0 i 1 (podrazumijevana konfiguracija traži 0, 1, 2)."""
    return ["--root", cfg.data_root, "--results-root", cfg.results_root, "--out", str(out), "--seeds", "0", "1", *extra]


def test_cli_all_draws_everything_that_has_inputs(cfg, tmp_path, capsys):
    ev.run(cfg, "rf", "val", seeds=[0, 1], timing=False, robustness=True)
    ev.run(cfg, "localization_only", "val", timing=False, robustness=True)
    out = tmp_path / "figs"
    assert vz.main(_args(cfg, out, "--what", "all")) == 0
    stdout = capsys.readouterr().out
    for name in ("pipeline_val", "crops_val", "feature_importances", "candidate_recall", "robustness"):
        assert_valid_png(out / f"{name}.png", (300, 200))
    assert "per-class: preskočeno" in stdout  # svm nije evaluiran, a 'all' ne smije zbog toga pasti
    assert not (out / "per_class_val.png").exists()


def test_cli_all_skips_missing_inputs_but_explicit_request_fails(cfg, tmp_path, capsys):
    shutil.rmtree(Path(cfg.results_root) / "exp1_rf")
    out = tmp_path / "figs"
    assert vz.main(_args(cfg, out)) == 0  # 'all' je podrazumijevano
    text = capsys.readouterr().out
    assert "importances: preskočeno" in text and "robustness: preskočeno" in text
    assert_valid_png(out / "pipeline_val.png", (300, 200))
    with pytest.raises(FileNotFoundError):
        vz.main(_args(cfg, out, "--what", "importances"))


def test_cli_per_class_and_options(cfg, tmp_path, capsys):
    ev.run(cfg, "rf", "val", seeds=[0, 1], timing=False)
    out = tmp_path / "figs"
    first = vz.pick_pair(cfg, "val").image_id
    assert vz.main(_args(cfg, out, "--what", "per-class", "crops", "--variants", "rf", "--image-id", first,
                         "--max-candidates", "2")) == 0
    assert "| Klasa | AP50 rf |" in capsys.readouterr().out
    assert_valid_png(out / "per_class_val.png", (800, 300))
    assert_valid_png(out / "crops_val.png")
    with pytest.raises(ValueError, match="nije u skupu"):
        vz.main(_args(cfg, out, "--what", "pipeline", "--image-id", "nema"))
    with pytest.raises(SystemExit):
        vz.main(["--what", "heatmap"])
    with pytest.raises(SystemExit):
        vz.main(["--variants", "localization_only"])


def test_cli_default_output_folder_is_inside_results_root(cfg):
    assert vz.main(["--root", cfg.data_root, "--results-root", cfg.results_root, "--what", "pipeline"]) == 0
    assert_valid_png(Path(cfg.results_root) / "exp1_figures" / "pipeline_val.png", (1000, 700))
