"""Testovi detektora i upisa predikcija (lažni dataset u kojem je GT box tačno box kandidata, bez pravog dataseta)."""
import json

import numpy as np
import pytest

from src.evaluation.compare import measure_inference_time
from src.evaluation.metrics import evaluate, load_ground_truth, load_predictions, validate_predictions
from src.evaluation.robustness import run_robustness
from src.experiment_1_classical import detector as det
from src.experiment_1_classical import train as tr
from src.experiment_1_classical.config import DetectConfig, ExperimentConfig
from src.experiment_1_classical.dataset import get_items, load_pair
from src.experiment_1_classical.features import feature_names
from src.experiment_1_classical.models import save_model

from .synthetic import make_dataset, make_template

TRAINVAL = {"group00041": 3, "group13000": 3, "group20085": 3, "group44000": 3, "group50600": 3}
TEST = {"group12100": 2}
FAST = {"random_forest": {"n_estimators": 10, "n_jobs": 1}}
BOX_A = [290.0, 290.0, 340.0, 340.0]  # kandidat za mrlju (300..330) s GT-om klase 5


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    return make_dataset(tmp_path_factory.mktemp("DeepPCB"), TRAINVAL, TEST, gt=(290, 290, 340, 340, 5), spurious=True)


@pytest.fixture(scope="module")
def cfg(root):
    return ExperimentConfig.from_dict({**FAST, "data_root": str(root)})


@pytest.fixture(scope="module")
def model_dir(cfg, tmp_path_factory):
    """RF treniran na lažnom train skupu: mrlja s GT-om -> klasa 5, mrlja bez GT-a -> pozadina."""
    train = tr.build_dataset(get_items("train", cfg), cfg)
    model = tr.train_model("rf", cfg, 0, train)
    return save_model(model, tmp_path_factory.mktemp("m") / "model_seed0", "rf", 0, cfg, train.feature_names)


@pytest.fixture(scope="module")
def pair(cfg):
    return load_pair(get_items("val", cfg)[0])


class FakeModel:
    """Model s unaprijed zadanim vjerovatnoćama (isti red za svaki kandidat), za testove logike odlučivanja."""
    def __init__(self, row, classes=range(7)):
        self.classes_ = np.array(list(classes))
        self.row = np.asarray(row, dtype=float)
        self.n_features_in_ = len(feature_names())

    def predict_proba(self, X):
        return np.tile(self.row, (len(X), 1))


# ----------------------------------------------------------------------------- nms

def test_nms_removes_overlapping_lower_score_and_orders_by_score():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], float)
    assert det.nms(boxes, np.array([0.6, 0.9, 0.5]), 0.5).tolist() == [1, 2]
    assert det.nms(boxes, np.array([0.6, 0.9, 0.5]), 1.0).tolist() == [1, 0, 2]  # prag 1.0 ne uklanja ništa


def test_nms_ties_keep_earlier_and_edge_cases():
    boxes = np.array([[0, 0, 10, 10], [0, 0, 10, 10]], float)
    assert det.nms(boxes, np.ones(2), 0.5).tolist() == [0]
    assert det.nms(np.zeros((0, 4)), np.zeros(0), 0.5).shape == (0,)
    assert det.nms(boxes[:1], np.array([0.1]), 0.5).tolist() == [0]
    with pytest.raises(ValueError):
        det.nms(boxes, np.ones(2), 0.0)


# ----------------------------------------------------------------------------- Detector.predict

def test_predict_finds_defect_with_class_and_confidence(model_dir, pair):
    d = det.Detector.from_dir(model_dir)
    boxes, scores, cls = d.predict(pair.test, pair.temp, pair.image_id)
    assert boxes.shape[1] == 4 and len(boxes) == len(scores) == len(cls)
    i = [b.tolist() for b in boxes].index(BOX_A)
    assert cls[i] == 5 and scores[i] > 0.9
    assert all(s < 0.5 for k, s in enumerate(scores) if k != i)  # kandidat koji liči na pozadinu nema visok score
    assert cls.dtype.kind == "i" and ((cls >= 1) & (cls <= 6)).all() and ((scores >= 0) & (scores <= 1)).all()


def test_predict_uses_best_defect_class_and_ignores_background_probability(pair, cfg):
    row = [0.6, 0.0, 0.1, 0.3, 0.0, 0.0, 0.0]  # pozadina je najvjerovatnija, ali tip defekta je ipak klasa 3 (0.3)
    boxes, scores, cls = det.Detector(FakeModel(row), cfg).predict(pair.test, pair.temp)
    assert len(boxes) == 2 and set(cls.tolist()) == {3} and np.allclose(scores, 0.3)


def test_predict_min_score_filters_low_confidence(pair, cfg):
    row = [0.6, 0.0, 0.1, 0.3, 0.0, 0.0, 0.0]
    keep = replace_detect(cfg, min_score=0.3)
    assert len(det.Detector(FakeModel(row), keep).predict(pair.test, pair.temp)[0]) == 2
    assert len(det.Detector(FakeModel(row), replace_detect(cfg, min_score=0.31)).predict(pair.test, pair.temp)[0]) == 0


def replace_detect(cfg, **kw):
    from dataclasses import replace
    return replace(cfg, detect=DetectConfig(**kw))


def test_predict_nms_merges_neighbouring_candidates(cfg):
    temp = make_template()
    test = temp.copy()
    test[300:310, 300:310] = 0
    test[300:310, 316:326] = 0  # razmak 6 px: dvije komponente, ali se prošireni boxovi preklapaju (IoU ~0.30)
    row = [0.0, 0.0, 0.0, 0.0, 0.0, 0.9, 0.1]
    assert len(det.Detector(FakeModel(row), replace_detect(cfg, nms_iou=0.5)).predict(test, temp)[0]) == 2
    assert len(det.Detector(FakeModel(row), replace_detect(cfg, nms_iou=0.2)).predict(test, temp)[0]) == 1


def test_localization_only_returns_all_candidates_with_class_zero(pair, cfg):
    boxes, scores, cls = det.Detector(None, cfg).predict(pair.test, pair.temp)
    assert len(boxes) == 2 and cls.tolist() == [0, 0] and scores.tolist() == [1.0, 1.0]
    assert BOX_A in boxes.tolist()


def test_no_candidates_gives_empty_detections(model_dir, cfg):
    temp = make_template()
    for d in (det.Detector.from_dir(model_dir), det.Detector(None, cfg)):
        boxes, scores, cls = d.predict(temp, temp.copy())
        assert boxes.shape == (0, 4) and scores.shape == (0,) and cls.shape == (0,)


def test_detector_rejects_inconsistent_model(cfg):
    wrong = FakeModel([1, 0, 0, 0, 0, 0, 0])
    wrong.n_features_in_ = 3
    with pytest.raises(ValueError, match="karakteristika"):
        det.Detector(wrong, cfg)
    with pytest.raises(ValueError, match="klasu defekta"):
        det.Detector(FakeModel([1.0], classes=[0]), cfg)


def test_from_dir_restores_training_config_and_allows_detect_override(model_dir, cfg, pair):
    d = det.Detector.from_dir(model_dir)
    assert d.cfg.candidates == cfg.candidates and d.cfg.features == cfg.features
    d2 = det.Detector.from_dir(model_dir, DetectConfig(nms_iou=0.3, min_score=0.5))
    assert d2.cfg.detect == DetectConfig(nms_iou=0.3, min_score=0.5) and d2.cfg.features == cfg.features
    assert all(s >= 0.5 for s in d2.predict(pair.test, pair.temp)[1])


def test_detector_runs_rf_inference_single_threaded_with_same_results(model_dir, pair):
    from src.experiment_1_classical.models import load_model
    model, meta = load_model(model_dir)
    model.set_params(clf__n_jobs=-1)
    before = model.predict_proba(np.zeros((1, meta["n_features"])))
    d = det.Detector(model, ExperimentConfig.from_dict(meta["config"]))
    assert model.get_params()["clf__n_jobs"] == 1
    assert np.array_equal(model.predict_proba(np.zeros((1, meta["n_features"]))), before)  # n_jobs ne mijenja rezultat
    assert len(d.predict(pair.test, pair.temp)[0]) > 0


def test_predict_does_not_modify_inputs(model_dir, pair):
    t0, p0 = pair.test.copy(), pair.temp.copy()
    det.Detector.from_dir(model_dir).predict(pair.test, pair.temp)
    assert np.array_equal(pair.test, t0) and np.array_equal(pair.temp, p0)


# ----------------------------------------------------------------------------- predikcije skupa i format

def test_predict_split_and_write_follow_format_and_score_perfectly(model_dir, cfg, root, tmp_path):
    d = det.Detector.from_dir(model_dir)
    preds = det.predict_split(d, "val")
    path = det.write_predictions(preds, tmp_path / "x" / "predictions_val.json")
    raw = json.loads(path.read_text())
    assert {r["image"] for r in raw} == set(load_ground_truth("val", root)) and all(set(r) == {"image", "boxes"} for r in raw)
    box = raw[0]["boxes"][0]
    assert set(box) == {"x1", "y1", "x2", "y2", "score", "cls"} and 0 <= box["x1"] < box["x2"] <= 640 and box["cls"] in range(1, 7)
    gts = load_ground_truth("val", root)
    loaded = load_predictions(path)
    assert validate_predictions(gts, loaded) == []  # nema ni grešaka ni upozorenja (sve slike imaju zapis)
    assert evaluate(gts, loaded)["mAP50"] == pytest.approx(1.0)  # GT box je tačno box kandidata


def test_predict_split_limit_and_images_without_detections_are_listed(model_dir, root):
    d = det.Detector.from_dir(model_dir)
    assert len(det.predict_split(d, "val", limit=2)) == 2
    quiet = det.Detector.from_dir(model_dir, DetectConfig(min_score=0.999999))
    preds = det.predict_split(quiet, "test")
    assert len(preds) == 2 and all(len(p[0]) <= 2 for p in preds.values())


def test_localization_only_predictions_use_class_zero_everywhere(cfg, root, tmp_path):
    preds = det.predict_split(det.Detector(None, cfg), "val")
    path = det.write_predictions(preds, tmp_path / "p.json")
    gts = load_ground_truth("val", root)
    assert {b["cls"] for r in json.loads(path.read_text()) for b in r["boxes"]} == {0}
    res = evaluate(gts, load_predictions(path))
    assert res["mode"].startswith("bez klase")  # evaluacija sama prepoznaje varijantu bez klase
    # svi score-ovi su 1.0 (izjednačeni), pa je AP nepouzdan; recall i preciznost su smisleni: svaki GT ima kandidat,
    # a drugi kandidat po slici (mrlja bez GT-a) je lažno pozitivan
    assert res["iou50"]["recall"] == 1.0 and res["iou50"]["precision"] == pytest.approx(0.5)


# ----------------------------------------------------------------------------- spoj s evaluacijskim alatima

def test_predict_plugs_into_robustness_and_timing(model_dir, root, pair):
    d = det.Detector.from_dir(model_dir)
    rows = run_robustness(d.predict, "exp1", "rf", split="val", root=root, limit=2)
    assert rows[0]["perturbation"] == "clean" and rows[0]["mAP50"] == pytest.approx(1.0)
    t = measure_inference_time(lambda p: d.predict(*p), [(pair.test, pair.temp)], warmup=1, runs=3)
    assert t["ms_mean"] > 0 and t["runs"] == 3


# ----------------------------------------------------------------------------- CLI

def _train_cli(root, res):
    cfg_path = res / "cfg.json"
    res.mkdir(parents=True, exist_ok=True)
    ExperimentConfig.from_dict(FAST).save(cfg_path)
    assert tr.main(["--model", "rf", "--config", str(cfg_path), "--root", str(root), "--results-root", str(res), "--seeds", "0", "1"]) == 0


def test_load_detectors_defaults_overrides_and_validation(root, tmp_path):
    res = tmp_path / "res"
    _train_cli(root, res)  # istrenirani seedovi 0 i 1
    base = ExperimentConfig.from_dict({**FAST, "data_root": str(root), "results_root": str(res),
                                       "train": {"rf_seeds": [0, 1]}})
    dets = det.load_detectors(base, "rf", nms_iou=0.1, min_score=0.2)
    assert [s for s, _ in dets] == [0, 1]  # podrazumijevani seedovi iz konfiguracije
    assert all(d.cfg.detect.nms_iou == 0.1 and d.cfg.detect.min_score == 0.2 for _, d in dets)
    assert all(d.cfg.data_root == str(root) and d.cfg.results_root == str(res) for _, d in dets)
    assert [s for s, _ in det.load_detectors(base, "rf", [1])] == [1]
    ((seed, loc),) = det.load_detectors(base, "localization_only", [5, 6])  # seedovi se ignorišu
    assert seed is None and loc.model is None
    with pytest.raises(ValueError):
        det.load_detectors(base, "knn")
    with pytest.raises(FileNotFoundError):
        det.load_detectors(base, "rf", [9])


def test_cli_writes_predictions_per_seed_and_localization_only(root, tmp_path, capsys):
    res = tmp_path / "res"
    _train_cli(root, res)
    capsys.readouterr()
    assert det.main(["--variant", "rf", "--split", "val", "--root", str(root), "--results-root", str(res), "--seeds", "0", "1"]) == 0
    out = capsys.readouterr().out
    assert "rf seed 0: 3 slika" in out and "rf seed 1: 3 slika" in out  # val ima jednu grupu od 3 slike
    for seed in (0, 1):
        p = res / "exp1_rf" / f"predictions_val_seed{seed}.json"
        assert p.is_file() and evaluate(load_ground_truth("val", root), load_predictions(p))["mAP50"] == pytest.approx(1.0)
    assert det.main(["--variant", "localization_only", "--split", "test", "--root", str(root), "--results-root", str(res), "--limit", "1"]) == 0
    loc = json.loads((res / "exp1_localization_only" / "predictions_test.json").read_text())
    assert len(loc) == 1 and {b["cls"] for b in loc[0]["boxes"]} == {0}


def test_cli_overrides_detect_thresholds(root, tmp_path):
    res = tmp_path / "res"
    _train_cli(root, res)
    base = ["--variant", "rf", "--split", "val", "--root", str(root), "--results-root", str(res), "--seeds", "0"]
    assert det.main(base + ["--min-score", "0.999999"]) == 0
    strict = json.loads((res / "exp1_rf" / "predictions_val_seed0.json").read_text())
    assert det.main(base) == 0
    loose = json.loads((res / "exp1_rf" / "predictions_val_seed0.json").read_text())
    assert sum(len(r["boxes"]) for r in strict) <= sum(len(r["boxes"]) for r in loose)


def test_cli_errors(root, tmp_path):
    with pytest.raises(FileNotFoundError):
        det.main(["--variant", "svm", "--split", "val", "--root", str(root), "--results-root", str(tmp_path / "nema")])
    with pytest.raises(SystemExit):
        det.main(["--variant", "knn", "--split", "val"])
    with pytest.raises(SystemExit):
        det.main(["--variant", "rf", "--split", "train"])  # predikcije se pišu samo za val i test
