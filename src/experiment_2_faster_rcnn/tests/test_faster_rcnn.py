"""Testovi za eksperiment 2: ulazni kanali, augmentacija, model, raspored learning ratea i adapter za robusnost.

Ne trebaju GPU ni dataset (rade na CPU-u, s malim vještačkim slikama). Potrebni su torch i torchvision.
Pokretanje (iz korijena projekta):  python -m pytest src/experiment_2_faster_rcnn/tests
"""
import numpy as np
import pytest
import torch

from src.experiment_2_faster_rcnn.dataset import INPUT_MODES, DeepPCBDetection, RandomFlip, make_input
from src.experiment_2_faster_rcnn.model import NUM_CLASSES, build_model
from src.experiment_2_faster_rcnn.robustness import VARIANTS, make_predict_fn
from src.experiment_2_faster_rcnn.train import make_lr_lambda


def _pair():
    test = np.array([[0.0, 1.0, 0.4], [1.0, 0.0, 0.2]], dtype=np.float32)
    temp = np.array([[1.0, 1.0, 0.1], [0.0, 0.0, 0.8]], dtype=np.float32)
    return test, temp


# ----------------------------------------------------------------------------- ulazni kanali

def test_test_mode_repeats_test_image():
    test, _ = _pair()
    out = make_input(test, None, "test")
    assert out.shape == (3, 2, 3) and out.dtype == torch.float32
    for c in range(3):
        np.testing.assert_array_equal(out[c].numpy(), test)


def test_template_mode_is_test_template_diff():
    test, temp = _pair()
    out = make_input(test, temp, "template")
    assert out.shape == (3, 2, 3)
    np.testing.assert_array_equal(out[0].numpy(), test)
    np.testing.assert_array_equal(out[1].numpy(), temp)
    np.testing.assert_allclose(out[2].numpy(), np.abs(test - temp))
    assert out.min() >= 0 and out.max() <= 1


def test_unknown_input_mode_is_rejected():
    with pytest.raises(ValueError):
        DeepPCBDetection("train", input_mode="tt")


# ----------------------------------------------------------------------------- augmentacija

def test_flip_is_same_on_all_three_channels():
    image = torch.rand(3, 8, 10)
    out, _ = RandomFlip(1.0, 1.0)(image, {"boxes": torch.zeros(0, 4)})
    for c in range(3):  # svaki kanal okrenut isto, pa test, template i razlika ostaju poravnati
        assert torch.equal(out[c], image[c].flip(-1).flip(-2))


@pytest.mark.parametrize("ph, pv, expected", [
    (1.0, 0.0, [610.0, 20.0, 630.0, 60.0]),   # lijevo-desno: x1 = 640 - 30, x2 = 640 - 10
    (0.0, 1.0, [10.0, 580.0, 30.0, 620.0]),   # gore-dolje:   y1 = 640 - 60, y2 = 640 - 20
])
def test_flip_boxes(ph, pv, expected):
    image = torch.zeros(3, 640, 640)
    target = {"boxes": torch.tensor([[10.0, 20.0, 30.0, 60.0]]), "labels": torch.tensor([1])}
    _, out = RandomFlip(ph, pv)(image, target)
    assert out["boxes"].tolist() == [expected]
    assert out["labels"].tolist() == [1]
    assert target["boxes"].tolist() == [[10.0, 20.0, 30.0, 60.0]]  # original se ne mijenja


def test_flipped_box_still_covers_the_defect():
    image = torch.zeros(3, 64, 64)
    image[:, 10:20, 5:15] = 1.0  # "defekt" u boxu (5, 10, 15, 20)
    target = {"boxes": torch.tensor([[5.0, 10.0, 15.0, 20.0]])}
    out_img, out = RandomFlip(1.0, 1.0)(image, target)
    x1, y1, x2, y2 = (int(v) for v in out["boxes"][0])
    assert out_img[0, y1:y2, x1:x2].sum() == 100  # cijeli defekt je unutar novog boxa
    assert out_img[0].sum() == 100


# ----------------------------------------------------------------------------- model i trening

def test_model_predicts_background_plus_six_classes():
    model = build_model(pretrained=False)  # bez preuzimanja težina
    assert NUM_CLASSES == 7
    assert model.roi_heads.box_predictor.cls_score.out_features == 7
    assert model.roi_heads.box_predictor.bbox_pred.out_features == 7 * 4


def test_lr_schedule_warmup_and_drops():
    f = make_lr_lambda(iters_per_epoch=10, epochs=24, warmup_iters=200)  # zagrijavanje skraćeno na 1 epohu
    assert f(0) == pytest.approx(0.1)
    assert f(9) == pytest.approx(1.0)
    assert f(15 * 10) == pytest.approx(1.0)    # 16. epoha: još puni lr
    assert f(16 * 10) == pytest.approx(0.1)    # 17. epoha: x0.1
    assert f(21 * 10) == pytest.approx(0.01)   # 22. epoha: x0.01
    assert f(24 * 10 - 1) == pytest.approx(0.01)


# ----------------------------------------------------------------------------- robusnost

class _FakeModel:
    """Zamjena za model: pamti ulaz i vraća jednu detekciju."""

    def __call__(self, images):
        self.seen = images
        return [{"boxes": torch.tensor([[1.0, 2.0, 3.0, 4.0]]), "scores": torch.tensor([0.9]),
                 "labels": torch.tensor([2])}]


def test_robustness_adapter_builds_input_and_returns_numpy():
    test = np.array([[0, 255], [255, 0]], dtype=np.uint8)
    temp = np.array([[255, 255], [0, 0]], dtype=np.uint8)
    model = _FakeModel()
    boxes, scores, labels = make_predict_fn(model, "template", torch.device("cpu"))(test, temp, "00000000")
    (image,) = model.seen
    assert image.shape == (3, 2, 2)
    np.testing.assert_allclose(image[0].numpy(), test / 255.0)
    np.testing.assert_allclose(image[1].numpy(), temp / 255.0)
    np.testing.assert_allclose(image[2].numpy(), np.abs(test / 255.0 - temp / 255.0))
    assert isinstance(boxes, np.ndarray) and boxes.shape == (1, 4)
    assert scores.tolist() == pytest.approx([0.9]) and labels.tolist() == [2]


def test_variant_names_match_results_csv():
    assert set(VARIANTS) == set(INPUT_MODES)
    assert VARIANTS == {"test": "faster_rcnn", "template": "faster_rcnn_template"}
