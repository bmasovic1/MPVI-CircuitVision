"""Svi hiperparametri Eksperimenta 1 (OpenCV + ResNet-18)."""
from dataclasses import dataclass

EXPERIMENT = "exp1"
NUM_CLASSES = 7  # 0 = pozadina, 1-6 = tipovi defekata
IGNORE = -1
CLASS_NAMES = ["pozadina", "open", "short", "mousebite", "spur", "copper", "pin-hole"]


@dataclass(frozen=True)
class Config:
    data_root: str = "data/DeepPCB"
    runs_dir: str = "runs"

    # OpenCV
    binarize: bool = True
    min_contrast: int = 40
    align: bool = True
    max_shift: int = 10
    align_min_gain: float = 0.2
    diff_threshold: int = 100
    open_kernel: int = 3
    close_kernel: int = 5
    min_area: int = 4
    max_area: int = 6000
    box_padding: int = 10
    merge_boxes: bool = True

    # isječci i oznake
    crop_size: int = 128
    context: float = 1.5
    min_side: int = 48
    pos_iou: float = 0.5
    neg_iou: float = 0.3
    gt_jitter_copies: int = 1
    gt_jitter: float = 0.1

    # model i treniranje
    input_mode: str = "template"  # "template": test, template, razlika; "test": samo testni isječak
    pretrained: bool = True
    epochs: int = 12
    freeze_epochs: int = 1
    batch_size: int = 64
    lr: float = 3e-4
    weight_decay: float = 1e-4
    label_smoothing: float = 0.05
    noise_std: float = 0.03
    workers: int = 2

    # predikcija
    min_score: float = 0.05
    nms_iou: float = 0.5

    @property
    def variant(self) -> str:
        return f"resnet18_{self.input_mode}"
