"""Robusnost Faster R-CNN-a: povezuje istrenirani model sa zajedničkim alatom src/evaluation/robustness.py.

Alat kvari samo testnu sliku (šum, blur, kontrast, svjetlina, pomak u odnosu na template) i mjeri pad mAP-a.
Za model bez templatea pomak služi kao kontrola (ne bi trebao mnogo smetati); za template varijantu mjeri
koliko model gubi kad test i template slika nisu poravnate.

Primjer (iz korijena repoa):
    python -m src.experiment_2_faster_rcnn.robustness --weights runs/exp2/model_final.pth \
        --out results/exp2/robustness/robustness_exp2_faster_rcnn_seed0.csv
"""
import argparse

import numpy as np
import torch

from src.evaluation.robustness import run_robustness
from src.experiment_2_faster_rcnn.dataset import make_input
from src.experiment_2_faster_rcnn.predict import load_trained_model
from src.experiment_2_faster_rcnn.train import get_device

VARIANTS = {"test": "faster_rcnn", "template": "faster_rcnn_template"}


def make_predict_fn(model, input_mode, device):
    """Funkcija u obliku koji traži run_robustness: (test_img, temp_img, image_id) -> (boxes, scores, cls)."""

    @torch.no_grad()
    def predict(test_img, temp_img, image_id):
        image = make_input(test_img.astype(np.float32) / 255.0, temp_img.astype(np.float32) / 255.0, input_mode)
        out = model([image.to(device)])[0]
        return tuple(out[k].cpu().numpy() for k in ("boxes", "scores", "labels"))

    return predict


def main():
    p = argparse.ArgumentParser(description="Robusnost Faster R-CNN-a")
    p.add_argument("--weights", required=True, help="putanja do model_final.pth")
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--out", required=True, help="CSV s rezultatima, npr. results/exp2/robustness/robustness_exp2_faster_rcnn_seed0.csv")
    p.add_argument("--limit", type=int, default=0, help="samo prvih N slika (0 = sve); za brzu provjeru")
    args = p.parse_args()

    device = get_device()
    model, input_mode = load_trained_model(args.weights, device)
    variant = VARIANTS[input_mode]
    print(f"Model: exp2/{variant}, skup: {args.split}")
    run_robustness(make_predict_fn(model, input_mode, device), experiment="exp2", variant=variant,
                   split=args.split, out_csv=args.out, limit=args.limit or None)
    print("Zapisano:", args.out)


if __name__ == "__main__":
    main()
