"""Predikcije istreniranog Faster R-CNN-a u zajedničkom formatu (docs/FORMAT.md).

Primjer (iz korijena repoa):
    python -m src.experiment_2_faster_rcnn.predict --weights runs/exp2/model_final.pth --split val

Rezultat je results/exp2/predictions_<skup>.json, koji čita src/evaluation/evaluate.py.
"""
import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.evaluation.metrics import save_predictions
from src.experiment_2_faster_rcnn.dataset import DeepPCBDetection, collate_fn
from src.experiment_2_faster_rcnn.model import build_model
from src.experiment_2_faster_rcnn.train import get_device


def load_trained_model(weights, device):
    """Učitava model_final.pth; rezoluciju čita iz config.json u istom folderu, da bude ista kao u treningu."""
    config_path = Path(weights).parent / "config.json"
    min_size = json.loads(config_path.read_text(encoding="utf-8"))["min_size"] if config_path.exists() else 800
    model = build_model(pretrained=False, min_size=min_size)
    model.load_state_dict(torch.load(weights, map_location=device, weights_only=True))
    return model.to(device).eval()


@torch.no_grad()
def predict_split(model, split, device, batch_size=4, workers=2):
    """Vraća {image_id: (boxes Mx4, scores M, cls M)} za sve slike skupa, i za one bez detekcija."""
    loader = DataLoader(DeepPCBDetection(split), batch_size=batch_size, num_workers=workers, collate_fn=collate_fn)
    preds = {}
    for images, targets in loader:
        outputs = model([img.to(device) for img in images])
        for target, out in zip(targets, outputs):
            preds[target["image_id"]] = tuple(out[k].cpu().numpy() for k in ("boxes", "scores", "labels"))
    return preds


def main():
    p = argparse.ArgumentParser(description="Predikcije Faster R-CNN-a na DeepPCB-u")
    p.add_argument("--weights", required=True, help="putanja do model_final.pth")
    p.add_argument("--split", default="val", choices=["train", "val", "test"])
    p.add_argument("--out", default="", help="podrazumijevano results/exp2/predictions_<skup>.json")
    args = p.parse_args()

    device = get_device()
    preds = predict_split(load_trained_model(args.weights, device), args.split, device)
    out = args.out or f"results/exp2/predictions_{args.split}.json"
    save_predictions(preds, out)
    print(f"{len(preds)} slika, {sum(len(p[0]) for p in preds.values())} predikcija -> {out}")


if __name__ == "__main__":
    main()
