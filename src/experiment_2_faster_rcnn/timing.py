"""Vrijeme inferencije Faster R-CNN-a po zajedničkom protokolu (docs/FORMAT.md).

Batch 1, 10 zagrijavanja, prosjek 100 inferencija (src/evaluation/compare.measure_inference_time).
Slike se učitaju i prebace na GPU unaprijed, pa se mjeri samo rad modela, bez učitavanja.

Primjer (iz korijena repoa):
    python -m src.experiment_2_faster_rcnn.timing --weights runs/exp2/model_final.pth --json-out runs/exp2/timing.json
"""
import argparse
import json
from pathlib import Path

import torch

from src.evaluation.compare import measure_inference_time
from src.experiment_2_faster_rcnn.dataset import DeepPCBDetection
from src.experiment_2_faster_rcnn.predict import load_trained_model
from src.experiment_2_faster_rcnn.train import get_device


def main():
    p = argparse.ArgumentParser(description="Vrijeme inferencije Faster R-CNN-a")
    p.add_argument("--weights", required=True, help="putanja do model_final.pth")
    p.add_argument("--n-images", type=int, default=20, help="koliko različitih validacijskih slika se vrti u krug")
    p.add_argument("--json-out", default="", help="opcionalno: upiši rezultat u JSON")
    args = p.parse_args()

    device = get_device()
    model, input_mode = load_trained_model(args.weights, device)
    dataset = DeepPCBDetection("val", input_mode=input_mode)
    images = [dataset[i][0].to(device) for i in range(min(args.n_images, len(dataset)))]
    sync = torch.cuda.synchronize if device.type == "cuda" else None

    with torch.no_grad():
        result = measure_inference_time(lambda x: model([x]), images, sync=sync)
    result["input_mode"] = input_mode

    print(json.dumps(result, indent=2))
    print(f"ms po slici: {result['ms_mean']:.1f}")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
