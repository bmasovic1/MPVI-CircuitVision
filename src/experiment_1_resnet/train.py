"""Treniranje: transfer learning, AdamW + OneCycle, mixed precision, najbolja epoha po val macro-F1."""
import json
import random
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.experiment_1_resnet.config import NUM_CLASSES, Config
from src.experiment_1_resnet.dataset import CropDataset
from src.experiment_1_resnet.model import build_model, set_backbone_trainable


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    scores = []
    for c in range(NUM_CLASSES):
        tp = np.sum((y_true == c) & (y_pred == c))
        total = np.sum(y_true == c) + np.sum(y_pred == c)
        if total:
            scores.append(2 * tp / total)
    return float(np.mean(scores))


def run_epoch(model, loader, criterion, device, optimizer=None, scheduler=None, scaler=None):
    training = optimizer is not None
    model.train(training)
    total, y_true, y_pred = 0.0, [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        with torch.set_grad_enabled(training), torch.autocast(device.type, enabled=device.type == "cuda"):
            out = model(x)
            loss = criterion(out, y)
        if training:
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
        total += loss.item() * len(y)
        y_true.append(y.cpu().numpy())
        y_pred.append(out.argmax(1).cpu().numpy())
    y_true, y_pred = np.concatenate(y_true), np.concatenate(y_pred)
    return total / len(y_true), float(np.mean(y_true == y_pred)), macro_f1(y_true, y_pred)


def train_model(train_data, val_data, cfg: Config, seed: int = 0, verbose: bool = True):
    """train_data i val_data su parovi (isječci, oznake). Vraća (model, istorija) i snima najbolje težine."""
    set_seed(seed)
    device = get_device()
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(CropDataset(*train_data, cfg, augment=True), batch_size=cfg.batch_size,
                              shuffle=True, num_workers=cfg.workers, generator=generator,
                              drop_last=len(train_data[1]) > cfg.batch_size)
    val_loader = DataLoader(CropDataset(*val_data, cfg), batch_size=cfg.batch_size, num_workers=cfg.workers)

    model = build_model(cfg.pretrained).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=cfg.lr,
                                                    total_steps=cfg.epochs * len(train_loader))
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    path = weights_path(cfg, seed)
    path.parent.mkdir(parents=True, exist_ok=True)

    history, best = [], -1.0
    for epoch in range(cfg.epochs):
        set_backbone_trainable(model, not (cfg.pretrained and epoch < cfg.freeze_epochs))
        tr_loss, tr_acc, _ = run_epoch(model, train_loader, criterion, device, optimizer, scheduler, scaler)
        va_loss, va_acc, va_f1 = run_epoch(model, val_loader, criterion, device)
        history.append({"epoch": epoch + 1, "train_loss": tr_loss, "train_acc": tr_acc,
                        "val_loss": va_loss, "val_acc": va_acc, "val_f1": va_f1})
        if va_f1 > best:
            best = va_f1
            torch.save(model.state_dict(), path)
        if verbose:
            print(f"epoha {epoch + 1:2d}/{cfg.epochs}  train loss {tr_loss:.3f}  "
                  f"val loss {va_loss:.3f}  val acc {va_acc:.3f}  val F1 {va_f1:.3f}")
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model.eval(), history


def weights_path(cfg: Config, seed: int) -> Path:
    return Path(cfg.runs_dir) / f"exp1_{cfg.variant}" / f"seed{seed}" / "weights" / "best.pt"


def _training_config(cfg: Config) -> dict:
    skip = {"runs_dir", "data_root", "workers", "min_score", "nms_iou"}
    return {k: v for k, v in asdict(cfg).items() if k not in skip}


def train_or_load(train_data, val_data, cfg: Config, seed: int = 0, overwrite: bool = False, verbose: bool = True):
    """Trenira ili učitava već sačuvan model (Colab sesija se može prekinuti). Vraća (model, zapis)."""
    weights = weights_path(cfg, seed)
    log = weights.parent.parent / "training.json"
    if log.exists() and weights.exists() and not overwrite:
        record = json.loads(log.read_text())
        if record["config"] != _training_config(cfg):
            raise ValueError(f"{log}: sačuvani model ima drugu konfiguraciju. Postavi OVERWRITE = True.")
        device = get_device()
        model = build_model(pretrained=False).to(device)
        model.load_state_dict(torch.load(weights, map_location=device, weights_only=True))
        print(f"učitan sačuvani model: {weights}")
        return model.eval(), record

    start = time.time()
    model, history = train_model(train_data, val_data, cfg, seed, verbose)
    record = {"config": _training_config(cfg), "seed": seed, "seconds": round(time.time() - start, 1),
              "history": history}
    log.write_text(json.dumps(record, indent=2))
    return model, record
