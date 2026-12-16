"""DeepPCB u obliku koji očekuje torchvision Faster R-CNN.

Svaki uzorak je par (image, target):
- image:  float tensor (3, 640, 640), vrijednosti 0-1. Pretrained model (COCO) očekuje 3 kanala:
          input_mode='test'     testna slika ponovljena tri puta (slike su sive, binarne);
          input_mode='template' testna slika, ispravna (template) slika i njihova apsolutna razlika.
- target: dict s ključevima
          boxes    float tensor (N, 4), pikseli originalne slike, (x1, y1, x2, y2)
          labels   int64 tensor (N,), klase 1-6 kao u DeepPCB-u (0 je pozadina u torchvisionu)
          image_id string, npr. '20085000' (isti ID koji traži docs/FORMAT.md)

Split je isti kao za sve ostale eksperimente (src/evaluation/metrics.get_split_items, seed 42).
"""
import numpy as np
import torch
from PIL import Image

from src.data.deeppcb import DEFAULT_ROOT, NAMES, read_ann
from src.evaluation.metrics import get_split_items, image_id

INPUT_MODES = ("test", "template")


def load_gray(path):
    """Učitava sliku kao sivu (neke DeepPCB slike su u RGB modu, pa se normalizuje na 'L')."""
    return np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0


def make_input(test, temp, input_mode):
    """Ulaz modela (3, H, W) iz sivih slika (float numpy, 0-1).

    'test':     testna slika ponovljena tri puta (temp se ne koristi)
    'template': testna slika, template slika i njihova apsolutna razlika
    """
    test = torch.from_numpy(test)
    if input_mode == "template":
        temp = torch.from_numpy(temp)
        return torch.stack([test, temp, (test - temp).abs()])
    return test.unsqueeze(0).repeat(3, 1, 1)


class DeepPCBDetection(torch.utils.data.Dataset):
    """Testne slike DeepPCB-a s anotacijama, za split 'train', 'val' ili 'test'.

    transforms: opcionalna funkcija (image, target) -> (image, target), npr. augmentacija.
    input_mode: 'test' (samo testna slika) ili 'template' (test, template i razlika).
    """

    def __init__(self, split="train", root=DEFAULT_ROOT, transforms=None, input_mode="test"):
        if input_mode not in INPUT_MODES:
            raise ValueError(f"input_mode mora biti jedan od {INPUT_MODES}, a ne {input_mode!r}")
        self.items = get_split_items(split, root)
        self.transforms = transforms
        self.input_mode = input_mode

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        item = self.items[idx]
        temp = load_gray(item["temp"]) if self.input_mode == "template" else None
        image = make_input(load_gray(item["test"]), temp, self.input_mode)

        rows = read_ann(item["ann"])
        boxes = torch.tensor([r[:4] for r in rows], dtype=torch.float32).reshape(-1, 4)
        labels = torch.tensor([r[4] for r in rows], dtype=torch.int64)
        target = {"boxes": boxes, "labels": labels, "image_id": image_id(item)}

        if self.transforms is not None:
            image, target = self.transforms(image, target)
        return image, target


class RandomFlip:
    """Augmentacija za trening: nasumično okretanje lijevo-desno i gore-dolje.

    Okretanje ne mijenja tip defekta (prekid ostaje prekid), pa je bezopasno za PCB.
    Boxovi se preračunavaju: kod okretanja lijevo-desno novi x1 = W - stari x2, novi x2 = W - stari x1
    (analogno za y kod okretanja gore-dolje). Koristi se samo za trening, ne za val/test.

    p_horizontal / p_vertical: vjerovatnoća okretanja (1.0 = uvijek, korisno za provjeru).
    """

    def __init__(self, p_horizontal=0.5, p_vertical=0.5):
        self.p_horizontal = p_horizontal
        self.p_vertical = p_vertical

    def __call__(self, image, target):
        _, h, w = image.shape
        boxes = target["boxes"].clone()
        if torch.rand(1).item() < self.p_horizontal:
            image = image.flip(-1)  # zadnja os = širina
            boxes[:, [0, 2]] = w - boxes[:, [2, 0]]
        if torch.rand(1).item() < self.p_vertical:
            image = image.flip(-2)  # predzadnja os = visina
            boxes[:, [1, 3]] = h - boxes[:, [3, 1]]
        return image, {**target, "boxes": boxes}


def collate_fn(batch):
    """Slike u batchu se ne slažu u jedan tensor (različit broj boxova), nego ostaju liste."""
    return tuple(zip(*batch))


def show_sample(image, target, ax=None):
    """Crta uzorak iz DeepPCBDetection (za provjeru da boxovi stoje na defektima)."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    if ax is None:
        _, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(image[0].numpy(), cmap="gray")
    for (x1, y1, x2, y2), lab in zip(target["boxes"].tolist(), target["labels"].tolist()):
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor="red", linewidth=2))
        ax.text(x1, y1 - 3, NAMES[lab], color="red", fontsize=9, fontweight="bold")
    ax.set_title(f"{target['image_id']}  ({len(target['labels'])} defekata)")
    ax.axis("off")
    return ax
