"""Demo aplikacija: jedna PCB slika + template -> detekcije sva 4 eksperimenta (seed 0, varijante s templateom).

Iz korijena projekta (na Colabu to radi notebooks/08_demo_colab.ipynb):
    python demo/app.py --provjera   # preuzme težine i provjeri modele na slikama iz demo/primjeri
    python demo/app.py --share      # pokrene aplikaciju i ispiše javni gradio.live link

Težine se preuzimaju s javnih Drive foldera tima u runs/demo/ (oko 290 MB), samo prvi put.
"""
import argparse
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.deeppcb import NAMES, read_ann  # noqa: E402

WEIGHTS_DIR = ROOT / "runs" / "demo"
EXAMPLES_DIR = ROOT / "demo" / "primjeri"
SIZE = 640  # modeli su trenirani na slikama 640x640
SCALE = 2  # uvećanje slike s rezultatom, da se natpisi mogu čitati
DEFAULT_CONF = 0.25  # isti prag kao u zajedničkoj evaluaciji
MIN_CHECK_F1 = 0.85  # svi modeli na test skupu imaju F1 iznad 0.96
COLORS = {1: "#e6194b", 2: "#0072ff", 3: "#1a9c3c", 4: "#e07b00", 5: "#a020c0", 6: "#00909e"}

# (putanja u runs/demo, ID fajla na Driveu, veličina u bajtovima)
FILES = [
    ("exp1/best.pt", "1o_YboLshbs0W_6p-YAN7wh3qyCTfhbyM", 44792843),
    ("exp2/model_final.pth", "1QuYjTN6d8FrAU25JqafZT-BMVzWXq5cs", 173508159),
    ("exp2/config.json", "1mqGYywDvvir0_qgA7Kl-ug3IpgD-EoOT", 311),
    ("exp3/best.pt", "1nCd1T2qMWoYeSw3G2DK_gTNaRGxDpeeA", 6515434),
    ("exp4/best.pt", "10MY_Q0dZyOBFKGDAUqY8kiXCRh4VpCXt", 66239421),
]


# ----------------------------------------------------------------------------- težine i modeli

def download_file(entry):
    import gdown

    name, file_id, size = entry
    path = WEIGHTS_DIR / name
    if path.exists() and path.stat().st_size == size:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    reason = "nepotpun fajl"
    try:
        gdown.download(id=file_id, output=str(part), quiet=True)
    except Exception as e:
        reason = str(e)
    if not part.exists() or part.stat().st_size != size:
        raise RuntimeError(f"Preuzimanje nije uspjelo: {name} ({reason}). Preuzmi ga ručno s "
                           f"https://drive.google.com/file/d/{file_id}/view i stavi u {path}")
    part.replace(path)


def download_weights():
    print("Preuzimam težine s Drivea ...", flush=True)
    with ThreadPoolExecutor(len(FILES)) as pool:
        list(pool.map(download_file, FILES))


def load_exp1(device):
    import torch

    from src.experiment_1_resnet.config import Config
    from src.experiment_1_resnet.model import build_model
    from src.experiment_1_resnet.predict import Detector

    model = build_model(pretrained=False)
    model.load_state_dict(torch.load(WEIGHTS_DIR / "exp1/best.pt", map_location=device, weights_only=True))
    return Detector(model.to(device), Config(input_mode="template")).predict


def load_exp2(device):
    import torch

    from src.experiment_2_faster_rcnn.dataset import make_input
    from src.experiment_2_faster_rcnn.predict import load_trained_model

    model, input_mode = load_trained_model(WEIGHTS_DIR / "exp2/model_final.pth", device)
    if input_mode != "template":
        raise ValueError(f"exp2: očekivan model s templateom, a config.json kaže {input_mode!r}")

    @torch.no_grad()
    def predict(test, temp):
        x = make_input(test.astype(np.float32) / 255, temp.astype(np.float32) / 255, input_mode)
        out = model([x.to(device)])[0]
        return tuple(out[k].cpu().numpy() for k in ("boxes", "scores", "labels"))

    return predict


def load_exp3(device):
    from src.experiment_3_yolo_template.robustness_exp3 import make_predict_fn

    predict = make_predict_fn(WEIGHTS_DIR / "exp3/best.pt", "ttd", device=device)
    return lambda test, temp: predict(test, temp, "demo")


def load_exp4(device):
    from src.experiment_4_rtdetr.robustness_exp4 import make_predict_fn

    predict = make_predict_fn(WEIGHTS_DIR / "exp4/best.pt", "ttd", device=device)
    return lambda test, temp: predict(test, temp, "demo")


LOADERS = {
    "1. OpenCV + ResNet-18": load_exp1,
    "2. Faster R-CNN": load_exp2,
    "3. YOLOv8n": load_exp3,
    "4. RT-DETR-L": load_exp4,
}


def load_models():
    import torch

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"Učitavam modele ({device}) ...", flush=True)
    models = {name: load(device) for name, load in LOADERS.items()}
    test, temp, _ = example_paths()[0]
    run_models(models, to_gray(Image.open(test)), to_gray(Image.open(temp)))  # prvi prolaz je spor, pa se radi unaprijed
    return models


# ----------------------------------------------------------------------------- detekcija i prikaz

def example_paths():
    """[(test, template, anotacija)] iz demo/primjeri."""
    return [(p, p.with_name(p.name.replace("_test", "_temp")), p.with_name(p.name.replace("_test.jpg", ".txt")))
            for p in sorted(EXAMPLES_DIR.glob("*_test.jpg"))]


def to_gray(img):
    img = img.convert("L")
    return np.array(img if img.size == (SIZE, SIZE) else img.resize((SIZE, SIZE), Image.BILINEAR))


def run_models(models, test, temp):
    """{model: (boxes, scores, cls, ms)}; vrijeme uključuje pripremu ulaza."""
    results = {}
    for name, predict in models.items():
        start = time.perf_counter()
        boxes, scores, cls = predict(test, temp)
        results[name] = (boxes, scores, cls, (time.perf_counter() - start) * 1000)
    return results


def draw(test, boxes, scores, cls):
    img = Image.fromarray(test).convert("RGB").resize((SIZE * SCALE, SIZE * SCALE), Image.NEAREST)
    d = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=22)
    for box, score, c in zip(boxes, scores, cls):
        x1, y1, x2, y2 = (float(v) * SCALE for v in box)
        d.rectangle([x1, y1, x2, y2], outline=COLORS[int(c)], width=4)
        text = f"{NAMES[int(c)]} {score:.2f}"
        w = d.textlength(text, font=font) + 8
        tx = max(0, min(x1, SIZE * SCALE - w))
        ty = y1 - 28 if y1 >= 28 else min(y2, SIZE * SCALE - 28)
        d.rectangle([tx, ty, tx + w, ty + 28], fill=COLORS[int(c)])
        d.text((tx + 4, ty + 1), text, fill="white", font=font)
    return img


def render(state, conf):
    """Slike i tabele za zadani prag; modeli se ne pokreću ponovo."""
    if state is None:
        return [None] * len(LOADERS) + [None, None]
    test, results = state
    images, summary, details = [], [], []
    for name, (boxes, scores, cls, ms) in results.items():
        keep = np.flatnonzero(scores >= conf)
        keep = keep[np.argsort(-scores[keep])]
        images.append(draw(test, boxes[keep], scores[keep], cls[keep]))
        counts = Counter(int(c) for c in cls[keep])
        types = ", ".join(f"{NAMES[c]}: {n}" for c, n in sorted(counts.items()))
        summary.append([name, len(keep), types or "nema defekata", round(ms, 1)])
        details += [[name, NAMES[int(cls[i])], round(float(scores[i]), 3),
                     ", ".join(str(int(round(float(v)))) for v in boxes[i])] for i in keep]
    return images + [summary, details]


# ----------------------------------------------------------------------------- provjera i aplikacija

def check(models):
    """Poredi modele s anotacijama primjera; vraća True ako su svi iznad MIN_CHECK_F1."""
    from src.evaluation.metrics import evaluate

    gts, preds = {}, {name: {} for name in models}
    for test, temp, ann in example_paths():
        rows = read_ann(ann)
        gts[ann.stem] = (np.array([r[:4] for r in rows], float), np.array([r[4] for r in rows], int))
        results = run_models(models, to_gray(Image.open(test)), to_gray(Image.open(temp)))
        for name, (boxes, scores, cls, _) in results.items():
            preds[name][ann.stem] = (boxes, scores, cls)
    print(f"\nProvjera na {len(gts)} primjera (prag {DEFAULT_CONF}, IoU 0.5):")
    ok = True
    for name, p in preds.items():
        r = evaluate(gts, p, conf=DEFAULT_CONF)["iou50"]
        good = r["f1"] >= MIN_CHECK_F1
        ok &= good
        print(f"  {name:24s} P {r['precision']:.3f}  R {r['recall']:.3f}  F1 {r['f1']:.3f}  {'OK' if good else 'PROBLEM'}")
    return ok


def build_app(models):
    import gradio as gr

    def detect(test, temp, conf):
        if test is None or temp is None:
            raise gr.Error("Potrebne su obje slike: slika ploče i template.")
        if test.size != temp.size:
            raise gr.Error(f"Slike moraju biti istih dimenzija (slika {test.size}, template {temp.size}).")
        if test.size != (SIZE, SIZE):
            gr.Warning(f"Slike su skalirane na {SIZE}x{SIZE}; modeli su trenirani na DeepPCB slikama te veličine.")
        test = to_gray(test)
        state = (test, run_models(models, test, to_gray(temp)))
        return [state, *render(state, conf)]

    with gr.Blocks(title="CircuitVision demo") as app:
        gr.Markdown("# CircuitVision: detekcija defekata na štampanim pločama\n"
                    "Učitaj sliku ploče i njen ispravan template (ili klikni primjer), pa pritisni **Detektuj**. "
                    "Modeli su trenirani na DeepPCB skupu: crno-bijele, poravnate slike 640x640.")
        with gr.Row():
            test = gr.Image(label="Slika ploče (_test)", type="pil", image_mode="L", height=320)
            temp = gr.Image(label="Template, ispravna ploča (_temp)", type="pil", image_mode="L", height=320)
        gr.Examples([[str(t), str(p)] for t, p, _ in example_paths()], inputs=[test, temp],
                    label="Primjeri (DeepPCB test skup, nisu korišteni u treningu)")
        conf = gr.Slider(0.05, 0.95, value=DEFAULT_CONF, step=0.05, label="Prag pouzdanosti")
        button = gr.Button("Detektuj", variant="primary")
        names, images = list(LOADERS), []
        for i in range(0, len(names), 2):
            with gr.Row():
                images += [gr.Image(label=n, type="pil", format="png", interactive=False) for n in names[i:i + 2]]
        summary = gr.Dataframe(headers=["Model", "Broj defekata", "Po tipu", "Vrijeme (ms)"], label="Sažetak",
                               interactive=False)
        with gr.Accordion("Sve detekcije", open=False):
            details = gr.Dataframe(headers=["Model", "Tip", "Pouzdanost", "Box (x1, y1, x2, y2)"], interactive=False)
        state = gr.State()
        outputs = [*images, summary, details]
        button.click(detect, [test, temp, conf], [state, *outputs])
        conf.release(render, [state, conf], outputs)
    return app


def main():
    p = argparse.ArgumentParser(description="CircuitVision demo")
    p.add_argument("--share", action="store_true", help="javni gradio.live link (potrebno na Colabu)")
    p.add_argument("--provjera", action="store_true", help="samo provjeri modele na primjerima, bez aplikacije")
    args = p.parse_args()

    download_weights()
    models = load_models()
    if args.provjera:
        sys.exit(0 if check(models) else 1)
    build_app(models).launch(share=args.share)


if __name__ == "__main__":
    main()
