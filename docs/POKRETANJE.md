# Kako pokrenuti sve što smo radili

Ovaj vodič vodi korak po korak od praznog računara do svih rezultata. Dio za zajedničku evaluaciju i eksperiment 3 je potpun; za ostale eksperimente svaki nosilac dopunjava svoj odjeljak (označeno **[dopuniti]**).

## 1. Šta je gdje

| Šta | Gdje | Veličina |
|---|---|---|
| Kod, notebookovi, dokumentacija, testovi | GitHub repozitorij | mali |
| `results/results.csv`: **svi rezultati** (varijanta, seed, skup, mAP, P, R, F1, vrijeme, hardver, commit) | repozitorij | oko 3 KB |
| `results/robustness_exp3_summary.csv`: rezultati robusnosti (prosjek ± odstupanje preko seedova) | repozitorij | oko 4 KB |
| `results/figures/exp3/`: grafikoni eksperimenta 3 za izvještaj i poster (svaki eksperiment ima svoj podfolder u `results/figures/`) | repozitorij | oko 1 MB |
| Težine modela (`best.pt`), predikcije po slici, analize grešaka sa slikama, krive treniranja | Google Drive: **https://drive.google.com/drive/folders/17yWHl91H85XOvYfQihRyCDrlnpBDEK_6?usp=sharing** | oko 100 MB samo za eksperiment 3 |
| Dataset DeepPCB | nije ni u repozitoriju ni na Driveu; svako ga preuzima skriptom `scripts/download_data.py` (licenca samo za istraživanje) | 134 MB |

Struktura na Driveu (`circuitvision/`):

```
runs/exp3_<varijanta>/seed<N>/weights/best.pt      težine modela (i results.png, args.yaml, krive treniranja)
results/exp3_<varijanta>/seed<N>/                  predictions_val.json, predictions_test.json, analysis*/ (matrica konfuzije, errors/)
results/robustness_exp3/                           robustness_exp3_<varijanta>_seed<N>.csv, robustness_exp3_summary.{md,csv,png}
results/sensitivity_44000020/                      analiza osjetljivosti (cijeli test skup naspram skupa bez slike 44000020)
```

`<varijanta>` je `yolo_baseline`, `yolo_template_ttd`, `yolo_template_tt` ili `yolo_template_d`.

## 2. Okruženje

**Lokalno** (podaci, testovi, evaluacija, grafikoni; bez GPU-a):

```bash
git clone https://github.com/bmasovic1/MPVI-CircuitVision
cd MPVI-CircuitVision
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt                 # sve što projekat koristi
# za testove eksperimenta 3 i grafikone je dovoljno: numpy pillow matplotlib pytest
python scripts/download_data.py                          # preuzima DeepPCB u data/
python -m src.data.to_yolo                               # pravi data/yolo (train/val/test, podjela po grupama, seed 42)
python -m src.evaluation.check_fake                      # mora ispisati SVE PROVJERE PROŠLE
python -m pytest src/experiment_3_yolo_template/tests    # testovi eksperimenta 3
```

**Google Colab** (treniranje i robustnost; Runtime → Change runtime type → T4 GPU). Notebookovi se otvaraju iz GitHuba (File → Open notebook → GitHub). Prva ćelija povezuje Drive, druga kloni repozitorij i **provjerava da je aktivna prava grana i ispisuje commit**, treća instalira `ultralytics` (istu verziju kao u treningu, 8.4.204) i provjerava GPU, a četvrta preuzima podatke.

## 3. Zajednička evaluacija (svi eksperimenti)

Svaki model upisuje predikcije u formatu iz [`FORMAT.md`](FORMAT.md), a evaluacija ne zna ništa o modelima:

```bash
python -m src.evaluation.evaluate --pred <predictions_val.json> --split val                 # metrike jednog modela
python -m src.evaluation.evaluate --pred <predictions_test.json> --split test --exclude 44000020   # bez jedne slike
python -m src.evaluation.analysis --pred <predictions_val.json> --split val --out <folder>   # matrica konfuzije, zamjene klasa, slike s greškama
python -m src.evaluation.compare table --split test --out results --plots-out results/figures/exp3 --experiment exp3   # tabela i grafikoni iz results.csv
python -m src.evaluation.compare table --split val --out results --plots-out results/figures/exp3 --experiment exp3
```

`compare table` piše tabelu `comparison_<skup>.md` u `--out` i grafikone `comparison_map`, `comparison_metrics`, `comparison_seeds` i `comparison_speed` (po skupu) u `--plots-out`. U repozitoriju (`results/figures/exp3/`) čuvamo `comparison_metrics`, `comparison_seeds`, `comparison_speed` i `robustness_exp3`; `comparison_map` je sadržan u `comparison_metrics`. Opcija `--experiment` uzima samo redove jednog eksperimenta; bez nje se porede svi eksperimenti iz `results.csv`, a takvo zajedničko poređenje se sprema u `results/figures/`.

## 4. Eksperiment 3: YOLO s referentnom slikom (Berin Mašović)

Svi koraci se vrte u Colab notebookovima (ćelije 1 do 4 su zajedničke). Trening jednog seeda traje oko pola sata na T4.

| Korak | Notebook | Šta mijenjaš | Rezultat |
|---|---|---|---|
| 1. baseline | `02_yolo_baseline_colab.ipynb` | `SEEDS = '0'`, zatim `'1'`, `'2'` | težine i predikcije za `yolo_baseline` |
| 2. ttd | `03_yolo_template_colab.ipynb` | `MODE = 'ttd'`, `SEEDS` kao gore | `yolo_template_ttd` |
| 3. ablacija | isti notebook | `MODE = 'tt'`, pa `'d'` | `yolo_template_tt`, `yolo_template_d` |
| 4. robustnost i osjetljivost | `04_robustness_colab.ipynb` | `VARIANTS = 'tt baseline ttd'` | CSV-ovi, graf i tabele na Driveu |

Svaki trening dopisuje redove u `results/results.csv` (po jedan za val i za test). Poslije svake sesije se `results/` kopira na Drive (posljednja ćelija). **Ne pokreći dvije sesije istovremeno**, jer jedna prepisuje `results.csv` drugoj. Skripta odbija prepisati postojeće težine bez `--overwrite`; novi eksperiment (npr. druga rezolucija) se pokreće s `--tag`.

Isto iz komandne linije (na računaru s GPU-om, umjesto notebooka):

```bash
python -m src.experiment_3_yolo_template.yolo_baseline run --model yolov8n.pt --seeds 0 1 2 --epochs 100 --imgsz 640 \
    --project runs/exp3_yolo_baseline --splits val test
python -m src.experiment_3_yolo_template.yolo_template run --mode ttd --model yolov8n.pt --seeds 0 1 2 --epochs 100 --imgsz 640 \
    --project runs/exp3_yolo_template_ttd --splits val test          # isto za --mode tt i --mode d
python -m src.experiment_3_yolo_template.robustness_exp3 run --variants tt baseline ttd --seeds 0 1 2 \
    --runs-dir runs --out results/robustness_exp3 --results-csv results/results.csv
python -m src.experiment_3_yolo_template.robustness_exp3 summary --variants baseline tt ttd --out results/robustness_exp3
python -m src.experiment_3_yolo_template.sensitivity --results-dir results --out results/sensitivity_44000020
```

Grafikon robustnosti se iz sažetka crta bez GPU-a:

```bash
python -m src.experiment_3_yolo_template.robustness_exp3 plot --summary-csv results/robustness_exp3_summary.csv \
    --out results/figures/exp3/robustness_exp3.png
```

Robustnost je ispitana za `baseline`, `tt` i `ttd`; varijanta `d` nije obuhvaćena tom analizom. Koraci robustnosti i osjetljivosti ne treniraju ništa: učitavaju težine i predikcije koje su već nastale u koracima 1 do 3. Robustnost za 9 modela traje oko 1 do 2 sata na T4. Svaki model provjerava da "clean" rezultat odgovara `results.csv` (razlika najviše 0.005); ako piše UPOZORENJE, rezultati robusnosti se ne tumače.

## 5. Eksperimenti 1, 2 i 4

### Eksperiment 1: OpenCV + ResNet-18 (Nedim Džindo)

OpenCV nalazi kandidate (binarizacija, poravnanje s templateom, razlika, morfologija), a ResNet-18 ih razvrstava u pozadinu i 6 klasa. Sve se vrti iz jednog notebooka, `notebooks/01_resnet18_colab.ipynb` (Colab, T4 GPU), u 8 koraka koji se izvršavaju redom (*Runtime → Run all*).

| Postavka u prvoj ćeliji | Značenje |
|---|---|
| `QUICK = True` | brza proba cijelog toka (2 epohe, 1 seed) u privremeni folder; `results/results.csv` i Drive se ne diraju |
| `QUICK = False` | pravi rezultati: 3 seeda, obje varijante (`resnet18_template`, `resnet18_test`) |
| `RUN_TEST = True` | dodaje test skup, robusnost na testu i analizu bez slike `44000020`; uključiti tek kad su hiperparametri konačni |
| `OVERWRITE = True` | trenira ponovo iako težine već postoje na Driveu |
| `DRIVE_LINK` | dijeljeni link na Drive folder, upisuje se u dokumentaciju |
| `BRANCH` | grana s koje se klonira kod; poslije spajanja u `main` postaviti `"main"` |

Sačuvane težine se ponovo učitavaju, pa se `RUN_TEST = True` poslije validacije ne trenira iznova.

**U repozitoriju:** redovi `exp1` u `results/results.csv` (upisuje ih `compare add`), `results/exp1_*.csv`, `results/robustness_exp1_summary.csv`, `results/figures/exp1/`.

**Na Driveu:** [dopuniti link na Drive za eksperiment 1]

```
circuitvision/runs/exp1_<varijanta>/seed<N>/weights/best.pt   težine i training.json (konfiguracija, vrijeme treniranja, krive)
circuitvision/results/exp1_<varijanta>/seed<N>/               predictions_*.json, analysis_*/ (matrica konfuzije, errors/)
circuitvision/results/robustness_exp1/                        CSV po modelu i seedu, tabela sažetka
```

Testovi bez GPU-a: `python -m pytest src/experiment_1_resnet/tests`.

Vrijeme po slici eksperimenta 1 uključuje cijeli OpenCV dio (na CPU-u) i klasifikaciju isječaka, pa nije direktno uporedivo s brojkom koja mjeri samo mrežu.

**[dopuniti: eksperiment 2, Faster R-CNN, nosilac Yahia Aissa Elhattab]**

**[dopuniti: eksperiment 4, RT-DETR, nosilac Asmir Prašović]**

Svaki eksperiment upisuje isti format predikcija i redove u isti `results/results.csv`, pa ga zajednička evaluacija iz odjeljka 3 poredi bez izmjena.

## 6. Provjera da sve radi

```bash
python -m src.evaluation.check_fake                      # evaluacija na lažnim predikcijama s poznatim rezultatom
python -m pytest src/experiment_3_yolo_template/tests    # 32 test bez GPU-a (kanali, zaštita od prepisivanja, robustnost, grafikoni)
```
