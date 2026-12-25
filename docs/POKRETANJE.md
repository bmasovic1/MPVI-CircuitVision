# Kako pokrenuti sve što smo radili

Ovaj vodič vodi korak po korak od praznog računara do svih rezultata. Dio za zajedničku evaluaciju i eksperimente 1, 2, 3 i 4 je potpun.

## 1. Šta je gdje

| Šta | Gdje | Veličina |
|---|---|---|
| Kod, notebookovi, dokumentacija, testovi | GitHub repozitorij | mali |
| `results/results.csv`: **svi rezultati** (varijanta, seed, skup, mAP, P, R, F1, vrijeme, hardver, commit) | repozitorij | oko 3 KB |
| `results/exp3/robustness_summary.csv`: rezultati robusnosti (prosjek ± odstupanje preko seedova) | repozitorij | oko 4 KB |
| `results/exp2/robustness_summary.csv`: rezultati robusnosti eksperimenta 2 (prosjek ± odstupanje preko seedova) | repozitorij | oko 4 KB |
| `results/exp2/`: predikcije eksperimenta 2 na validaciji (`predictions_val.json`) i robusnost po seedovima (`robustness/`) | repozitorij | oko 400 KB |
| `results/exp1/*.csv`: eksperiment 1 (recall OpenCV koraka, tok treniranja, osjetljivost na sliku `44000020`) i `results/exp1/robustness_summary.csv`: robustnost eksperimenta 1 | repozitorij | oko 25 KB |
| `results/exp1/figures/`: grafikoni eksperimenta 1 (poređenje, robustnost, matrice konfuzije, krive treniranja, primjeri OpenCV koraka) | repozitorij | oko 1.4 MB |
| `results/exp3/figures/`: grafikoni eksperimenta 3 za izvještaj i poster (svaki eksperiment ima svoj folder `results/<eksperiment>/`) | repozitorij | oko 1 MB |
| `results/exp2/figures/`: graf robusnosti eksperimenta 2 (`robustness_exp2.png`) | repozitorij | oko 80 KB |
| `results/exp4/robustness_summary.csv`: robusnost eksperimenta 4 (prosjek ± odstupanje preko seedova) i `results/exp4/robustness/`: po seedovima | repozitorij | oko 40 KB |
| `results/exp4/sensitivity_44000020.csv`: eksperiment 4, test skup s cijelom slikom `44000020` i bez nje | repozitorij | manje od 1 KB |
| `results/exp4/figures/`: grafikoni eksperimenta 4 (poređenje, matrice konfuzije, primjeri grešaka, robustnost, krive treniranja) | repozitorij | oko 3 MB |
| `results/comparison/`: zajedničko poređenje sva četiri eksperimenta | repozitorij | oko 1 MB |
| Eksperiment 2: težine modela (`model_final.pth`), predikcije po slici, analize grešaka, robusnost | Google Drive (zaseban folder): **https://drive.google.com/drive/folders/1jdwBfb-q650OUElFqp5N68EJ4mKSL4Ue?usp=sharing** | 6 modela |
| Eksperiment 3: težine modela (`best.pt`), predikcije po slici, analize grešaka sa slikama, krive treniranja | Google Drive: **https://drive.google.com/drive/folders/17yWHl91H85XOvYfQihRyCDrlnpBDEK_6?usp=sharing** | oko 100 MB samo za eksperiment 3 |
| Eksperiment 1: težine modela (`best.pt`), predikcije po slici, analize grešaka sa slikama | Google Drive (zaseban folder): **https://drive.google.com/drive/folders/1vP5VdSzTI3uP4tYB6Bbm89S4nDtSIRdf?usp=sharing** | oko 270 MB samo težine (6 modela), uz predikcije i slike grešaka |
| Eksperiment 4: težine modela (`best.pt`), predikcije po slici, krive treniranja | Google Drive (zaseban folder): **https://drive.google.com/drive/folders/1YOYQU9bU6BOeHokmQpvjSk1iqG29z2E4?usp=sharing** | oko 66 MB po modelu (6 modela) |
| Dataset DeepPCB | nije ni u repozitoriju ni na Driveu; svako ga preuzima skriptom `scripts/download_data.py` (licenca samo za istraživanje) | 134 MB |

Struktura na Driveu (`circuitvision/`):

```
runs/exp3_<varijanta>/seed<N>/weights/best.pt      težine modela (i results.png, args.yaml, krive treniranja)
results/exp3_<varijanta>/seed<N>/                  predictions_val.json, predictions_test.json, analysis*/ (matrica konfuzije, errors/)
results/robustness_exp3/                           robustness_exp3_<varijanta>_seed<N>.csv, robustness_exp3_summary.{md,csv,png}
results/sensitivity_44000020/                      analiza osjetljivosti (cijeli test skup naspram skupa bez slike 44000020)
```

`<varijanta>` je `yolo_baseline`, `yolo_template_ttd`, `yolo_template_tt` ili `yolo_template_d`.

Eksperiment 2 (Faster R-CNN) ima svoj folder `exp2/` na Driveu (link u tabeli iznad):

```
exp2/<model>/              model_final.pth (težine), last.pth (checkpoint za nastavak), config.json, log.csv, timing.json,
                           predictions_val.json, predictions_test.json, analysis_val/ (matrica konfuzije, errors/)
exp2/robustness_test/      robustness_exp2_<varijanta>_seed<N>.csv, robustness_exp2_summary.csv, robustness_exp2.png
```

`<model>` je `run1`, `run1_seed1`, `run1_seed2` (varijanta `faster_rcnn`, samo test slika) ili `template1`, `template1_seed1`, `template1_seed2` (varijanta `faster_rcnn_template`).

Eksperiment 4 (RT-DETR) ima svoj `circuitvision/` folder na Driveu (link u tabeli iznad):

```
runs/exp4_<varijanta>/seed<N>/weights/best.pt     težine, train_info.json (trajanje, GPU memorija), results.csv (krive treniranja)
results/exp4_<varijanta>/seed<N>/                  predictions_val.json, predictions_test.json
results/results_exp4.csv                           redovi koje trening dopisuje (kopiraju se u results/results.csv)
results/robustness_exp4/                           robustness_exp4_<varijanta>_seed<N>.csv, robustness_exp4_summary.{md,csv,png}
results/sensitivity_exp4/                          sensitivity_44000020.{md,csv}
```

`<varijanta>` je `rtdetr` (samo test slika) ili `rtdetr_template_ttd` (test, template i razlika).

Eksperiment 1 (OpenCV + ResNet-18) ima svoj `circuitvision/` folder na Driveu (link u tabeli iznad):

```
runs/exp1_<varijanta>/seed<N>/weights/best.pt     težine i training.json (konfiguracija, trajanje, krive treniranja)
results/exp1_<varijanta>/seed<N>/                  predictions_val.json, predictions_test.json, analysis_val/, analysis_test/ (matrica konfuzije, errors/)
results/robustness_exp1/                           robustness_exp1_<varijanta>_<skup>_seed<N>.csv, sažetak
```

`<varijanta>` je `resnet18_template` ili `resnet18_test` (isti OpenCV korak, mreža vidi test + template + razliku, odnosno samo testni isječak).

**Napomena o notebookovima.** Notebookovi su pisani za raniju strukturu `results/`. Ono što naprave treba ručno prebaciti u
`results/<eksperiment>/`. Notebook 01 pri pokretanju prepisuje kod eksperimenta 1 starom verzijom (te izmjene ne commitovati),
a u notebooku 07 putanju `results/robustness_exp3_summary.csv` treba zamijeniti s `results/exp3/robustness_summary.csv`.

## Grafikoni iz sačuvanih predikcija

`scripts/make_figures.py` iz predikcija jednog modela pravi slike s istim imenima za sva četiri eksperimenta, bez ponovnog
treniranja. Treba dataset (`python scripts/download_data.py`) i `predictions_test.json` za **seed 0**, preuzet s Drivea.

```text
python -m scripts.make_figures --exp exp3 --variant yolo_baseline --pred <put>/predictions_test.json
```

`--variant` je ime varijante kao u `results/results.csv`. U `results/<exp>/figures/` nastaju:

| Fajl | Sadržaj |
|---|---|
| `confusion_matrix_<varijanta>_test.png` | matrica konfuzije |
| `per_class_pr_<varijanta>_test.png` | AP i precision-recall po klasama |
| `errors_<varijanta>_<slika>.png` | detekcije na slikama 12000085, 90100011 i 90100012 |

Skripta stane ako se mAP@0.5 iz predikcija ne slaže s `results.csv` (druga varijanta, seed ili skup). Postojeće slike ne
prepisuje, osim uz `--overwrite`.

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
python -m pytest src/experiment_2_faster_rcnn/tests     # testovi eksperimenta 2 (trebaju torch i torchvision)
python -m pytest src/experiment_4_rtdetr/tests          # testovi eksperimenta 4 (bez GPU-a)
```

**Google Colab** (treniranje i robustnost; Runtime → Change runtime type → T4 GPU). Notebookovi se otvaraju iz GitHuba (File → Open notebook → GitHub). Prva ćelija povezuje Drive, druga kloni repozitorij i **provjerava da je aktivna prava grana i ispisuje commit**, treća instalira `ultralytics` (istu verziju kao u treningu, 8.4.204) i provjerava GPU, a četvrta preuzima podatke.

## 3. Zajednička evaluacija (svi eksperimenti)

Svaki model upisuje predikcije u formatu iz [`FORMAT.md`](FORMAT.md), a evaluacija ne zna ništa o modelima:

```bash
python -m src.evaluation.evaluate --pred <predictions_val.json> --split val                 # metrike jednog modela
python -m src.evaluation.evaluate --pred <predictions_test.json> --split test --exclude 44000020   # bez jedne slike
python -m src.evaluation.analysis --pred <predictions_val.json> --split val --out <folder>   # matrica konfuzije, zamjene klasa, slike s greškama
python -m src.evaluation.compare table --split test --out results/exp3 --plots-out results/exp3/figures --experiment exp3   # tabela i grafikoni iz results.csv
python -m src.evaluation.compare table --split val --out results/exp3 --plots-out results/exp3/figures --experiment exp3
```

`compare table` piše tabelu `comparison_<skup>.md` u `--out` i grafikone `comparison_map`, `comparison_metrics`, `comparison_seeds` i `comparison_speed` (po skupu) u `--plots-out`. U repozitoriju (`results/exp3/figures/`) čuvamo `comparison_metrics`, `comparison_seeds`, `comparison_speed` i `robustness_exp3`; `comparison_map` je sadržan u `comparison_metrics`. Opcija `--experiment` uzima samo redove jednog eksperimenta; bez nje se porede svi eksperimenti iz `results.csv`, a takvo zajedničko poređenje se sprema u `results/comparison/`.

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
    --runs-dir runs --out results/exp3/robustness --results-csv results/results.csv
python -m src.experiment_3_yolo_template.robustness_exp3 summary --variants baseline tt ttd --out results/exp3/robustness
cp results/exp3/robustness/robustness_exp3_summary.csv results/exp3/robustness_summary.csv
python -m src.experiment_3_yolo_template.sensitivity --results-dir results --out results/exp3
```

Grafikon robustnosti se iz sažetka crta bez GPU-a:

```bash
python -m src.experiment_3_yolo_template.robustness_exp3 plot --summary-csv results/exp3/robustness_summary.csv \
    --out results/exp3/figures/robustness_exp3.png
```

Robustnost je ispitana za `baseline`, `tt` i `ttd`; varijanta `d` nije obuhvaćena tom analizom. Koraci robustnosti i osjetljivosti ne treniraju ništa: učitavaju težine i predikcije koje su već nastale u koracima 1 do 3. Robustnost za 9 modela traje oko 1 do 2 sata na T4. Svaki model provjerava da "clean" rezultat odgovara `results.csv` (razlika najviše 0.005); ako piše UPOZORENJE, rezultati robusnosti se ne tumače.

## 5. Eksperimenti 1, 2 i 4

### Eksperiment 1: OpenCV + ResNet-18 (Nedim Džindo)

Sve se vrti u notebooku `notebooks/01_resnet18_colab.ipynb` (T4 GPU) u 8 koraka koji se izvršavaju redom (Runtime → Run all). Notebook sam klonira repozitorij (grana `BRANCH`, na vrhu prve ćelije), preuzima podatke i spašava težine na Drive. Treniranje jednog modela (20 epoha) traje oko 11 minuta, a svih 6 oko sat vremena.

| Postavka u prvoj ćeliji | Značenje |
|---|---|
| `QUICK = True` | brza proba cijelog toka (2 epohe, 1 seed) u privremeni folder `quick_run/`; `results/results.csv` i Drive se ne diraju |
| `QUICK = False` | pravi rezultati: 3 seeda, obje varijante (`resnet18_template`, `resnet18_test`) |
| `RUN_TEST = True` | dodaje test skup, robusnost na testu i analizu bez slike `44000020`; uključiti tek kad su hiperparametri konačni |
| `OVERWRITE = True` | trenira ponovo iako težine već postoje na Driveu |
| `DRIVE_LINK` | dijeljeni link na Drive folder, upisuje se u dokumentaciju |
| `BRANCH` | grana repozitorija s koje se uzima kod (`main`) |

| Korak notebooka | Šta radi | Rezultat |
|---|---|---|
| 1. okruženje i podaci | Drive, repozitorij, DeepPCB | statistika skupa |
| 2. kod | snima module u `src/experiment_1_resnet/` | |
| 3. testovi | `pytest`, `check_fake`, probni prolaz na 16 slika | zaustavlja se ako nešto padne |
| 4. OpenCV analiza | recall kandidata, isječci | `results/exp1/opencv_recall.csv`, slike |
| 5. treniranje | 6 modela; sačuvani se samo učitavaju | `runs/exp1_<varijanta>/seed<N>/` na Driveu, `results/exp1/training.csv` |
| 6. validacija | predikcije, `compare add`, `compare table`, analiza grešaka | redovi u `results.csv`, `results/exp1/figures/` |
| 7. test i robustnost | isto na testu, 4 varijante robustnosti, osjetljivost | `results/exp1/robustness_summary.csv`, `results/exp1/sensitivity_44000020.csv` |
| 8. dokumentacija | upisuje rezultate u README i dnevnik, pravi ZIP | `exp1_za_repo.zip` |

Redovi u `results/results.csv` se upisuju zajedničkom komandom `compare add`; stari red istog modela se prije toga briše, pa ponovno pokretanje ne pravi duplikate. Kontrolne varijante robustnosti (`resnet18_template_noalign`, `resnet18_template_nobinarize`, jedan seed) isključuju poravnanje, odnosno binarizaciju, i ne ulaze u `results.csv`. Red `clean` svakog modela mora se poklopiti s test redom u `results.csv` (razlika najviše 0.005).

Vrijeme po slici eksperimenta 1 uključuje cijeli OpenCV dio (na CPU-u) i klasifikaciju isječaka, pa nije direktno uporedivo s brojkama ostalih eksperimenata koje mjere samo mrežu.

Testovi bez GPU-a: `python -m pytest src/experiment_1_resnet/tests`. Rezultati i tumačenje: [`EXPERIMENTS.md`](EXPERIMENTS.md).

Isto iz komandne linije (na računaru s GPU-om)

```bash
python -m src.experiment_1_resnet.run recall                     # recall OpenCV kandidata na validaciji (bez GPU-a, oko 10 s)
python -m src.experiment_1_resnet.run train --seeds 0 1 2        # 6 modela (2 ulaza x 3 seeda); postojeće težine učitava, ne trenira ponovo
python -m src.experiment_1_resnet.run evaluate --split val       # predikcije, redovi u results.csv, tabela, grafikoni, analiza grešaka
python -m src.experiment_1_resnet.run evaluate --split test      # isto na testu; tek kad su hiperparametri konačni
python -m src.experiment_1_resnet.run robustness --split test    # robusnost 4 varijante (uz noalign i nobinarize), sažetak i graf
python -m src.experiment_1_resnet.run sensitivity                # test bez slike 44000020 (traži predikcije na testu)
python -m src.experiment_1_resnet.run all --test                 # sve gore redom
python -m src.experiment_1_resnet.run all --quick                # brza proba (2 epohe, 1 seed, malo slika) u runs/quick_run/
```

Zajedničke opcije: `--seeds 0 1 2`, `--epochs 20`, `--overwrite` (trenira i računa ponovo iako rezultati postoje), `--results results` (CSV-ovi i grafikoni koji idu u repozitorij) i `--drive runs/exp1` (težine, predikcije po slici i slike grešaka; `runs/` je u `.gitignore`, a na Drive se kopira ručno). Komanda `evaluate` trenira modele kojih nema; ako težine postoje, samo ih učitava, ali se prekida s greškom ako su trenirane s drugom konfiguracijom (tada `--overwrite`). Za pravi tok prvo `evaluate --split val`, a `--split test` tek na kraju; robustnost se računa na skupu koji se navede (`--split`). Komandna linija ne mijenja `README.md` ni `EXPERIMENTS.md`: brojke se upisuju iz `results/results.csv` i CSV-ova u `results/exp1/`.

### Eksperiment 2: Faster R-CNN (Hatab Yahia-Aissa)

Sve se vrti u notebooku `notebooks/05_faster_rcnn_colab.ipynb` (T4 GPU). Ćelije 1 do 3 su zajedničke (Drive, repozitorij na grani `main`, GPU i podaci), a u ćeliji 4 se biraju `INPUT` (`'test'` ili `'template'`) i `SEED` (0, 1, 2). Trening jednog modela traje oko 40 minuta (24 epohe, oko 100 s po epohi).

| Korak | Šta mijenjaš | Rezultat (na Driveu, `exp2/<model>/`) |
|---|---|---|
| 1. samo test slika | `INPUT = 'test'`, `SEED = 0`, zatim 1 i 2 | `faster_rcnn`: `run1`, `run1_seed1`, `run1_seed2` |
| 2. test + template | `INPUT = 'template'`, `SEED` kao gore | `faster_rcnn_template`: `template1`, `template1_seed1`, `template1_seed2` |
| 3. za svaki model | ništa, ćelije redom | predikcije val i test, metrike, analiza grešaka, `timing.json`, redovi u `results.csv` |
| 4. robustnost | ništa (svih 6 modela odjednom) | `exp2/robustness_test/` (CSV po modelu, sažetak i graf) |

Checkpoint `last.pth` se snima poslije svake epohe, pa se prekinut trening nastavlja istom ćelijom. Ćelija za `results.csv` se pokreće samo jednom po modelu (inače nastaju dupli redovi); za postojećih 6 modela redovi su već u repozitoriju.

Isto iz komandne linije (na računaru s GPU-om):

```bash
# trening (varijanta s templateom: --input template; ostali seedovi: --seed 1, --seed 2)
python -m src.experiment_2_faster_rcnn.train --input test --seed 0 --epochs 24 --out runs/exp2/run1
python -m src.experiment_2_faster_rcnn.train --input test --seed 0 --epochs 24 --out runs/exp2/run1 --resume runs/exp2/run1/last.pth   # nastavak

# predikcije (vrstu ulaza čita iz config.json pored težina), metrike, analiza grešaka
python -m src.experiment_2_faster_rcnn.predict --weights runs/exp2/run1/model_final.pth --split val --out runs/exp2/run1/predictions_val.json
python -m src.experiment_2_faster_rcnn.predict --weights runs/exp2/run1/model_final.pth --split test --out runs/exp2/run1/predictions_test.json
python -m src.evaluation.evaluate --pred runs/exp2/run1/predictions_val.json --split val
python -m src.evaluation.analysis --pred runs/exp2/run1/predictions_val.json --split val --out runs/exp2/run1/analysis_val

# vrijeme inferencije (batch 1, 10 zagrijavanja, prosjek 100) i upis u results.csv
python -m src.experiment_2_faster_rcnn.timing --weights runs/exp2/run1/model_final.pth --json-out runs/exp2/run1/timing.json
python -m src.evaluation.compare add --experiment exp2 --variant faster_rcnn --seed 0 --pred runs/exp2/run1/predictions_test.json \
    --split test --ms <ms_mean iz timing.json> --hardware "Tesla T4, x86_64"                                  # isto za --split val

# robustnost jednog modela (test skup); sažetak i graf preko seedova prave zadnje dvije ćelije notebooka
python -m src.experiment_2_faster_rcnn.robustness --weights runs/exp2/run1/model_final.pth --split test \
    --out results/exp2/robustness/robustness_exp2_faster_rcnn_seed0.csv
```

Robustnost za 6 modela traje oko 2 do 2.5 sata na T4. Red `clean` svakog modela mora dati isti mAP@0.5 kao test red u `results.csv`. Rezultati, tumačenje i ograničenja: [`EXPERIMENTS.md`](EXPERIMENTS.md) (odjeljci "Eksperiment 2").

### Eksperiment 4: RT-DETR (Asmir Prašović)

Treniranje se vrti u notebooku `notebooks/06_rtdetr_colab.ipynb` (T4 GPU; ćelije 1 do 5 su zajedničke), a slike za izvještaj pravi `notebooks/07_rtdetr_figures.ipynb` (bez GPU-a, Run all). Isti model (RT-DETR-L, 50 epoha, batch 8), mijenja se samo ulaz. Trening jednog seeda traje oko 50 minuta (60 s po epohi).

| Korak | Šta radi | Rezultat (na Driveu) |
|---|---|---|
| 1. brza proba | ćelije "Brza proba" (1 epoha, 10% podataka, privremeni folderi) | ne dira Drive ni `results/` |
| 2. samo test slika | ćelije za seed 0, 1, 2 | `rtdetr`: `runs/exp4_rtdetr/`, `results/exp4_rtdetr/` |
| 3. test + template + razlika | ćelije za seed 0, 1, 2 | `rtdetr_template_ttd`: `runs/exp4_rtdetr_template_ttd/` |
| 4. robustnost i osjetljivost | brza proba (20 slika), pa puno pokretanje, sažetak, osjetljivost | `results/robustness_exp4/`, `results/sensitivity_exp4/` |

Redovi se dopisuju u `results_exp4.csv` na Driveu (za postojećih 12 redova već su u `results/results.csv`). Ne pokreći dva puta ćeliju za isti seed i varijantu (dupli redovi).

Isto iz komandne linije (na računaru s GPU-om):

```bash
python -m src.experiment_4_rtdetr.rtdetr run --model rtdetr-l.pt --seeds 0 1 2 --epochs 50 --imgsz 640 --batch 8 \
    --project runs/exp4_rtdetr --results-dir results/exp4_rtdetr --splits val test
python -m src.experiment_4_rtdetr.rtdetr_template run --mode ttd --model rtdetr-l.pt --seeds 0 1 2 --epochs 50 --imgsz 640 --batch 8 \
    --project runs/exp4_rtdetr_template_ttd --results-dir results/exp4_rtdetr_template_ttd --splits val test

# robustnost obje varijante (test skup), sažetak i osjetljivost (slika 44000020)
python -m src.experiment_4_rtdetr.robustness_exp4 run --variants rtdetr ttd --seeds 0 1 2 --runs-dir runs \
    --out results/exp4/robustness --results-csv results/results.csv
python -m src.experiment_4_rtdetr.robustness_exp4 summary --variants rtdetr ttd --out results/exp4/robustness
cp results/exp4/robustness/robustness_exp4_summary.csv results/exp4/robustness_summary.csv
python -m src.experiment_4_rtdetr.sensitivity --results-dir results --out results/exp4
```

Robustnost za 6 modela traje oko 40 minuta na T4. Red `clean` svakog modela mora dati isti mAP@0.5 kao test red u `results.csv`; ako piše UPOZORENJE ili "nema reference", `--results-csv` ne pokazuje na pravi fajl. Na Colabu je to `results_exp4.csv` na Driveu. Konačne epohe i batch (50 i 8) razlikuju se od YOLO-a (100 i 16), pa poređenje s eksperimentom 3 nije kontrolisano. Rezultati i tumačenje: [`EXPERIMENTS.md`](EXPERIMENTS.md) (odjeljci "Eksperiment 4").

Svaki eksperiment upisuje isti format predikcija i redove u isti `results/results.csv`, pa ga zajednička evaluacija iz odjeljka 3 poredi bez izmjena.

## 6. Provjera da sve radi

```bash
python -m src.evaluation.check_fake                      # evaluacija na lažnim predikcijama s poznatim rezultatom
python -m pytest src/experiment_3_yolo_template/tests    # 32 test bez GPU-a (kanali, zaštita od prepisivanja, robustnost, grafikoni)
python -m pytest src/experiment_2_faster_rcnn/tests     # 11 testova bez GPU-a i bez dataseta (kanali, okretanje, model, learning rate, robusnost)
python -m pytest src/experiment_1_resnet/tests          # 14 testova (OpenCV obrada, isječci, treniranje, spremanje težina, upis dokumentacije); trebaju torch, torchvision, opencv i pandas
python -m pytest src/experiment_4_rtdetr/tests          # 15 testova bez GPU-a i bez dataseta (pomoćne funkcije, kanali templatea, robustnost, sažetak i graf)
```

## 7. Demo

Notebook `notebooks/08_demo_colab.ipynb` (T4 GPU, Run all) preuzme težine s Drivea, provjeri modele na 6 primjera i ispiše `gradio.live` link. U aplikaciju se učita slika ploče i njen template, a ona prikaže detekcije sva 4 eksperimenta (varijante s templateom, seed 0). Detalji: [`demo/README.md`](../demo/README.md).
