# CircuitVision

Detekcija i klasifikacija defekata na štampanim pločama (PCB) – projekat iz predmeta MPVI 2026/27.

**Tim:** Mašović Berin, Prašović Asmir, Džindo Nedim, Hatab Yahia-Aissa

## Cilj projekta

Implementirati i eksperimentalno uporediti četiri različita pristupa za detekciju i klasifikaciju šest tipova PCB defekata:
`open`, `short`, `mousebite`, `spur`, `copper` i `pin-hole`.

Glavno istraživačko pitanje je da li korištenje referentne (template) slike može poboljšati detekciju defekata u odnosu na pristup koji koristi samo testnu sliku.

## Trenutni status

- [x] Skelet repoa, učitavanje DeepPCB-a, podjela po grupama, konverzija u YOLO format
- [x] Zajednička evaluacija (`src/evaluation/`): metrike, analiza grešaka, poređenje i robusnost
- [x] EDA (distribucija klasa, veličine boxova i pregled anotacija)
- [x] Eksperiment 1: OpenCV + ResNet-18, samo testni isječak i test + template (3 seeda; rezultati ispod i u [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md))
- [x] Eksperiment 1: robustnost (isti poremećaji kao za eksperimente 2 i 3, test skup, 3 seeda), doprinos poravnanja i binarizacije i analiza osjetljivosti
- [x] Eksperiment 2: Faster R-CNN, samo test slika i test + template (3 seeda; rezultati ispod i u [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md))
- [x] Eksperiment 2: robustnost (isti poremećaji kao za eksperiment 3, test skup, 3 seeda)
- [x] Eksperiment 3: YOLO baseline + YOLO s template informacijama + ablacija (3 seeda; rezultati ispod i u [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md))
- [x] Eksperiment 3: robustnost (šum, zamućenje, kontrast, svjetlina, pomak test slike) i analiza osjetljivosti (rezultati u [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md))
- [x] Eksperiment 4: RT-DETR-L, samo test slika i test + template (3 seeda; rezultati ispod i u [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md))
- [x] Eksperiment 4: robustnost (isti poremećaji kao za eksperimente 1 do 3, test skup, 3 seeda) i analiza osjetljivosti (rezultati u [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md))
- [x] Demo: detekcije sva 4 eksperimenta za sliku i template, pokreće se na Colabu (uputstvo u [`demo/README.md`](demo/README.md))
- [x] Poster i izvještaj

Plan rada, istraživačka pitanja i nosioci: [`docs/PLAN.md`](docs/PLAN.md) · Format predikcija i alati za evaluaciju: [`docs/FORMAT.md`](docs/FORMAT.md) · Dnevnik eksperimenata: [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md)

## Problem i dataset

**Ulaz:** slika PCB-a i, za pristupe koji to koriste, odgovarajuća ispravna template slika.  
**Izlaz:** bounding box, tip i pouzdanost za svaki detektovani defekt.  
**Metrike:** precision, recall, F1, mAP i vrijeme inferencije.

Koristi se [DeepPCB](https://github.com/tangsanli5201/DeepPCB), skup od 1.500 parova test/template slika rezolucije 640×640. Defekti su većinom umjetno dodani, što treba uzeti u obzir pri interpretaciji rezultata.

Potpun opis problema i pregled literature: [`docs/PROBLEM.md`](docs/PROBLEM.md).

## Četiri eksperimenta

1. **OpenCV + ResNet-18** – OpenCV (binarizacija, poravnanje template slike, razlika slika, morfologija) pronalazi kandidate za defekte, a ResNet-18 razvrstava svaki kandidat u pozadinu ili jednu od šest klasa.
2. **Faster R-CNN** – dvostepeni detektor objekata implementiran pomoću torchvision.
3. **YOLO + template** – kontrolisano poređenje običnog YOLO baseline modela s varijantom koja koristi testnu sliku, template sliku i njihovu razliku. Ablacijom se ispituje doprinos pojedinačnih ulaza.
4. **RT-DETR** – transformer-based detektor objekata (RT-DETR-L). Isti model se trenira s ulazom samo test slike i s ulazom test, template i njihova razlika, pa se vidi da li referentna slika pomaže i transformer detektoru.

## Pokretanje

```bash
git clone https://github.com/bmasovic1/MPVI-CircuitVision
cd MPVI-CircuitVision
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
```

**Podaci i evaluacija** (dovoljna je minimalna instalacija):

```bash
python -m pip install numpy pillow matplotlib
python scripts/download_data.py                        # preuzima DeepPCB u data/
python -m src.evaluation.check_fake                    # mora ispisati SVE PROVJERE PROŠLE
```

**Testovi i treniranje** (svi paketi, uključujući `torch`, `ultralytics` i `pytest`):

```bash
python -m pip install -r requirements.txt
python -m pytest src/experiment_1_resnet/tests         # isto za ostala tri eksperimenta
python -m src.data.to_yolo                             # data/yolo za eksperimente 3 i 4
```

Modeli su trenirani na Google Colabu (GPU).

## Rezultati eksperimenta 1 (OpenCV + ResNet-18, test skup, 500 slika)

OpenCV nalazi kandidate pomoću test i template slike, a ResNet-18 (ImageNet težine, 20 epoha) klasificira isječke od 128×128 piksela. Iste su podjela i seedovi (0, 1, 2) kao u ostalim eksperimentima; mijenja se samo ono što vidi mreža. Vrijednosti su prosjek ± odstupanje preko 3 seeda. T = test slika, P = template, D = |T − P|.

| Varijanta | Ulaz mreže (kanali) | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | F1 | ms/slika (T4) |
|---|---|---|---|---|---|---|---|
| `resnet18_test` | T, T, T | 0.960 ± 0.004 | 0.618 ± 0.003 | 0.974 ± 0.002 | 0.952 ± 0.007 | 0.963 ± 0.004 | 23.8 ± 1.5 |
| `resnet18_template` | T, P, D | 0.964 ± 0.003 | 0.618 ± 0.002 | 0.975 ± 0.002 | 0.959 ± 0.004 | 0.967 ± 0.001 | 26.7 ± 3.2 |

- OpenCV korak pronalazi 97.8% defekata na validaciji (IoU 0.5); poravnanje podiže tu granicu s 93.4% na 95.7%, a spajanje razlomljenih kutija na 97.8%. To je gornja granica za cijeli sistem.
- Template slika u klasifikatoru daje malu prednost (mAP@0.5 za 0.4 postotna boda, recall za 0.7), u granicama odstupanja između seedova. U obje varijante OpenCV koristi template za pronalaženje kandidata.
- U odnosu na ostale eksperimente (isti test skup i evaluacija) ovaj pristup je slabiji: Faster R-CNN s templateom ima mAP@0.5 0.993, a YOLOv8n 0.986. Najveća razlika je u mAP@0.5:0.95 (0.618 naprema 0.786 i 0.753), jer su kutije iz OpenCV-a, a mreža ih ne ispravlja. Vrijeme po slici uključuje cijeli OpenCV dio (na CPU-u), pa nije direktno uporedivo s ostalim eksperimentima.
- Najčešća greška su lažne uzbune na pozadini (oko 166 na test skupu u matrici konfuzije varijante `resnet18_template`), a ne zamjene klasa.
- Robustnost (test slika se kvari, template ostaje netaknut): model s templateom je gotovo nepromijenjen pri šumu, kontrastu, svjetlini i pomaku do 8 px (mAP@0.5 0.96); najveći pad je pri zamućenju radijusa 2 (0.939). Bez poravnanja pomak od 8 px spušta mAP@0.5 na 0.49, a bez binarizacije kontrast 0.5 na 0.73 i zamućenje 2 na 0.80. Izuzimanje slike `44000020` mijenja mAP@0.5 za najviše 0.0006.
- Ograničenja: potreban je ispravan template iste ploče; skup je većinom umjetan, svega 3 seeda, a validacija ima samo dvije grupe ploča; 20 epoha nije dalo bolji rezultat od 12 na validaciji. Detalji i tumačenje: [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).

Rezultati su u `results/results.csv`, ostali CSV-ovi (i `robustness_summary.csv`) u `results/exp1/`, a grafikoni u `results/exp1/figures/`. Težine modela, predikcije po slici i slike grešaka su na Google Driveu: **https://drive.google.com/drive/folders/1vP5VdSzTI3uP4tYB6Bbm89S4nDtSIRdf?usp=sharing**.

### Ponavljanje eksperimenta 1

Colab notebook (T4 GPU): `notebooks/01_resnet18_colab.ipynb` (8 koraka: okruženje i podaci, kod, testovi, OpenCV analiza, treniranje, evaluacija na validaciji, test skup i robustnost, dokumentacija). Prva ćelija ima postavke `QUICK`, `RUN_TEST` i `OVERWRITE`, opisane u [`docs/POKRETANJE.md`](docs/POKRETANJE.md). Testovi (bez GPU-a i bez dataseta):

```bash
python -m pip install pytest numpy pillow pandas matplotlib opencv-python-headless torch torchvision
python -m pytest src/experiment_1_resnet/tests
```

## Rezultati eksperimenta 2 (Faster R-CNN, test skup, 500 slika)

Faster R-CNN ResNet-50 FPN v2 (torchvision, COCO težine), 24 epohe, ista podjela i seedovi (0, 1, 2); mijenja se samo ulaz. Vrijednosti su prosjek ± odstupanje preko 3 seeda, P, R i F1 pri pragu s najboljim F1 (IoU 0.5). T = test slika, P = template, D = |T − P|.

| Varijanta | Ulaz (kanali) | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | F1 | ms/slika (T4) |
|---|---|---|---|---|---|---|---|
| `faster_rcnn` | T, T, T | 0.972 ± 0.002 | 0.774 ± 0.002 | 0.948 ± 0.003 | 0.953 ± 0.007 | 0.951 ± 0.002 | 118.6 ± 2.4 |
| `faster_rcnn_template` | T, P, D | 0.993 ± 0.001 | 0.786 ± 0.004 | 0.985 ± 0.002 | 0.982 ± 0.003 | 0.983 ± 0.001 | 122.8 ± 2.2 |

- Template slika poboljšava sve metrike, na svakom seedu (mAP@0.5 za 2.1 postotna boda, F1 za 3.3); najviše smanjuje lažne uzbune na namjernim dijelovima ploče (npr. pin-hole).
- U odnosu na YOLOv8n (eksperiment 3, isti test skup i evaluacija) Faster R-CNN je tačniji (template varijanta: mAP@0.5 0.993 naprema 0.986, mAP@0.5:0.95 0.786 naprema 0.753), ali oko 12 puta sporiji.
- Robustnost: template model je otporniji na šum i zamućenje, ali gubi prednost pri pomaku test slike od 4 px, a pri 8 px pada na mAP@0.5 0.80; model bez templatea se na pomak ne mijenja. Kod neusklađenog kontrasta i svjetline pada manje od YOLO modela s templateom (kontrast 0.5: 0.941 naprema 0.61).
- Ograničenja: skup je većinom umjetan, svega 3 seeda, hiperparametri nisu podešavani. Detalji, konfiguracija i tumačenje: [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).

Rezultati su u `results/results.csv`, robustnost u `results/exp2/robustness_summary.csv` i `results/exp2/robustness/`, a graf u `results/exp2/figures/robustness_exp2.png`.

Težine modela, predikcije po slici i analize grešaka su na Google Driveu: **https://drive.google.com/drive/folders/1jdwBfb-q650OUElFqp5N68EJ4mKSL4Ue?usp=sharing**

### Ponavljanje eksperimenta 2

Colab notebook (T4 GPU): `notebooks/05_faster_rcnn_colab.ipynb` (trening obje varijante i sva tri seeda, predikcije, evaluacija, vrijeme i robustnost). Testovi (bez GPU-a i bez dataseta):

```bash
python -m pip install pytest numpy pillow torch torchvision
python -m pytest src/experiment_2_faster_rcnn/tests
```

## Rezultati eksperimenta 3 (YOLOv8n, test skup, 500 slika)

Isti model, iste epohe (100, bez ranog zaustavljanja), rezolucija, podjela i seedovi (0, 1, 2); mijenja se samo ulaz. Vrijednosti su prosjek ± odstupanje preko 3 seeda. T = test slika, P = template, D = |T − P|.

| Varijanta | Ulaz (kanali) | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| baseline | T, T, T | 0.962 ± 0.004 | 0.740 ± 0.017 | 0.945 ± 0.008 | 0.929 ± 0.011 | 0.937 ± 0.004 |
| `d` | D, D, D | 0.702 ± 0.011 | 0.555 ± 0.011 | 0.727 ± 0.014 | 0.739 ± 0.024 | 0.733 ± 0.010 |
| `ttd` | T, P, D | 0.985 ± 0.001 | 0.743 ± 0.019 | 0.970 ± 0.004 | 0.966 ± 0.005 | 0.968 ± 0.003 |
| `tt` | T, P, T | 0.986 ± 0.001 | 0.753 ± 0.018 | 0.977 ± 0.004 | 0.975 ± 0.003 | 0.976 ± 0.002 |

- Template slika poboljšava pronalaženje i klasifikaciju defekata (mAP@0.5 za oko 2.3 do 2.5 postotna boda, recall za 3.7 do 4.6 postotnih bodova), i to na svakom seedu.
- Eksplicitni kanal razlike nije potreban: `tt` je jednak `ttd` u granicama odstupanja.
- Razlika slika sama (`d`) je znatno lošija od baselinea.
- Za mAP@0.5:0.95 nema jasne razlike između baselinea, `ttd` i `tt` (razlike su u granicama odstupanja između seedova): nema jasnog poboljšanja preciznosti lokalizacije boxova.
- Robustnost (test slika se kvari, template ostaje netaknut): prednost template slike nestaje pri pomaku od oko 3 do 4 px i pri neusklađenom kontrastu ili svjetlini, dok je otpornija od baselinea na šum i zamućenje. Izuzimanje slike `44000020` mijenja mAP@0.5 za najviše 0.0023.
- Ograničenja: skup je većinom umjetan, svega 3 seeda, a validacija ima samo dvije grupe ploča. Detalji, konfiguracija i tumačenje: [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).

Svi rezultati su u `results/results.csv` (po seedovima i skupovima), a grafikoni po eksperimentima u `results/<eksperiment>/figures/` (za eksperiment 3: `results/exp3/figures/`). Sve ostalo (težine modela, predikcije po slici, analize grešaka sa slikama, krive treniranja) je na Google Driveu: **https://drive.google.com/drive/folders/17yWHl91H85XOvYfQihRyCDrlnpBDEK_6?usp=sharing**. Detaljan vodič kako pokrenuti sve je u [`docs/POKRETANJE.md`](docs/POKRETANJE.md).

### Ponavljanje eksperimenta 3

Colab notebookovi (T4 GPU): `notebooks/02_yolo_baseline_colab.ipynb` (baseline), `notebooks/03_yolo_template_colab.ipynb` (`ttd`, `tt`, `d`) i `notebooks/04_robustness_colab.ipynb` (robustnost i analiza osjetljivosti). Testovi (bez GPU-a):

```bash
python -m pip install pytest numpy pillow
python -m pytest src/experiment_3_yolo_template/tests
```

Eksperiment s drugom rezolucijom ili modelom pokreće se s `--tag` (npr. `--imgsz 960 --tag 960`), a skripta odbija prepisati postojeće težine bez `--overwrite`.

## Rezultati eksperimenta 4 (RT-DETR-L, test skup, 500 slika)

Isti model (RT-DETR-L, COCO težine), iste epohe (50), batch (8), rezolucija, podjela i seedovi (0, 1, 2); mijenja se samo ulaz. Vrijednosti su prosjek ± odstupanje preko 3 seeda. T = test slika, P = template, D = |T − P|.

| Varijanta | Ulaz (kanali) | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| `rtdetr` | T, T, T | 0.967 ± 0.008 | 0.725 ± 0.038 | 0.963 ± 0.006 | 0.931 ± 0.016 | 0.947 ± 0.010 |
| `rtdetr_template_ttd` | T, P, D | 0.993 ± 0.002 | 0.752 ± 0.038 | 0.987 ± 0.002 | 0.984 ± 0.001 | 0.986 ± 0.002 |

- Template slika poboljšava pronalaženje i klasifikaciju defekata (mAP@0.5 za oko 2.5 postotna boda, recall za oko 5.3 boda), i to na svakom seedu.
- Za mAP@0.5:0.95 nema jasne razlike (0.725 naspram 0.752, uz odstupanje 0.038 između seedova): nema jasnog poboljšanja preciznosti lokalizacije boxova.
- Vrijeme inferencije je oko 43 ms po slici na T4 za obje varijante (mreža je ista; ne uključuje pravljenje kanala).
- Robustnost (test slika se kvari, template ostaje netaknut): `ttd` je otporniji od `rtdetr` na zamućenje (pri radijusu 2 gubi 0.3 boda, a `rtdetr` 4.6) i ostaje iznad njega gotovo u svim uslovima. Izuzetak je pomak testne slike od 8 px: `ttd` pada na 0.854 (−13.9 bodova), dok `rtdetr` ostaje na 0.966 jer ne koristi template. Neusklađen kontrast 0.5 više šteti varijanti `ttd` (−1.8 boda) nego `rtdetr` (−0.8). Izuzimanje slike `44000020` mijenja mAP@0.5 za +0.0004 (`rtdetr`) i +0.0013 (`ttd`), u granicama odstupanja.
- Uporedivost: RT-DETR-L je trenirao 50 epoha s batchom 8, a YOLOv8n u eksperimentu 3 100 epoha s batchom 16 (različiti su i modeli), pa se brojevi eksperimenata 3 i 4 ne mogu direktno porediti. Kontrolisano je samo poređenje `rtdetr` naspram `rtdetr_template_ttd` unutar ovog eksperimenta. Varijanta `tt` i ablacija kanala za RT-DETR nisu ispitane.
- Ograničenja: skup je većinom umjetan, svega 3 seeda (mAP@0.5:0.95 se jako rasipa između seedova), a validacija ima samo dvije grupe ploča. Detalji, konfiguracija i tumačenje: [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).

Svi rezultati su u `results/results.csv` (po seedovima i skupovima), robustnost u `results/exp4/robustness_summary.csv` i `results/exp4/robustness/`, a grafikoni u `results/exp4/figures/`. Težine modela, predikcije po slici, analize grešaka i krive treniranja su na Google Driveu: **https://drive.google.com/drive/folders/1YOYQU9bU6BOeHokmQpvjSk1iqG29z2E4?usp=sharing**. Detaljan vodič kako pokrenuti sve je u [`docs/POKRETANJE.md`](docs/POKRETANJE.md).

### Ponavljanje eksperimenta 4

Colab notebookovi (T4 GPU): `notebooks/06_rtdetr_colab.ipynb` (trening obje varijante, robustnost i osjetljivost) i `notebooks/07_rtdetr_figures.ipynb` (grafikoni i analiza grešaka). Testovi (bez GPU-a):

```bash
python -m pip install pytest numpy pillow
python -m pytest src/experiment_4_rtdetr/tests
```

Postavke RT-DETR-a (50 epoha, batch 8) se zadaju parametrima `--epochs 50 --batch 8` (zadane vrijednosti skripte su 100 i 16). Skripta odbija prepisati postojeće težine bez `--overwrite`.

## Poređenje sva četiri eksperimenta (test skup)

Prosjek ± odstupanje preko 3 seeda. Potpune tabele i grafikoni su u [`results/comparison/`](results/comparison/).

| Pristup | mAP@0.5 | mAP@0.5:0.95 | F1 | ms/slika (T4) |
|---|---|---|---|---|
| Faster R-CNN + template | 0.993 ± 0.001 | 0.786 ± 0.004 | 0.983 ± 0.001 | 122.8 |
| RT-DETR-L + template | 0.993 ± 0.002 | 0.752 ± 0.038 | 0.986 ± 0.002 | 43.0 |
| YOLOv8n `tt` | 0.986 ± 0.001 | 0.753 ± 0.018 | 0.976 ± 0.002 | 9.8 |
| YOLOv8n `ttd` | 0.985 ± 0.001 | 0.743 ± 0.019 | 0.968 ± 0.003 | 8.3 |
| Faster R-CNN | 0.972 ± 0.002 | 0.774 ± 0.002 | 0.951 ± 0.002 | 118.6 |
| RT-DETR-L | 0.967 ± 0.008 | 0.725 ± 0.038 | 0.947 ± 0.010 | 43.0 |
| OpenCV + ResNet-18 (template) | 0.964 ± 0.003 | 0.618 ± 0.002 | 0.967 ± 0.001 | 26.7 |
| YOLOv8n baseline | 0.962 ± 0.004 | 0.740 ± 0.017 | 0.937 ± 0.004 | 9.1 |

Vremena ne mjere iste korake: eksperiment 1 uključuje OpenCV obradu, ostali ne uključuju pravljenje kanala.

mAP@0.5 na test skupu kada se poremeti samo testna slika (modeli koji dobijaju template):

| Pristup | bez poremećaja | pomak 8 px | kontrast 0.5 | zamućenje 2 | šum 20 |
|---|---|---|---|---|---|
| OpenCV + ResNet-18 | 0.964 | 0.960 | 0.964 | 0.939 | 0.964 |
| Faster R-CNN + template | 0.993 | 0.797 | 0.941 | 0.969 | 0.993 |
| RT-DETR-L + template | 0.993 | 0.854 | 0.975 | 0.989 | 0.989 |
| YOLOv8n `ttd` | 0.985 | 0.689 | 0.577 | 0.970 | 0.913 |

## Zaključci

- **Referentna slika pomaže detektorima.** Uz istu arhitekturu i postavke mAP@0.5 raste kod Faster R-CNN-a (0.972 na 0.993), RT-DETR-a (0.967 na 0.993) i YOLOv8n-a (0.962 na 0.986).
- **Pomaže više pronalaženju i klasifikaciji nego okvirima.** Za YOLO i RT-DETR promjena mAP@0.5:0.95 je u granicama odstupanja, a kod Faster R-CNN-a je mala (0.774 na 0.786).
- **Klasični pristup je najotporniji na pomak i kontrast**, jer slike prije poređenja poravnava i binarizuje, ali ima najmanje precizne okvire (mAP@0.5:0.95 0.618).
- **Izbor zavisi od primjene.** Faster R-CNN i RT-DETR s templateom imaju najveći mAP@0.5; RT-DETR je oko 2.9 puta brži, a Faster R-CNN ima preciznije okvire. YOLOv8n je najbrži.
- **Template modeli traže poravnate slike.** Pri pomaku od 8 px svi detektori s templateom padaju ispod svoje varijante bez njega.

**Ograničenja:** skup je većinom umjetan, imamo samo 3 seeda bez testa statističke značajnosti, a porodice modela nisu trenirane pod istim budžetom (veličina, epohe, rezolucija, augmentacije), pa se razlike između njih ne mogu pripisati samo arhitekturi. Prag pouzdanosti za Precision, Recall i F1 bira se po najboljem F1 na istom skupu koji se ocjenjuje, pa su te vrijednosti blago optimistične (mAP ne zavisi od praga).

## Budući koraci

- **Optimizacija YOLOv8n s referentnom slikom (`tt`):** learning rate, batch size i broj epoha, uz izbor na validaciji.
- Veća ulazna rezolucija za sitne defekte.
- Poravnanje slika prije detekcije i augmentacija pomaka, kontrasta i svjetline testne slike.
- Provjera na slikama stvarnih ploča sa stvarnim defektima.
- Kraće vrijeme obrade uz očuvanje tačnosti.
- Ujednačen budžet treniranja, više seedova i prag pouzdanosti biran na validaciji.

## Evaluacija modela

Svaki model zapisuje predikcije u `results/<eksperiment>/predictions_val.json` u formatu iz [`docs/FORMAT.md`](docs/FORMAT.md)
(klase 1-6, pikselne koordinate 640×640), a zatim:

```bash
python -m src.evaluation.evaluate --pred results/<eksperiment>/predictions_val.json --split val
```

Analiza grešaka, tabela poređenja, mjerenje vremena i robusnost opisani su u [`docs/FORMAT.md`](docs/FORMAT.md).
Opcija `--exclude` (npr. `--exclude 44000020`) izuzima navedene slike iz evaluacije, za analizu osjetljivosti.
Svi modeli se mjere istim kodom i na istoj podjeli; test skup se ne koristi za treniranje ni izbor modela, nego za konačno poređenje. Izuzetak je prag pouzdanosti za Precision, Recall i F1: bira se po najboljem F1 na skupu koji se ocjenjuje, pa i na testu, zbog čega su te tri vrijednosti blago optimistične. mAP ne zavisi od tog praga.

## Struktura

```text
src/data/                         učitavanje, validacija i konverzija podataka
src/experiment_1_resnet/          OpenCV + ResNet-18
src/experiment_2_faster_rcnn/     Faster R-CNN (torchvision)
src/experiment_3_yolo_template/   YOLO baseline, YOLO + template, ablacija
src/experiment_4_rtdetr/          RT-DETR (samo test slika i s template slikom)
src/evaluation/                   zajedničke metrike, analiza grešaka, poređenje i robusnost
results/                          results.csv, comparison/ i po jedan folder za svaki eksperiment
scripts/                          pomoćne skripte
notebooks/                        Colab i EDA notebookovi
docs/                             problem, plan, format i dnevnik eksperimenata
demo/                             demo aplikacija/skripta
```

## Dokumentacija i dnevnik rada

- Plan i podjela posla: [`docs/PLAN.md`](docs/PLAN.md)
- Dnevnik eksperimenata: [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md)
- Kako pokrenuti sve (okruženje, podaci, treniranje, evaluacija, grafikoni): [`docs/POKRETANJE.md`](docs/POKRETANJE.md)
- Zajednički dokument tima: https://docs.google.com/document/d/1ndZP65o3jClo5vU07Cjei9QkXWC-h4XX1Xx2fHTHnPo/edit?tab=t.0

## Podjela rada

Svaki nosilac eksperimenta prilagođava svoj model zajedničkom formatu predikcija iz [`docs/FORMAT.md`](docs/FORMAT.md).

| Član | Zadatak | Folder |
|---|---|---|
| Nedim Džindo | Eksperiment 1: OpenCV + ResNet-18 | `src/experiment_1_resnet/` |
| Hatab Yahia-Aissa | Eksperiment 2: Faster R-CNN | `src/experiment_2_faster_rcnn/` |
| Berin Mašović | Eksperiment 3: YOLO baseline + YOLO + template + ablacija; zajednička evaluacija | `src/experiment_3_yolo_template/`, `src/evaluation/` |
| Asmir Prašović | Eksperiment 4: RT-DETR | `src/experiment_4_rtdetr/` |

## Literatura

1. S. Tang et al., *Online PCB Defect Detector On A New PCB Defect Dataset*, arXiv:1902.06197, 2019.
2. W. Huang, P. Wei, *A PCB Dataset for Defects Detection and Classification*, arXiv:1901.08204, 2019.
3. R. Ding et al., *TDD-net: a tiny defect detection network for printed circuit boards*, CAAI Trans. Intell. Technol., 2019.

Dataset je namijenjen istraživačkoj upotrebi; prije redistribucije podataka provjeriti uslove licence na izvornoj stranici DeepPCB-a.
