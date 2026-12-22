# Dnevnik eksperimenata

Svaki eksperiment: datum, ko, šta je promijenjeno, rezultat, zaključak. Stare unose ne brišemo, dopisujemo ispravke.
Svi eksperimenti se mjere istim metrikama i na istom validacijskom skupu (`docs/FORMAT.md`); test skup samo za konačno poređenje.

| # | Datum | Ko | Eksperiment / varijanta | Šta je promijenjeno | Rezultat (mAP@0.5 / F1) | Zaključak / sljedeći korak | Commit / notebook |
|---|-------|----|--------------------------|----------------------|--------------------------|----------------------------|-------------------|
| 1 | 05.12.2026. | Berin Mašović | exp3 / `yolo_baseline` | YOLOv8n, ulaz (T, T, T), 100 epoha bez ranog zaustavljanja, seedovi 0 do 2 | val 0.961 ± 0.004 / 0.928 ± 0.002; test 0.962 ± 0.004 / 0.937 ± 0.004 | Kontrola za sve ostale varijante | `9663250`, `notebooks/02_yolo_baseline_colab.ipynb` |
| 2 | 05.-06.12.2026. | Berin Mašović | exp3 / `yolo_template_ttd` | Isti model i postavke; ulaz (T, P, D) | val 0.973 ± 0.000 / 0.957 ± 0.004; test 0.985 ± 0.001 / 0.968 ± 0.003 | Bolji od baselinea u mAP@0.5 i recallu; mAP@0.5:0.95 nepromijenjen | `9663250`, `notebooks/03_yolo_template_colab.ipynb` |
| 3 | 06.-07.12.2026. | Berin Mašović | exp3 / `yolo_template_tt` | Ablacija: ulaz (T, P, T), bez kanala razlike | val 0.978 ± 0.006 / 0.962 ± 0.004; test 0.986 ± 0.001 / 0.976 ± 0.002 | Jednak `ttd` u granicama odstupanja: kanal razlike nije potreban | `e8d45fe`, `notebooks/03_yolo_template_colab.ipynb` |
| 4 | 07.12.2026. | Berin Mašović | exp3 / `yolo_template_d` | Ablacija: ulaz (D, D, D), samo razlika slika | val 0.507 ± 0.012 / 0.608 ± 0.016; test 0.702 ± 0.011 / 0.733 ± 0.010 | Znatno lošiji od baselinea: lokaciju nalazi (97.5% defekata), ali miješa klase u parovima koji se razlikuju samo po predznaku razlike (seed 2, validacija) | `e8d45fe`, `notebooks/03_yolo_template_colab.ipynb` |
| 5 | 08.12.2026. | Berin Mašović | exp3 / robustnost | baseline, `tt`, `ttd` (3 seeda) pod šumom, blurom, kontrastom, svjetlinom i pomakom test slike (template netaknut) | provjera "clean" OK (razlika ≤ 0.0005). mAP@0.5: pomak 4 px `tt` 0.943, `ttd` 0.951, baseline 0.963; pomak 8 px 0.697 / 0.689 / 0.961; kontrast 0.5: 0.610 / 0.577 / 0.874 | Prednost template slike nestaje pri pomaku od oko 3 do 4 px i pri neusklađenom kontrastu ili svjetlini; otporniji je od baselinea na šum i zamućenje | `8844997`, `notebooks/04_robustness_colab.ipynb` |
| 6 | 08.12.2026. | Berin Mašović | exp3 / osjetljivost | Test skup s cijelom slikom `44000020` i bez nje (3 seeda, sve četiri varijante) | mAP@0.5 se mijenja za +0.0009 do +0.0023 | U granicama odstupanja između seedova; zaključci poređenja se ne mijenjaju | `8844997`, `notebooks/04_robustness_colab.ipynb` |
| 7 | 04.12.2026. | Hatab Yahia-Aissa | Exp2 Faster R-CNN, probni (3 epohe) | Prva verzija: ResNet-50 FPN v2 (COCO težine), slika 800 px, SGD lr 0.01, batch 4, flip augmentacija, seed 0, Colab T4 (~100 s po epohi) | 0.957 / 0.919 (najbolji F1, conf 0.79); mAP@0.5:0.95 0.703 | Cijeli put (trening, predikcije, evaluacija) radi; 401 lažna uzbuna pri conf 0.25. Sljedeće: puni trening | `f42228b` |
| 8 | 05.12.2026. | Hatab Yahia-Aissa | Exp2 Faster R-CNN, run1 (24 epohe) | Iste postavke, 24 epohe; lr x0.1 od 17. i 22. epohe; trening prekinut kod 16. epohe i nastavljen s `--resume` | 0.971 / 0.940 (najbolji F1, conf 0.98); mAP@0.5:0.95 0.757; mAP@0.33 0.975 | Bolje od probnog po svim metrikama (promašeno 47 umjesto 91, lažnih uzbuna 264 umjesto 401). Najslabiji pin-hole: P 0.67 pri conf 0.25. Sljedeće: poboljšanja | `f42228b`, Drive `exp2/run1` |
| 9 | 08.12.2026. | Hatab Yahia-Aissa | Exp2 Faster R-CNN, template1 (24 epohe) | Isto kao run1, jedina razlika je ulaz (`--input template`): kanali su testna slika, template slika i njihova apsolutna razlika. Razlog: analiza grešaka run1 je pokazala lažne uzbune na namjernim dijelovima ploče (138 od 250 lažnih uzbuna su pin-hole) | 0.992 / 0.979 (najbolji F1, conf 0.86); mAP@0.5:0.95 0.773; mAP@0.33 0.994 | Template jasno pomaže: lažnih uzbuna 108 umjesto 264, promašenih 21 umjesto 47, pin-hole P 0.977 umjesto 0.67 (conf 0.25). Preciznost kvadrata samo malo bolja (mAP@0.5:0.95 +0.016). Jedan seed i mala validacija (2 grupe). Sljedeće: još 2 seeda za obje varijante | `f42228b`, Drive `exp2/template1` |
| 10 | 13.12.2026. | Hatab Yahia-Aissa | Exp2 Faster R-CNN, run1_seed1 | Isto kao run1 (samo testna slika), `--seed 1` | 0.970 / 0.939 (conf 0.97); mAP@0.5:0.95 0.761; mAP@0.33 0.977 | FP 264, FN 53 pri conf 0.25; pin-hole P 0.70 | `f42228b`, Drive `exp2/run1_seed1` |
| 11 | 13.12.2026. | Hatab Yahia-Aissa | Exp2 Faster R-CNN, template1_seed1 | Isto kao template1, `--seed 1` | 0.987 / 0.972 (conf 0.93); mAP@0.5:0.95 0.768; mAP@0.33 0.990 | FP 124, FN 25 pri conf 0.25; pin-hole P 0.95 | `f42228b`, Drive `exp2/template1_seed1` |
| 12 | 13.12.2026. | Hatab Yahia-Aissa | Exp2 Faster R-CNN, run1_seed2 | Isto kao run1 (samo testna slika), `--seed 2` | 0.973 / 0.948 (conf 0.96); mAP@0.5:0.95 0.756; mAP@0.33 0.977 | FP 240, FN 50 pri conf 0.25; pin-hole P 0.71 | `f42228b`, Drive `exp2/run1_seed2` |
| 13 | 13.12.2026. | Hatab Yahia-Aissa | Exp2 Faster R-CNN, template1_seed2 | Isto kao template1, `--seed 2` | 0.988 / 0.972 (conf 0.88); mAP@0.5:0.95 0.770; mAP@0.33 0.992 | FP 119, FN 28 pri conf 0.25; pin-hole P 0.95. **Zaključak (seedovi 0-2, prosjek ± st. dev.):** samo test: mAP@0.5 0.9711 ± 0.0015, mAP@0.5:0.95 0.7579 ± 0.0027, najbolji F1 0.942 ± 0.005, FP 256, FN 50; test + template: mAP@0.5 0.9889 ± 0.0024, mAP@0.5:0.95 0.7703 ± 0.0023, najbolji F1 0.974 ± 0.004, FP 117, FN 25. Template je bolji kod svakog seeda (najslabiji template 0.987 > najbolji bez templatea 0.973). Sve na validaciji (2 grupe); potvrda na test skupu na kraju. Sljedeće: vrijeme inferencije, `results.csv`, robusnost | `f42228b`, Drive `exp2/template1_seed2` |
| 14 | 14.12.2026. | Hatab Yahia-Aissa | Exp2 Faster R-CNN, robusnost (val, seed 0) | Modeli run1 i template1 bez ponovnog treninga; zajednički `src/evaluation/robustness.py` mijenja samo testnu sliku (šum, zamućenje, kontrast, osvjetljenje, pomak) | Samo test: čisto 0.971, blur 2.0 0.842, kontrast 0.5 0.945, pomak 8 px 0.977; test + template: čisto 0.992, blur 2.0 0.952, kontrast 0.5 0.943, pomak 8 px 0.871 | Šum ne smeta nijednom modelu. Template model je otporniji na zamućenje (pad 0.040 umjesto 0.129). Kod promjene kontrasta i osvjetljenja pada malo više, jer se kanal razlike mijenja po cijeloj ploči. Glavna slabost template modela je pomak: do 2 px je dobar (0.988), na 4 px pada na 0.976, a na 8 px na 0.871. Zato test i template slika moraju biti dobro poravnate. Model bez templatea se na pomak ne mijenja. Samo jedan seed, pa razlike manje od ~0.005 ne treba tumačiti | `f42228b`; val CSV-ovi zamijenjeni test verzijom (red 16) |
| 15 | 14.12.2026. | Hatab Yahia-Aissa | Exp2 Faster R-CNN, test skup (500 slika, seedovi 0-2) | Svih 6 modela (run1 i template1, seedovi 0-2) na test skupu, jednom, bez ikakvih izmjena nakon toga | Samo test: 0.972 ± 0.002 / 0.951 ± 0.002, mAP@0.5:0.95 0.774 ± 0.002; test + template: 0.993 ± 0.001 / 0.983 ± 0.001, mAP@0.5:0.95 0.786 ± 0.004 | Potvrđen zaključak s validacije: template je bolji kod svakog seeda i razlika je veća od odstupanja između seedova. Rezultati na testu su jednaki ili malo bolji nego na validaciji, pa model nije prilagođen validaciji. Brzina: 118.6 ± 2.4 ms naprema 122.8 ± 2.2 ms po slici (Colab T4); razlika je zbog mjerenja, jer je model isti. Konačni model za Exp2: test + template | `f42228b`, `results/results.csv` |
| 16 | 15.12.2026. | Hatab Yahia-Aissa | Exp2 Faster R-CNN, robusnost (test, seedovi 0-2) | Ponovljen red 14 na test skupu (500 slika) sa svih 6 modela, da bude uporedivo s robusnošću Exp3 (isti alat, isti poremećaji, isti skup, 3 seeda) | mAP@0.5, samo test / test + template: čisto 0.972 ± 0.002 / 0.993 ± 0.001; šum 20 0.962 ± 0.000 / 0.993 ± 0.001; zamućenje 2 0.875 ± 0.011 / 0.969 ± 0.001; kontrast 0.5 0.959 ± 0.004 / 0.941 ± 0.007; svjetlina 0.7 0.965 ± 0.004 / 0.968 ± 0.006; pomak 4 px 0.972 ± 0.002 / 0.971 ± 0.001; pomak 8 px 0.971 ± 0.003 / 0.797 ± 0.016 | Potvrđeni nalazi s validacije: template model je otporniji na zamućenje (pad 0.024 umjesto 0.097) i ne smeta mu šum. Prednost template modela nestaje pri pomaku od 4 px, a na 8 px pada na 0.80; model bez templatea se na pomak ne mijenja. Jedino pri kontrastu 0.5 template model je lošiji od modela bez templatea, jer se kanal razlike mijenja po cijeloj ploči. U poređenju s Exp3 (YOLO `tt`, isti uslovi) Faster R-CNN s templateom pada manje: kontrast 0.5 0.941 naprema 0.61, šum 20 0.993 naprema 0.922, svjetlina 0.7 0.968 naprema 0.912, pomak 8 px 0.797 naprema 0.70. Model bez templatea je pri zamućenju 2 lošiji od YOLO baselinea (0.875 naprema 0.916) | `results/robustness_exp2_summary.csv`, `results/exp2/robustness/`, `results/figures/exp2/robustness_exp2.png` |
| 17 | 15.12.2026. | Nedim Džindo | exp1 / OpenCV kandidati (val) | Tri postupka za pronalaženje kandidata: osnovni (Otsu binarizacija, razlika, morfologija, povezane komponente), s poravnanjem faznom korelacijom i s spajanjem susjednih boxova (padding 10 px) | Recall kandidata pri IoU 0.5: 0.934 → 0.957 → 0.978; pri IoU 0.33: 0.964 → 0.982 → 0.994; kandidata po slici 14.7 → 11.4 → 12.5 | Poravnanje diže recall i smanjuje broj lažnih kandidata, a spajanje najviše pomaže kod defekata koje morfologija razbije na više dijelova. Recall OpenCV koraka (97.8%) je gornja granica za cijeli eksperiment. Padding 10 px je optimum na validaciji (prosječni IoU 0.837; s 11 px recall 0.984, ali slabiji IoU) | `e7a2b8f`, `notebooks/01_resnet18_colab.ipynb` |
| 18 | 15.-16.12.2026. | Nedim Džindo | exp1 / `resnet18_template` i `resnet18_test` (val, seedovi 0-2) | ResNet-18 (ImageNet težine), isječci 128 x 128 oko kandidata, 7 klasa (pozadina i 6 defekata); AdamW + OneCycle, lr 3e-4, batch 64, 1 epoha zamrznuta, label smoothing 0.05. Varijante: ulaz (T, P, D) i (T, T, T). Prvo 12 epoha, zatim 20 | 20 epoha: template val 0.952 ± 0.001 / 0.957 ± 0.002; test-ulaz 0.948 ± 0.001 / 0.955 ± 0.002. S 12 epoha: 0.954 ± 0.002 i 0.946 ± 0.005 (mAP@0.5) | 20 epoha ne daju poboljšanje: razlika prema 12 je u granicama odstupanja između seedova. F1 isječaka na validaciji je 0.972 do 0.980, jedan model se trenira oko 11 minuta (T4). Razlika između varijanti je mala (0.004), pa se na validaciji, s dvije grupe ploča, ne može tumačiti | `e7a2b8f`, `notebooks/01_resnet18_colab.ipynb`, Drive `exp1/` |
| 19 | 16.12.2026. | Nedim Džindo | exp1 / test skup (500 slika, seedovi 0-2) | Svih 6 modela (2 varijante, 3 seeda) na test skupu, jednom, bez izmjena poslije toga | `resnet18_template` 0.964 ± 0.003 / 0.967 ± 0.001; `resnet18_test` 0.960 ± 0.004 / 0.963 ± 0.004; mAP@0.5:0.95 0.618 ± 0.002 / 0.618 ± 0.003; recall 0.959 / 0.952; 26.7 ± 3.2 / 23.8 ± 1.5 ms po slici | Razlika između varijanti je u granicama odstupanja između seedova: za razliku od eksperimenata 2 i 3 template slika kao ulaz mreže ovdje ne pomaže mjerljivo, jer OpenCV već koristi template za pronalaženje kandidata. Test je malo bolji od validacije (val ima samo dvije grupe ploča). Slabiji od Faster R-CNN (0.993 / 0.786) i YOLO `tt` (0.986 / 0.753), najviše u mAP@0.5:0.95, jer su OpenCV boxovi bez regresije. Vrijeme uključuje cijeli OpenCV dio | `results/results.csv`, `results/exp1_training.csv` |
| 20 | 16.12.2026. | Nedim Džindo | exp1 / robustnost (test, seedovi 0-2) | Isti alat i poremećaji kao u Exp2 i Exp3 (samo test slika, template netaknut), uz dvije kontrole s jednim seedom: `resnet18_template_noalign` (bez poravnanja) i `resnet18_template_nobinarize` (bez Otsu binarizacije) | mAP@0.5, `resnet18_template`: čisto 0.964, šum 20 0.964, kontrast 0.5 0.964, svjetlina 0.7 0.964, pomak 8 px 0.960, zamućenje 2 0.939. `resnet18_test`: zamućenje 2 0.908, ostalo jednako čistom 0.960. Kontrole: `noalign` čisto 0.945, pomak 2 px 0.889, 4 px 0.677, 8 px 0.492; `nobinarize` kontrast 0.5 0.726, svjetlina 0.7 0.949, zamućenje 2 0.802 | Šum, kontrast, svjetlina i pomak ne smetaju jer ih riješi OpenCV: poravnanje faznom korelacijom otklanja pomak, a Otsu binarizacija neutralizira kontrast i svjetlinu. Bez tih koraka model pada kao YOLO i Faster R-CNN s templateom. Poravnanje donosi i +0.019 na čistim slikama. Jedina prava slabost je zamućenje 2 (0.939; bez templatea 0.908). Kontrole imaju samo jedan seed | `results/robustness_exp1_summary.csv`, `results/figures/exp1/robustness_exp1.png` |
| 21 | 16.12.2026. | Nedim Džindo | exp1 / osjetljivost | Test skup s cijelom slikom `44000020` (nacrtane anotacije) i bez nje, sve 2 varijante i 3 seeda | mAP@0.5 se mijenja za -0.00002 do +0.0006 po seedu (prosjek po varijanti do +0.0004) | U granicama odstupanja između seedova; zaključci se ne mijenjaju | `results/exp1_sensitivity_44000020.csv` |
| 22 | 17.12. i 18.12.2026. | Asmir Prašović | exp4 / `rtdetr` | RT-DETR-L (Ultralytics 8.4.204, COCO težine `rtdetr-l.pt`), ulaz (T, T, T), 50 epoha, batch 8, `patience` 100, seedovi 0 do 2, Colab T4 (oko 60 s po epohi) | val 0.962 ± 0.006 / 0.932 ± 0.012; test 0.967 ± 0.008 / 0.947 ± 0.010; mAP@0.5:0.95 test 0.726 ± 0.038; 43.0 ± 1.2 ms po slici | Kontrola bez templatea. U mAP@0.5 jednak YOLO baselineu (0.962, razlika unutar odstupanja), a oko 5 puta sporiji; poređenje nije kontrolisano (drugi model, 50 naspram 100 epoha). Trening je nestabilan: `best.pt` je iz epoha 8, 9 i 20 | `c947c6e` (seed 0), `655e03c` (seedovi 1, 2), `notebooks/06_rtdetr_colab.ipynb` |
| 23 | 21.12.2026. | Asmir Prašović | exp4 / `rtdetr_template_ttd` | Isti model i postavke; ulaz (T, P, D) | val 0.984 ± 0.002 / 0.973 ± 0.003; test 0.993 ± 0.002 / 0.986 ± 0.002; mAP@0.5:0.95 test 0.752 ± 0.038; 43.0 ± 1.0 ms po slici | Bolji od `rtdetr` u mAP@0.5 (+2.5 boda) i recallu (+5.3 boda), na svakom seedu; mAP@0.5:0.95 bez jasne razlike. Isti obrazac kao u Exp2 i Exp3. Varijanta `tt` nije ispitana | `9c3e84d` (seed 0), `2fe0d28` (seedovi 1, 2), `notebooks/06_rtdetr_colab.ipynb` |
| 24 | 20.12. i 21.12.2026. | Asmir Prašović | exp4 / robustnost (test, seedovi 0-2) | Isti alat i poremećaji kao u Exp2 i Exp3 (samo test slika, template netaknut) za `rtdetr` i `rtdetr_template_ttd`; `src/experiment_4_rtdetr/robustness_exp4.py` | mAP@0.5, `rtdetr`: šum 20 0.960, zamućenje 2 0.922 ± 0.039, kontrast 0.5 0.959, kontrast 1.5 0.952, pomak 8 px 0.966. `ttd`: šum 20 0.989, zamućenje 2 0.989, kontrast 0.5 0.974, svjetlina 0.7 0.988, pomak 4 px 0.976, pomak 8 px 0.854 | `ttd` je otporniji od `rtdetr` na šum, zamućenje i svjetlinu, a pomak mu šteti (−13.9 boda pri 8 px), jer narušava poravnanje s templateom. Pri 8 px je ipak iznad Faster R-CNN (0.797) i YOLO `tt` (0.697), a pri kontrastu 0.5 znatno iznad njih (0.974 naspram 0.941 i 0.610). Poređenje nije kontrolisano (drugi modeli i treninzi). `rtdetr` nije osjetljiv na pomak (ne koristi template); slabost mu je kontrast 1.5 (−1.5 boda) | `results/robustness_exp4_summary.csv`, `results/exp4/robustness/`, `notebooks/06_rtdetr_colab.ipynb` |
| 25 | 20.12. i 21.12.2026. | Asmir Prašović | exp4 / osjetljivost | Test skup s cijelom slikom `44000020` i bez nje (2 varijante, 3 seeda) | mAP@0.5 se mijenja za +0.0003 do +0.0004 po seedu (`rtdetr`) i +0.0004 do +0.0025 (`ttd`); prosjek +0.0004 / +0.0013 | Mnogo manje od razlike između varijanti (2.5 boda); zaključci se ne mijenjaju | `results/exp4_sensitivity_44000020.csv` |


## Eksperiment 3: detalji

**Kontrolisano poređenje.** Isti YOLOv8n (Ultralytics 8.4.204, COCO težine `yolov8n.pt`), 100 epoha bez ranog zaustavljanja (`patience = 100`), `imgsz = 640`, batch 16, seedovi 0, 1, 2, ista podjela (752 train / 248 val po grupama, seed 42 / 500 službeni test), Colab Tesla T4. Augmentacije su zadane (mosaic, skaliranje, translacija, horizontalno okretanje), uz isključene hue i saturation i `hsv_v = 0.4`. Geometrijske augmentacije se primjenjuju na sva tri kanala istovremeno, pa test, template i razlika ostaju poravnati. Datoteke konfiguracije treninga (`args.yaml`) baselinea i `ttd` (seed 2) razlikuju se samo u putanjama. Slike s tri kanala čuvaju se kao PNG (bez gubitaka).

| Varijanta | Kanali | Šta ispituje |
|---|---|---|
| baseline | T, T, T | samo test slika (kontrola) |
| `ttd` | T, P, D | test, template i razlika |
| `tt` | T, P, T | test i template; mreža sama izračuna razliku |
| `d` | D, D, D | samo razlika slika |

T = test slika, P = template, D = |T − P|.

**Rezultati, test skup (prosjek ± odstupanje preko 3 seeda; P, R i F1 pri pragu s najboljim F1, IoU 0.5).**

| Varijanta | mAP@0.5 | mAP@0.5:0.95 | mAP@0.33 | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| baseline | 0.9615 ± 0.0042 | 0.7396 ± 0.0173 | 0.9654 | 0.9448 ± 0.0084 | 0.9288 ± 0.0110 | 0.9367 ± 0.0038 |
| `d` | 0.7016 ± 0.0108 | 0.5553 ± 0.0109 | 0.7029 | 0.7273 ± 0.0142 | 0.7394 ± 0.0240 | 0.7330 ± 0.0098 |
| `ttd` | 0.9846 ± 0.0011 | 0.7431 ± 0.0190 | 0.9869 | 0.9699 ± 0.0035 | 0.9662 ± 0.0047 | 0.9681 ± 0.0026 |
| `tt` | 0.9864 ± 0.0011 | 0.7531 ± 0.0177 | 0.9882 | 0.9770 ± 0.0039 | 0.9748 ± 0.0026 | 0.9759 ± 0.0019 |

**Rezultati, validacija (248 slika, samo dvije grupe ploča, pa nepouzdana; `best.pt` se bira po validaciji, pa su brojke optimistične).**

| Varijanta | mAP@0.5 | mAP@0.5:0.95 | Recall | F1 |
|---|---|---|---|---|
| baseline | 0.9608 ± 0.0036 | 0.7262 ± 0.0078 | 0.9056 ± 0.0029 | 0.9278 ± 0.0019 |
| `d` | 0.5071 ± 0.0123 | 0.3782 ± 0.0055 | 0.6485 ± 0.0254 | 0.6079 ± 0.0156 |
| `ttd` | 0.9733 ± 0.0001 | 0.7243 ± 0.0203 | 0.9565 ± 0.0075 | 0.9570 ± 0.0036 |
| `tt` | 0.9777 ± 0.0056 | 0.7236 ± 0.0298 | 0.9528 ± 0.0090 | 0.9616 ± 0.0044 |

**Analiza grešaka** (validacija, seed 2, baseline naspram `ttd`): tačno detektovano 94.8% naspram 96.6%, promašaji 61 naspram 27, lažne uzbune 283 naspram 136, pogrešna klasa 28 naspram 32. Najveći pad lažnih uzbuna je kod klasa pin-hole (161 na 13) i copper (35 na 10), a zamjene klasa se ne smanjuju. Obje varijante su najslabije na defektima od 50 piksela i većim (oko 85%).

**Tumačenje.**
1. Template poboljšava pronalaženje i klasifikaciju (mAP@0.5 za 2.3 do 2.5 postotna boda, recall za 3.7 do 4.6), na svakom od tri seeda.
2. Kanal razlike nije potreban: razlika `tt` i `ttd` u mAP@0.5 (0.002) je u granicama odstupanja. Nešto veći recall i F1 kod `tt` (oko 0.8 do 0.9 boda) je samo naznaka, jer su tri seeda premalo za pouzdanu tvrdnju.
3. Samo razlika slika (`d`) je znatno lošija od baselinea, i to zbog klase, a ne lokacije. Analiza grešaka (validacija, seed 2): promašeno je 43 od 1723 defekata (2.5%), a 666 (38.7%) je nađeno s pogrešnom klasom; tačno detektovano 58.9%. Najčešće zamjene su pin-hole i copper (129 i 64), open i short (88 i 62) te mousebite i spur (79 i 71), a to su parovi istog defekta u suprotnom smjeru (bakar nedostaje ili ga ima previše). Razlika D = |T − P| je apsolutna vrijednost i ne čuva predznak, pa se ti defekti ne mogu razlikovati. Zaključeno iz strukture grešaka jednog seeda, nije testirano direktno (npr. razlikom s predznakom T − P).
4. Za mAP@0.5:0.95 nema jasne razlike između baselinea, `ttd` i `tt` (razlike su u granicama odstupanja između seedova): nema jasnog poboljšanja preciznosti lokalizacije boxova.

**Ograničenja.** Skup je većinom umjetan; 66% test slika dolazi iz grupa ploča kojih nema u treningu; tri seeda daju samo grubu procjenu odstupanja; vrijeme inferencije (oko 8 do 12 ms po slici na T4) varira između pokretanja i ne uključuje pravljenje kanala, pa se ne tumači; korišten je samo YOLOv8n bez podešavanja hiperparametara. Kod varijante `d` Ultralytics tokom treninga javlja viši mAP@0.5 na validaciji (do oko 0.62, seed 0) nego zajednički evaluator za `best.pt` (0.51); razlika nije istražena.

## Eksperiment 3: robustnost

Poremećaji se primjenjuju samo na test sliku, template ostaje netaknut; isti šum za sve modele; test skup, 3 seeda. Provjera ispravnosti: "clean" mAP@0.5 se poklapa s `results.csv` za svih devet modela (razlika najviše 0.0005, kod `tt` i `ttd` 0.0000). mAP@0.5, prosjek ± odstupanje:

| Poremećaj | nivo | baseline | `tt` | `ttd` |
|---|---|---|---|---|
| neizmijenjeno | | 0.9618 ± 0.0039 | 0.9864 ± 0.0011 | 0.9846 ± 0.0011 |
| šum | 10 | 0.9179 ± 0.0088 | 0.9752 ± 0.0058 | 0.9799 ± 0.0067 |
| šum | 20 | 0.8761 ± 0.0204 | 0.9224 ± 0.0744 | 0.9129 ± 0.0380 |
| zamućenje | 2 | 0.9162 ± 0.0040 | 0.9716 ± 0.0091 | 0.9703 ± 0.0015 |
| kontrast | 0.5 | 0.8739 ± 0.0208 | 0.6096 ± 0.0967 | 0.5774 ± 0.1176 |
| kontrast | 0.75 | 0.9454 ± 0.0073 | 0.9317 ± 0.0204 | 0.9280 ± 0.0237 |
| svjetlina | 0.7 | 0.9629 ± 0.0032 | 0.9119 ± 0.0379 | 0.8582 ± 0.0259 |
| pomak (px) | 2 | 0.9617 ± 0.0044 | 0.9813 ± 0.0027 | 0.9803 ± 0.0023 |
| pomak (px) | 4 | 0.9630 ± 0.0031 | 0.9427 ± 0.0049 | 0.9505 ± 0.0044 |
| pomak (px) | 8 | 0.9611 ± 0.0023 | 0.6967 ± 0.0667 | 0.6888 ± 0.0354 |

Potpuna tabela (svi uslovi) je u `robustness_exp3_summary.md`, a graf u `robustness_exp3.png` (Drive: `results/robustness_exp3`).

**Nalazi.**
1. Prednost template slike nestaje pri pomaku od oko 3 do 4 px: pri 4 px su `tt` i `ttd` ispod baselinea na svakom seedu, pri 8 px padaju na oko 0.70. Baseline je na pomak neosjetljiv jer ne koristi template. Oko 9% parova je već pomaknuto za nekoliko piksela (EDA, poglavlje 4.5).
2. Modeli s template slikom su otporniji na šum (sigma 10: baseline −4.4 boda, `tt` −1.1) i zamućenje (radijus 2: baseline −4.6, `tt` i `ttd` oko −1.5). Pri šumu sigma 20 je rasipanje između seedova veliko pa nema zaključka.
3. Neusklađen kontrast (0.5) i svjetlina (0.7) ruše modele s template slikom, a baseline znatno manje. Hipoteza (nije testirana): poremećaj je samo na test slici, pa se template više ne podudara s njom u intenzitetu. Kontrast 1.5 i svjetlina 1.3 skoro ništa ne mijenjaju (slike su gotovo crno-bijele, pa se vrijednosti odsijecaju).
4. Kanal razlike ne poboljšava robusnost: `tt` nije bitno lošiji od `ttd` ni u jednom uslovu (najveća razlika na njegovu štetu 0.008 pri pomaku od 4 px), a pri svjetlini 0.7 je bolji.

**Ograničenja.** Tri seeda; jedan oblik neporavnanja (horizontalni pomak); poremećaji samo na test slici, pa kontrast i svjetlina ujedno ispituju neusklađenost s template slikom; varijanta `d` nije ispitana.

## Eksperiment 3: analiza osjetljivosti (slika 44000020)

Slika ima ucrtane okvire i nazive klasa u pikselima (poglavlje 4.5). Metrike na cijelom test skupu / bez slike / razlika (prosjek preko 3 seeda):

| Varijanta | mAP@0.5 | mAP@0.5:0.95 | F1 |
|---|---|---|---|
| baseline | 0.9615 / 0.9637 / +0.0021 | 0.7396 / 0.7413 / +0.0017 | 0.9367 / 0.9380 / +0.0014 |
| `ttd` | 0.9846 / 0.9855 / +0.0010 | 0.7431 / 0.7442 / +0.0011 | 0.9681 / 0.9702 / +0.0021 |
| `tt` | 0.9864 / 0.9873 / +0.0009 | 0.7531 / 0.7543 / +0.0012 | 0.9759 / 0.9777 / +0.0018 |
| `d` | 0.7016 / 0.7038 / +0.0023 | 0.5553 / 0.5572 / +0.0019 | 0.7330 / 0.7349 / +0.0018 |

Izuzimanje slike mijenja mAP@0.5 za 0.0009 do 0.0023, u granicama odstupanja između seedova, i ne mijenja zaključke poređenja varijanti.

## Eksperiment 2: detalji

**Postavke.** Faster R-CNN ResNet-50 FPN v2 (torchvision, COCO težine), glava zamijenjena za 7 klasa (pozadina i 6 defekata), ulaz skaliran na 800 px (kraća strana), prag pouzdanosti 0.01, najviše 100 detekcija po slici. Trening: 24 epohe, SGD (lr 0.01, momentum 0.9, weight decay 1e-4), batch 4, zagrijavanje 200 iteracija, lr ×0.1 od 17. i 22. epohe, mješovita preciznost (AMP), augmentacija nasumično horizontalno i vertikalno okretanje (p = 0.5, isto za sve kanale). Ista podjela kao ostali eksperimenti (752 train / 248 val po grupama, seed 42 / 500 službeni test), seedovi 0, 1, 2, Colab Tesla T4 (oko 100 s po epohi). Kod: `src/experiment_2_faster_rcnn/` (`train.py`, `predict.py`, `timing.py`, `robustness.py`).

| Varijanta | Kanali | Šta ispituje |
|---|---|---|
| `faster_rcnn` | T, T, T | samo test slika (kontrola) |
| `faster_rcnn_template` | T, P, D | test, template i razlika |

T = test slika, P = template, D = |T − P|.

**Rezultati, test skup (prosjek ± odstupanje preko 3 seeda; P, R i F1 pri pragu s najboljim F1, IoU 0.5).**

| Varijanta | mAP@0.5 | mAP@0.5:0.95 | mAP@0.33 | Precision | Recall | F1 | ms/slika (T4) |
|---|---|---|---|---|---|---|---|
| `faster_rcnn` | 0.9720 ± 0.0016 | 0.7745 ± 0.0018 | 0.9736 ± 0.0011 | 0.9484 ± 0.0031 | 0.9531 ± 0.0067 | 0.9507 ± 0.0022 | 118.6 ± 2.4 |
| `faster_rcnn_template` | 0.9929 ± 0.0010 | 0.7862 ± 0.0037 | 0.9938 ± 0.0008 | 0.9846 ± 0.0016 | 0.9818 ± 0.0027 | 0.9832 ± 0.0006 | 122.8 ± 2.2 |

**Rezultati, validacija (248 slika, samo dvije grupe ploča, pa nepouzdana; model nije biran po validaciji, uzima se zadnja epoha).**

| Varijanta | mAP@0.5 | mAP@0.5:0.95 | Recall | F1 |
|---|---|---|---|---|
| `faster_rcnn` | 0.9711 ± 0.0015 | 0.7579 ± 0.0027 | 0.9321 ± 0.0071 | 0.9423 ± 0.0049 |
| `faster_rcnn_template` | 0.9889 ± 0.0024 | 0.7703 ± 0.0023 | 0.9727 ± 0.0044 | 0.9740 ± 0.0039 |

**Analiza grešaka** (validacija, seed 0, pri pragu 0.25): bez templatea je 264 lažnih uzbuna i 47 promašaja; s templateom 108 i 21. Bez templatea je 138 od 250 lažnih uzbuna klase pin-hole, na namjernim dijelovima ploče (rupe i spojevi koji izgledaju kao defekt), pa je preciznost za pin-hole samo 0.67; s templateom 0.977. Zamjena klasa je malo (27 bez templatea). Defekti od 50 piksela i veći se pronalaze najslabije (87.2% naspram 96.6% za one ispod 30 piksela).

**Tumačenje.**
1. Template poboljšava sve metrike, na svakom seedu: na testu mAP@0.5 za 2.1 postotna boda, recall za 2.9, F1 za 3.3. Najslabiji template seed je bolji od najboljeg seeda bez templatea, i na validaciji i na testu.
2. Template najviše smanjuje lažne uzbune: model bez templatea ne zna šta je namjerno na ploči, a s template slikom vidi da ta struktura postoji i na ispravnoj ploči.
3. mAP@0.5:0.95 je s templateom bolji za oko 0.012, malo iznad odstupanja između seedova: preciznost okvira se tek malo poboljšava.
4. Vrijeme inferencije je praktično isto (razlika od 4 ms je u granicama odstupanja između mjerenja), jer je mreža ista i mijenja se samo sadržaj tri ulazna kanala.
5. U poređenju s Exp3 (isti test skup i evaluator) Faster R-CNN je tačniji (template varijanta: mAP@0.5 0.993 naprema 0.986 za YOLO `tt`, mAP@0.5:0.95 0.786 naprema 0.753), ali oko 12 puta sporiji (oko 120 ms naprema 8 do 12 ms po slici).

**Ograničenja.** Skup je većinom umjetan; tri seeda daju samo grubu procjenu odstupanja; hiperparametri nisu podešavani (zadane vrijednosti za Faster R-CNN, 24 epohe); analiza grešaka je rađena na validaciji s jednim seedom; nije isprobana varijanta bez kanala razlike (T, P, T), pa se ne zna da li je kanal D potreban. Vrijeme inferencije ne uključuje učitavanje slika i pravljenje kanala.

## Eksperiment 2: robustnost

Isti alat i poremećaji kao u Exp3 (`src/evaluation/robustness.py`): poremećaji se primjenjuju samo na test sliku, template ostaje netaknut; test skup, 3 seeda. Provjera ispravnosti: "clean" mAP@0.5 se poklapa s `results.csv` za svaki model.

| Poremećaj | nivo | `faster_rcnn` | `faster_rcnn_template` |
|---|---|---|---|
| neizmijenjeno | | 0.9720 ± 0.0016 | 0.9929 ± 0.0010 |
| šum | 10 | 0.9692 ± 0.0020 | 0.9933 ± 0.0003 |
| šum | 20 | 0.9619 ± 0.0002 | 0.9931 ± 0.0011 |
| zamućenje | 2 | 0.8748 ± 0.0108 | 0.9692 ± 0.0010 |
| kontrast | 0.5 | 0.9587 ± 0.0035 | 0.9414 ± 0.0071 |
| kontrast | 0.75 | 0.9686 ± 0.0030 | 0.9854 ± 0.0001 |
| svjetlina | 0.7 | 0.9645 ± 0.0036 | 0.9679 ± 0.0056 |
| pomak (px) | 2 | 0.9712 ± 0.0002 | 0.9889 ± 0.0002 |
| pomak (px) | 4 | 0.9718 ± 0.0022 | 0.9708 ± 0.0005 |
| pomak (px) | 8 | 0.9711 ± 0.0025 | 0.7971 ± 0.0164 |

Potpuna tabela (svi uslovi i metrike) je u `results/robustness_exp2_summary.csv`, pojedinačni seedovi u `results/exp2/robustness/`, a graf u `results/figures/exp2/robustness_exp2.png`.

**Nalazi.**
1. Prednost template slike nestaje pri pomaku od 4 px (template 0.971, bez templatea 0.972), a pri 8 px template model pada na 0.80 na svakom seedu. Model bez templatea se na pomak ne mijenja. Template pristup zato traži dobro poravnate slike.
2. Template model je otporniji na zamućenje (radijus 2: pad 0.024 naprema 0.097) i šum mu ne smeta (sigma 20: bez promjene; bez templatea pad 0.010).
3. Kontrast 0.5 je jedini uslov bez pomaka u kojem je template model lošiji od modela bez templatea (0.941 naprema 0.959). Hipoteza (nije testirana): poremećaj je samo na test slici, pa se kanal razlike mijenja po cijeloj ploči.
4. U poređenju s Exp3 (isti uslovi) Faster R-CNN s templateom pada manje od YOLO `tt`: kontrast 0.5 0.941 naprema 0.61, šum 20 0.993 naprema 0.922, svjetlina 0.7 0.968 naprema 0.912, pomak 4 px 0.971 naprema 0.943, pomak 8 px 0.797 naprema 0.70. Model bez templatea je pri zamućenju lošiji od YOLO baselinea (0.875 naprema 0.916).

**Ograničenja.** Tri seeda; jedan oblik neporavnanja (horizontalni pomak); poremećaji samo na test slici, pa kontrast i svjetlina ujedno ispituju neusklađenost test i template slike.

<!-- exp1:start -->
## Eksperiment 1: detalji

**Postavke.** Dvije faze. (1) OpenCV traži kandidate: poravnanje test i template slike faznom korelacijom, Otsu binarizacija, apsolutna razlika, prag i morfologija, povezane komponente, spajanje susjednih boxova i padding 10 px. (2) ResNet-18 (torchvision, ImageNet težine) razvrstava svaki isječak 128 x 128 u pozadinu ili jednu od 6 klasa; pouzdanost kandidata je najveća vjerovatnoća (softmax) neke od 6 klasa defekata, a preklapajući boxovi se spajaju NMS-om. Trening: 20 epoha, AdamW (lr 3e-4, weight decay 1e-4) s OneCycle rasporedom, batch 64, prva epoha s zamrznutim tijelom mreže, label smoothing 0.05. Kandidati iz train skupa se označavaju prema IoU s anotacijama (iznad praga klasa defekta, ispod praga pozadina, između se kandidat ignoriše); augmentacija je flip i rotacija za 90°. Zadnja epoha se ne uzima: čuva se epoha s najboljim makro F1 isječaka na validaciji. OpenCV u obje varijante koristi template za pronalaženje kandidata, a varijante se razlikuju samo po tome šta vidi mreža.

| Varijanta | Kanali | Šta ispituje |
|---|---|---|
| `resnet18_template` | T, P, D | test isječak, isječak template slike i njihova razlika |
| `resnet18_test` | T, T, T | samo test isječak (kontrola) |

T = test slika, P = template, D = |T − P|.

**Rezultati OpenCV koraka (validacija, recall kandidata).**

| Postupak | recall@0.5 | recall@0.33 | kandidata po slici |
|---|---|---|---|
| osnovni | 0.934 | 0.964 | 14.7 |
| + poravnanje | 0.957 | 0.982 | 11.4 |
| + spajanje boxova | 0.978 | 0.994 | 12.5 |

**Rezultati, test skup (prosjek ± odstupanje preko 3 seeda; P, R i F1 pri pragu s najboljim F1, IoU 0.5).**

| Varijanta | mAP@0.5 | mAP@0.5:0.95 | mAP@0.33 | Precision | Recall | F1 | ms/slika (T4) |
|---|---|---|---|---|---|---|---|
| `resnet18_template` | 0.964 ± 0.003 | 0.618 ± 0.002 | 0.979 ± 0.001 | 0.975 ± 0.002 | 0.959 ± 0.004 | 0.967 ± 0.001 | 26.7 ± 3.2 |
| `resnet18_test` | 0.960 ± 0.004 | 0.618 ± 0.003 | 0.975 ± 0.001 | 0.974 ± 0.002 | 0.952 ± 0.007 | 0.963 ± 0.004 | 23.8 ± 1.5 |

**Rezultati, validacija (248 slika, samo dvije grupe ploča, pa nepouzdana; epoha se bira po F1 isječaka na validaciji, ne po mAP-u).**

| Varijanta | mAP@0.5 | mAP@0.5:0.95 | Recall | F1 |
|---|---|---|---|---|
| `resnet18_template` | 0.952 ± 0.001 | 0.627 ± 0.002 | 0.951 ± 0.004 | 0.957 ± 0.002 |
| `resnet18_test` | 0.948 ± 0.001 | 0.628 ± 0.003 | 0.954 ± 0.003 | 0.955 ± 0.002 |

**Tumačenje.**
1. Razlika između varijanti je u granicama odstupanja između seedova (test 0.004, odstupanje oko 0.003 do 0.004). Za razliku od Exp2 i Exp3, template slika kao ulaz mreže ne pomaže mjerljivo, jer OpenCV već koristi template za pronalaženje kandidata, pa mreža samo potvrđuje klasu.
2. Recall je ograničen OpenCV korakom: 97.8% defekata uopće postane kandidat (IoU 0.5), a poslije klasifikacije ostaje 95.9%. Poravnanje i spajanje boxova zajedno podižu recall kandidata za 4.4 postotna boda.
3. mAP@0.5:0.95 (0.618) je znatno ispod Faster R-CNN (0.786) i YOLO `tt` (0.753), jer su OpenCV boxovi određeni pragom i morfologijom, bez regresije okvira. Pri IoU 0.5 razlika je manja: 0.964 naprema 0.993 i 0.986.
4. Povećanje s 12 na 20 epoha nije donijelo poboljšanje (validacija 0.954 ± 0.002 prije, 0.952 ± 0.001 poslije), pa usko grlo nije u treningu mreže.
5. Test je malo bolji od validacije, jer validacija ima samo dvije grupe ploča.

**Ograničenja.** Potreban je template iste ploče; recall je ograničen OpenCV korakom; vrijeme po slici uključuje cijeli OpenCV dio, pa nije direktno uporedivo s eksperimentima koji mjere samo mrežu; tri seeda; kontrole u robustnosti imaju jedan seed.

## Eksperiment 1: robustnost

mAP@0.5 na test skupu, tri seeda; kvari se samo testna slika, template ostaje netaknut. Kontrole `noalign` i `nobinarize` imaju jedan seed.

| Varijanta | clean | šum 20 | zamućenje 2 | kontrast 0.5 | svjetlina 0.7 | pomak 4 px | pomak 8 px |
|---|---|---|---|---|---|---|---|
| `resnet18_template` | 0.964 | 0.964 | 0.939 | 0.964 | 0.964 | 0.961 | 0.960 |
| `resnet18_test` | 0.960 | 0.960 | 0.908 | 0.960 | 0.960 | 0.957 | 0.956 |
| `resnet18_template_noalign` | 0.945 | 0.944 | 0.921 | 0.945 | 0.945 | 0.677 | 0.492 |
| `resnet18_template_nobinarize` | 0.960 | 0.960 | 0.802 | 0.726 | 0.949 | 0.958 | 0.958 |

1. Šum, kontrast, svjetlina i pomak ne smetaju osnovnom modelu: poravnanje faznom korelacijom otklanja pomak, a Otsu binarizacija neutralizira promjene kontrasta i svjetline.
2. Bez poravnanja model pada čim se slike pomaknu (2 px 0.889, 4 px 0.677, 8 px 0.492), kao YOLO i Faster R-CNN s templateom; poravnanje donosi i +0.019 na čistim slikama.
3. Bez binarizacije kontrast 0.5 spušta mAP@0.5 na 0.726, a zamućenje 2 na 0.802.
4. Jedina prava slabost je zamućenje 2 (0.939 s templateom, 0.908 bez).

Potpuna tabela je u `results/robustness_exp1_summary.csv`, slika u `results/figures/exp1/robustness_exp1.png`.

## Eksperiment 1: analiza osjetljivosti (slika 44000020)

Test skup sa i bez slike `44000020` (nacrtane anotacije): mAP@0.5 se mijenja za -0.00002 do +0.0006 po seedu (`results/exp1_sensitivity_44000020.csv`), u granicama odstupanja između seedova; zaključci se ne mijenjaju.
<!-- exp1:end -->

## Eksperiment 4: detalji

**Postavke.** RT-DETR-L (Ultralytics 8.4.204, COCO težine `rtdetr-l.pt`), 640 × 640, 50 epoha, batch 8, `patience` 100 (bez ranog zaustavljanja), seedovi 0, 1 i 2, iste augmentacije kao u Exp3 (hue i saturation isključeni). Podjela: 752 slike za trening, 248 za validaciju, 500 službeni test. Colab T4, oko 60 s po epohi, vršna GPU memorija oko 6.7 GB. Predikcije: prag 0.001, najviše 100 detekcija po slici; RT-DETR nema NMS. Zajednički evaluator, P, R i F1 pri pragu s najboljim F1 (IoU 0.5).

| Varijanta | Kanali | Šta ispituje |
|---|---|---|
| `rtdetr` | T, T, T | samo testna slika (kontrola) |
| `rtdetr_template_ttd` | T, P, D | testna slika, template i razlika |

T = test slika, P = template, D = |T − P|. Dataset s tri kanala pravi se istom funkcijom kao za YOLO.

**Rezultati, test skup (prosjek ± odstupanje preko 3 seeda).**

| Varijanta | mAP@0.5 | mAP@0.5:0.95 | mAP@0.33 | Precision | Recall | F1 | ms/slika (T4) |
|---|---|---|---|---|---|---|---|
| `rtdetr` | 0.967 ± 0.008 | 0.726 ± 0.038 | 0.973 ± 0.005 | 0.963 ± 0.006 | 0.931 ± 0.016 | 0.947 ± 0.010 | 43.0 ± 1.2 |
| `rtdetr_template_ttd` | 0.993 ± 0.002 | 0.752 ± 0.038 | 0.995 ± 0.002 | 0.987 ± 0.002 | 0.984 ± 0.001 | 0.986 ± 0.002 | 43.0 ± 1.0 |

**Rezultati, validacija (248 slika, samo dvije grupe ploča, pa nepouzdana).**

| Varijanta | mAP@0.5 | mAP@0.5:0.95 | Recall | F1 |
|---|---|---|---|---|
| `rtdetr` | 0.962 ± 0.006 | 0.696 ± 0.038 | 0.919 ± 0.010 | 0.932 ± 0.012 |
| `rtdetr_template_ttd` | 0.984 ± 0.002 | 0.739 ± 0.029 | 0.970 ± 0.008 | 0.973 ± 0.003 |

**Tumačenje.**
1. Template slika poboljšava pronalaženje i klasifikaciju: mAP@0.5 raste za oko 2.5 postotna boda, a recall za 5.3, na svakom seedu (najslabiji seed s templateom, 0.990, bolji je od najboljeg bez njega, 0.976). Isti obrazac kao u Exp2 i Exp3.
2. Za mAP@0.5:0.95 nema jasne razlike (0.726 naspram 0.752 uz odstupanje 0.038 između seedova), pa nema jasnog poboljšanja preciznosti lokalizacije boxova.
3. `rtdetr_template_ttd` (0.993) je na nivou Faster R-CNN s templateom (0.993) i iznad YOLO `tt` (0.986); `rtdetr` (0.967) je blizu YOLO baselinea (0.962) i ispod Faster R-CNN bez templatea (0.972). Modeli se razlikuju po veličini i treningu (50 naspram 100 epoha kod YOLO-a), pa se razlika ne pripisuje samo arhitekturi. RT-DETR je oko 43 ms po slici, YOLO oko 9 ms, a Faster R-CNN oko 120 ms.
4. Trening varijante `rtdetr` je nestabilan: `best.pt` je izabran u epohama 8, 9 i 20, a mAP@0.5:0.95 na validaciji pri kraju treninga je oko 0.59 do 0.61 (izabrani checkpointi 0.67 do 0.74). Veliko rasipanje mAP@0.5:0.95 između seedova dolazi uglavnom od izbora checkpointa.
5. Pri pragu pouzdanosti 0.25 `rtdetr` ima nisku preciznost (oko 0.72 na seedovima 0 i 1), a najbolji F1 postiže tek pri pragu od oko 0.6 do 0.76, pa je slabije kalibrisan.

**Ograničenja.** Skup je većinom umjetan; 3 seeda su gruba procjena odstupanja; RT-DETR-L je trenirao 50 epoha s batchom 8, a YOLOv8n u Exp3 100 s batchom 16 (razliku u odnosu na Exp3 ne treba tumačiti kao razliku arhitektura); hiperparametri nisu podešavani, a trening je nestabilan; varijanta `tt` i ablacija kanala nisu ispitane; vrijeme ne uključuje pravljenje kanala; validacija ima samo dvije grupe ploča.

## Eksperiment 4: robustnost

mAP@0.5 na test skupu, tri seeda; kvari se samo testna slika, template ostaje netaknut. Red `clean` svakog modela poklapa se s test redom u `results.csv`.

| Varijanta | clean | šum 20 | zamućenje 2 | kontrast 0.5 | svjetlina 0.7 | pomak 4 px | pomak 8 px |
|---|---|---|---|---|---|---|---|
| `rtdetr` | 0.967 | 0.960 | 0.922 | 0.959 | 0.966 | 0.967 | 0.966 |
| `rtdetr_template_ttd` | 0.993 | 0.989 | 0.989 | 0.974 | 0.988 | 0.976 | 0.854 |

1. `rtdetr_template_ttd` ostaje iznad `rtdetr` u gotovo svim uslovima; zamućenje 2 gubi 0.3 boda, a `rtdetr` 4.6 (uz veliko rasipanje: ±0.039).
2. Pomak testne slike je slabost samo varijante s templateom: pri 4 px gubi 1.6 boda, a pri 8 px 13.9 (0.854). `rtdetr` je na pomak neosjetljiv, jer ne koristi template. Pad je manji nego kod Faster R-CNN (0.797) i YOLO `tt` (0.697) pri 8 px.
3. Kontrast 0.5 šteti `ttd` (−1.8 boda) više nego `rtdetr` (−0.8), ali je i dalje mnogo bolji od Faster R-CNN (0.941) i YOLO `tt` (0.610).
4. Slabost varijante `rtdetr` je kontrast 1.5 (0.952, −1.5 boda, na svakom seedu).

Potpuna tabela je u `results/robustness_exp4_summary.csv`, slika u `results/figures/exp4/robustness_exp4.png`.

## Eksperiment 4: analiza osjetljivosti (slika 44000020)

Test skup sa i bez slike `44000020` (nacrtane anotacije): mAP@0.5 se mijenja za +0.0003 do +0.0004 po seedu za `rtdetr` i +0.0004 do +0.0025 za `rtdetr_template_ttd` (`results/exp4_sensitivity_44000020.csv`). To je mnogo manje od razlike između varijanti (2.5 boda), pa se zaključci ne mijenjaju.