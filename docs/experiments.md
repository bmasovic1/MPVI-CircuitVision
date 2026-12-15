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
