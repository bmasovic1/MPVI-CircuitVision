# Eksperiment 2: Faster R-CNN

## Tok
1. **Ulaz** 640 × 640, 3 kanala: `test` (T, T, T) ili `template` (T, P, |T − P|).
2. **Faster R-CNN** ResNet-50 FPN v2 (torchvision, COCO težine), zadnji sloj zamijenjen: pozadina + 6 klasa.
3. **Trening** 24 epohe, SGD, seedovi 0, 1 i 2; koriste se težine nakon zadnje epohe.
4. **Evaluacija** zajedničkim kodom (`src/evaluation`).

## Pokretanje
Otvoriti `notebooks/05_faster_rcnn_colab.ipynb` u Google Colabu (T4 GPU). Postavke su i u `docs/POKRETANJE.md`.

Testovi lokalno:

    python -m pytest src/experiment_2_faster_rcnn/tests -q

Isto iz komandne linije (na računaru s GPU-om)

```bash
python scripts/download_data.py
python -m src.experiment_2_faster_rcnn.train --epochs 24 --seed 0 --out runs/exp2/test_seed0
python -m src.experiment_2_faster_rcnn.train --epochs 24 --seed 0 --input template --out runs/exp2/template_seed0
python -m src.experiment_2_faster_rcnn.predict --weights runs/exp2/test_seed0/model_final.pth --split val
python -m src.experiment_2_faster_rcnn.timing --weights runs/exp2/test_seed0/model_final.pth
python -m src.experiment_2_faster_rcnn.robustness --weights runs/exp2/test_seed0/model_final.pth --split test --out results/exp2/robustness/robustness_exp2_faster_rcnn_seed0.csv
```

Robusnost se ispituje tako da se mijenja samo testna slika, a template ostaje nepromijenjen. To treba imati u vidu kod pada rezultata pri pomaku slike.

## Fajlovi
| Fajl | Sadržaj |
|---|---|
| `dataset.py` | DeepPCB za torchvision, sastavljanje kanala |
| `model.py` | Faster R-CNN |
| `train.py` | treniranje i nastavak prekinutog treninga |
| `predict.py` | predikcije u zajedničkom formatu |
| `timing.py` | vrijeme inferencije |
| `robustness.py` | robusnost na poremećaje testne slike |

## Rezultati
| Gdje | Šta |
|---|---|
| `results/results.csv` | redovi `exp2` |
| `results/exp2/` | sažetak robusnosti, `robustness/` po seedovima, `figures/` |
| [Google Drive](https://drive.google.com/drive/folders/1jdwBfb-q650OUElFqp5N68EJ4mKSL4Ue?usp=sharing) | težine, predikcije, analize |

## Test skup (prosjek 3 seeda)
| Varijanta | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | F1 | ms/slika (T4) |
|---|---|---|---|---|---|---|
| `faster_rcnn` | 0.972 ± 0.002 | 0.774 ± 0.002 | 0.948 ± 0.003 | 0.953 ± 0.007 | 0.951 ± 0.002 | 118.6 ± 2.4 |
| `faster_rcnn_template` | 0.993 ± 0.001 | 0.786 ± 0.004 | 0.985 ± 0.002 | 0.982 ± 0.003 | 0.983 ± 0.001 | 122.8 ± 2.2 |

Precision, recall i F1 su pri pragu s najboljim F1 (IoU 0.5). Vrijeme ne uključuje učitavanje slika ni pravljenje kanala.
