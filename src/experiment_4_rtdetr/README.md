# Eksperiment 4: RT-DETR

## Tok
1. **Ulaz** 640 × 640, 3 kanala: (T, T, T) ili (T, P, |T − P|), isto pravljenje kanala kao u eksperimentu 3.
2. **RT-DETR-L** (COCO težine), transformer dekoder bez NMS-a.
3. **Trening** 50 epoha, batch 8, seedovi 0, 1 i 2. Zadane vrijednosti skripte su 100 i 16, pa se zadaju parametrima.
4. **Evaluacija** zajedničkim kodom (`src/evaluation`).

## Pokretanje
Notebookovi: `notebooks/06_rtdetr_colab.ipynb` (T4 GPU) i `notebooks/07_rtdetr_figures.ipynb` (bez GPU-a). Postavke su i u `docs/POKRETANJE.md`.

Testovi lokalno:

    python -m pytest src/experiment_4_rtdetr/tests -q

Isto iz komandne linije (na računaru s GPU-om)

```bash
python scripts/download_data.py
python -m src.data.to_yolo
python -m src.experiment_4_rtdetr.rtdetr run --seeds 0 1 2 --epochs 50 --batch 8 --splits val test
python -m src.experiment_4_rtdetr.rtdetr_template run --mode ttd --seeds 0 1 2 --epochs 50 --batch 8 --splits val test
python -m src.experiment_4_rtdetr.robustness_exp4 run --variants rtdetr ttd --seeds 0 1 2 --runs-dir runs
python -m src.experiment_4_rtdetr.robustness_exp4 summary --variants rtdetr ttd
python -m src.experiment_4_rtdetr.sensitivity --results-dir results
```

Sažetak nastaje u `results/exp4/robustness/`; u repozitorij se kopira kao `results/exp4/robustness_summary.csv`.

## Fajlovi
| Fajl | Sadržaj |
|---|---|
| `rtdetr.py` | varijanta bez templatea: trening, predikcije, evaluacija |
| `rtdetr_template.py` | varijante s templateom |
| `robustness_exp4.py` | robusnost i graf |
| `sensitivity.py` | test skup sa i bez slike 44000020 |

## Rezultati
| Gdje | Šta |
|---|---|
| `results/results.csv` | redovi `exp4` |
| `results/exp4/` | sažetak robusnosti, `robustness/` po seedovima, osjetljivost, `figures/` |
| [Google Drive](https://drive.google.com/drive/folders/1YOYQU9bU6BOeHokmQpvjSk1iqG29z2E4?usp=sharing) | težine, predikcije, analize |

## Test skup (prosjek 3 seeda)
| Varijanta | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | F1 | ms/slika (T4) |
|---|---|---|---|---|---|---|
| `rtdetr` | 0.967 ± 0.008 | 0.725 ± 0.038 | 0.963 ± 0.006 | 0.931 ± 0.016 | 0.947 ± 0.010 | 43.0 ± 1.2 |
| `rtdetr_template_ttd` | 0.993 ± 0.002 | 0.752 ± 0.038 | 0.987 ± 0.002 | 0.984 ± 0.001 | 0.986 ± 0.002 | 43.0 ± 1.0 |

Precision, recall i F1 su pri pragu s najboljim F1 (IoU 0.5). Vrijeme ne uključuje pravljenje kanala.

**Uporedivost s eksperimentom 3:** RT-DETR-L je treniran 50 epoha s batchom 8, a YOLOv8n 100 epoha s batchom 16, i modeli se razlikuju po veličini. Razlike se zato ne mogu pripisati samo arhitekturi.
