# Eksperiment 3: YOLO s referentnom slikom

## Tok
1. **Ulaz** 640 × 640, 3 kanala od testne slike (T), template slike (P) i razlike D = |T − P|.
2. **Četiri varijante**: baseline (T, T, T), `ttd` (T, P, D), `tt` (T, P, T), `d` (D, D, D). Mijenja se samo ulaz.
3. **YOLOv8n** (COCO težine), 100 epoha, batch 16, seedovi 0, 1 i 2.
4. **Evaluacija** zajedničkim kodom (`src/evaluation`).

## Pokretanje
Notebookovi (Google Colab, T4 GPU): `02_yolo_baseline_colab`, `03_yolo_template_colab` i `04_robustness_colab` u folderu `notebooks/`. Postavke su i u `docs/POKRETANJE.md`.

Testovi lokalno:

    python -m pytest src/experiment_3_yolo_template/tests -q

Isto iz komandne linije (na računaru s GPU-om)

```bash
python scripts/download_data.py
python -m src.data.to_yolo
python -m src.experiment_3_yolo_template.yolo_baseline run --seeds 0 1 2 --splits val test
python -m src.experiment_3_yolo_template.yolo_template run --mode ttd --seeds 0 1 2 --splits val test   # isto za tt i d
python -m src.experiment_3_yolo_template.robustness_exp3 run --variants tt baseline ttd --seeds 0 1 2 --runs-dir runs
python -m src.experiment_3_yolo_template.robustness_exp3 summary --variants baseline tt ttd
python -m src.experiment_3_yolo_template.sensitivity --results-dir results
```

Sažetak nastaje u `results/exp3/robustness/`; u repozitorij se kopira kao `results/exp3/robustness_summary.csv`.

Robusnost je testirana na tri varijante: baseline, `tt` i `ttd` (ne na `d`).

## Fajlovi
| Fajl | Sadržaj |
|---|---|
| `yolo_baseline.py` | baseline: trening, predikcije, evaluacija |
| `yolo_template.py` | varijante s templateom i ablacija ulaza |
| `robustness_exp3.py` | robusnost i graf |
| `sensitivity.py` | test skup sa i bez slike 44000020 |

## Rezultati
| Gdje | Šta |
|---|---|
| `results/results.csv` | redovi `exp3` |
| `results/exp3/` | sažetak robusnosti i `figures/` |
| [Google Drive](https://drive.google.com/drive/folders/17yWHl91H85XOvYfQihRyCDrlnpBDEK_6?usp=sharing) | težine, predikcije, analize |

## Test skup (prosjek 3 seeda)
| Varijanta | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | F1 | ms/slika (T4) |
|---|---|---|---|---|---|---|
| baseline | 0.962 ± 0.004 | 0.740 ± 0.017 | 0.945 ± 0.008 | 0.929 ± 0.011 | 0.937 ± 0.004 | 9.1 ± 1.4 |
| `ttd` | 0.985 ± 0.001 | 0.743 ± 0.019 | 0.970 ± 0.004 | 0.966 ± 0.005 | 0.968 ± 0.003 | 8.3 ± 0.5 |
| `tt` | 0.986 ± 0.001 | 0.753 ± 0.018 | 0.977 ± 0.004 | 0.975 ± 0.003 | 0.976 ± 0.002 | 9.8 ± 2.0 |
| `d` | 0.702 ± 0.011 | 0.555 ± 0.011 | 0.727 ± 0.014 | 0.739 ± 0.024 | 0.733 ± 0.010 | 9.3 ± 1.9 |

Precision, recall i F1 su pri pragu s najboljim F1 (IoU 0.5). Vrijeme ne uključuje pravljenje kanala.
