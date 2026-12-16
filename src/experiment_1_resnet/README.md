# Eksperiment 1: OpenCV + ResNet-18

## Tok
1. **Binarizacija** (Otsu) obje slike, radi otpornosti na svjetlinu i kontrast.
2. **Poravnanje** templatea faznom korelacijom (prihvata se samo ako smanji razliku za bar 20%).
3. **Kandidati**: `|test - template|`, prag, otvaranje i zatvaranje, povezane komponente; preklopljeni boxovi se dodatno spajaju.
4. **Isječci** 128×128 s 3 kanala: test, template, razlika.
5. **ResNet-18** (ImageNet težine): pozadina + 6 klasa.
6. **NMS** i evaluacija zajedničkim kodom (`src/evaluation`).

## Pokretanje
Otvoriti `notebooks/01_resnet18_colab.ipynb` u Google Colabu (T4 GPU) i pokrenuti *Run all* (8 koraka). Postavke i raspored fajlova na Driveu su u `docs/POKRETANJE.md`, odjeljak 5.

Testovi lokalno:

    python -m pytest src/experiment_1_resnet/tests -q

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

## Fajlovi
| Fajl | Sadržaj |
|---|---|
| `config.py` | hiperparametri |
| `opencv_pipeline.py` | poravnanje, kandidati, isječci |
| `dataset.py` | oznake i PyTorch Dataset |
| `model.py` | ResNet-18 |
| `train.py` | treniranje, spremanje i ponovno učitavanje težina |
| `predict.py` | detektor i predikcije |
| `experiment.py` | evaluacija, grafikoni, robusnost i upis u dokumentaciju |

## Rezultati
| Gdje | Šta |
|---|---|
| `results/results.csv` | redovi `exp1` (upisuje `python -m src.evaluation.compare add`) |
| `results/exp1_*.csv`, `results/robustness_exp1_summary.csv` | recall OpenCV koraka, treniranje, robusnost, osjetljivost |
| `results/figures/exp1/` | grafikoni |
| Google Drive | težine, predikcije po slici, slike grešaka |

## OpenCV recall kandidata (validacija, IoU 0.5)
| Osnovno | + poravnanje | + spajanje boxova |
|---|---|---|
| 93.4% | 95.7% | 97.8% |
