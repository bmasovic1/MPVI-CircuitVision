# Rezultati

| Putanja | Sadržaj |
|---|---|
| `results.csv` | svi rezultati, po varijanti, seedu i skupu |
| `comparison/` | poređenje sva četiri eksperimenta |
| `exp1/` do `exp4/` | po eksperimentu: CSV-ovi i podfolderi ispod |
| `expN/figures/` | grafikoni i slike; matrice konfuzije, PR po klasama i primjeri grešaka prave se sa `scripts/make_figures.py` |
| `expN/robustness/` | robusnost po varijanti i seedu |
| `expN/training/` | tok treniranja po epohama (`<varijanta>_seed<N>.csv`) za eksperimente 3 i 4; eksperiment 1 ima `exp1/training.csv`, a eksperiment 2 samo graf `figures/training_curves.png` |

Slike za pojedinačni model (matrica konfuzije, PR po klasama, greške, krive treniranja) odnose se na seed 0.
Metrike u `results.csv` i poređenja koriste sva tri seeda.
