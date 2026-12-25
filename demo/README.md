# Demo

Aplikacija za jednu sliku ploče i njen template prikazuje detekcije sva četiri eksperimenta (varijante s templateom, seed 0).

## Pokretanje na Colabu

1. Otvoriti `notebooks/08_demo_colab.ipynb` u Colabu (File → Open notebook → GitHub).
2. Runtime → Change runtime type → T4 GPU, zatim Runtime → Run all.
3. Kad se u zadnjoj ćeliji ispiše `Running on public URL: https://....gradio.live`, otvoriti taj link u novom tabu.

Link radi dok je zadnja ćelija pokrenuta. Težine se preuzimaju s javnih Drive foldera tima, pa Drive ne treba povezivati.

## Slike za probu

U aplikaciji se može kliknuti na gotov primjer, ili preuzeti slike iz [`primjeri/`](primjeri) i učitati ih ručno:

| Fajl | Sadržaj |
|---|---|
| `<id>_test.jpg` | slika ploče s defektima |
| `<id>_temp.jpg` | template (ispravna ploča) |
| `<id>.txt` | stvarni defekti: `x1 y1 x2 y2 tip` (1 open, 2 short, 3 mousebite, 4 spur, 5 copper, 6 pin-hole) |

Uvijek se učitava par s istim `<id>`. Primjeri su iz test skupa, pa nisu korišteni u treningu.

## Ograničenja

- Modeli su trenirani samo na DeepPCB slikama (crno-bijele, poravnate, 640x640). Za obične fotografije ploča rezultati nisu ispitani.
- Prikazano vrijeme je jedno mjerenje i uključuje pripremu ulaza. Za poređenje brzine koristiti `results/results.csv`.

Izvor slika: [DeepPCB](https://github.com/tangsanli5201/DeepPCB), Copyright (c) 2018 tangsanli5201, MIT licenca; autori navode da
je skup namijenjen samo za istraživanje.
