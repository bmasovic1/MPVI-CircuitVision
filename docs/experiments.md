# Dnevnik eksperimenata

Svaki eksperiment: datum, ko, šta je promijenjeno, rezultat, zaključak. Stare unose ne brišemo, dopisujemo ispravke.
Svi eksperimenti se mjere istim metrikama i na istom validacijskom skupu (`docs/FORMAT.md`); test skup samo za konačno poređenje.

| # | Datum | Ko | Eksperiment / varijanta | Šta je promijenjeno | Rezultat (mAP@0.5 / F1) | Zaključak / sljedeći korak | Commit / notebook |
|---|-------|----|--------------------------|----------------------|--------------------------|----------------------------|-------------------|
| 1 | 2026-12-04 | Hatab Yahia-Aissa | Exp2 Faster R-CNN, probni (3 epohe) | Prva verzija: ResNet-50 FPN v2 (COCO težine), slika 800 px, SGD lr 0.01, batch 4, flip augmentacija, seed 0, Colab T4 (~100 s po epohi) | 0.957 / 0.919 (najbolji F1, conf 0.79); mAP@0.5:0.95 0.703 | Cijeli put (trening, predikcije, evaluacija) radi; 401 lažna uzbuna pri conf 0.25. Sljedeće: puni trening | trening `b744c84`, predikcije `f299450` |
| 2 | 2026-12-05 | Hatab Yahia-Aissa | Exp2 Faster R-CNN, run1 (24 epohe) | Iste postavke, 24 epohe; lr x0.1 od 17. i 22. epohe; trening prekinut kod 16. epohe i nastavljen s `--resume` | 0.971 / 0.940 (najbolji F1, conf 0.98); mAP@0.5:0.95 0.757; mAP@0.33 0.975 | Bolje od probnog po svim metrikama (promašeno 47 umjesto 91, lažnih uzbuna 264 umjesto 401). Najslabiji pin-hole: P 0.67 pri conf 0.25. Sljedeće: poboljšanja | `f299450`, Drive `exp2/run1` |
