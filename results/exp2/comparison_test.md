| Eksperiment | Varijanta | seedova | mAP@0.5 | mAP@0.5:0.95 | mAP@0.33 | P | R | F1 | ms/slika |
|---|---|---|---|---|---|---|---|---|---|
| exp2 | faster_rcnn_template | 3 | 0.993 ± 0.001 | 0.786 ± 0.004 | 0.994 ± 0.001 | 0.985 ± 0.002 | 0.982 ± 0.003 | 0.983 ± 0.001 | 122.8 ± 2.2 |
| exp2 | faster_rcnn | 3 | 0.972 ± 0.002 | 0.774 ± 0.002 | 0.974 ± 0.001 | 0.948 ± 0.003 | 0.953 ± 0.007 | 0.951 ± 0.002 | 118.6 ± 2.4 |

Skup: `test`. Vrijednosti su prosjek ± odstupanje preko seedova; P, R i F1 su pri pragu pouzdanosti s najboljim F1 (IoU 0.5). Razlike manje od odstupanja između seedova ne treba tumačiti kao poboljšanje.
Hardver: Tesla T4, x86_64.
