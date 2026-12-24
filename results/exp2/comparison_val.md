| Eksperiment | Varijanta | seedova | mAP@0.5 | mAP@0.5:0.95 | mAP@0.33 | P | R | F1 | ms/slika |
|---|---|---|---|---|---|---|---|---|---|
| exp2 | faster_rcnn_template | 3 | 0.989 ± 0.002 | 0.770 ± 0.002 | 0.992 ± 0.002 | 0.975 ± 0.005 | 0.973 ± 0.004 | 0.974 ± 0.004 | 122.8 ± 2.2 |
| exp2 | faster_rcnn | 3 | 0.971 ± 0.002 | 0.758 ± 0.003 | 0.976 ± 0.001 | 0.953 ± 0.003 | 0.932 ± 0.007 | 0.942 ± 0.005 | 118.6 ± 2.4 |

Skup: `val`. Vrijednosti su prosjek ± odstupanje preko seedova; P, R i F1 su pri pragu pouzdanosti s najboljim F1 (IoU 0.5). Razlike manje od odstupanja između seedova ne treba tumačiti kao poboljšanje.
Hardver: Tesla T4, x86_64.
