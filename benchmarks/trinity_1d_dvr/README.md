# Controllo DVR indipendente delle intensità 1D

`compare.py` risolve un potenziale quartico e un dipolo cubico noti
su una griglia sinc DVR in coordinata adimensionale. Confronta
energie, momenti e intensità delle prime due transizioni con le
equazioni algebriche 1D di TRINITY. Il calcolo non usa le matrici
degli operatori armonici di TRINITY per costruire il riferimento DVR.

```sh
python3 -m benchmarks.trinity_1d_dvr.compare
```

La griglia 301/401 e il confronto dei confini |q|=7/8 a passo fisso
sono convergenti entro 1e-9 cm⁻¹ per le energie.
Le equazioni chiuse coincidono con i momenti TRINITY entro 1e-12 au.
Le differenze finite rispetto al DVR crescono con l'intensità della
perturbazione e sono riportate in `comparison.json`.
