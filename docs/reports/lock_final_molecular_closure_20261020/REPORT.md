# LOCK: qualifica molecolare conclusiva e congelamento

## Decisione

**Chiuso come modello esplorativo numericamente qualificato.** Non si dichiara
accuratezza sperimentale per questo Hamiltoniano compatto a sette parametri.
La riproduzione BELGI sul dataset completo appartiene al diverso benchmark
RAM già archiviato; questo controllo non lo sostituisce.

## Unica prova e budget

- Molecola: 2-metilfurano; input B3LYP/aug-cc-pVTZ già archiviati, DOI
  10.3390/molecules27113591, con hash delle fonti primarie.
- 53 frequenze: **34 training e 19 escluse**, ruoli congelati prima del fit.
- Ripresa dall'ultimo checkpoint; nessun nuovo calcolo QM, nessun nuovo termine.
- 7 valutazioni nel fit finale, dopo le 3 preliminari,
  entro il budget totale di 30. Tempo del fit finale: 2.534 s.
- I sette predicati QM entrano una sola volta: rimossi i cinque prior di
  variabile che duplicavano la stessa informazione.
- Intensità sperimentali e nuove geometrie cartesiane non sono disponibili
  in questo input: si usano costanti d'inerzia e asse interno QM pubblicati.

## Esito quantitativo

| Insieme | n | RMS QM / MHz | RMS raffinato / MHz |
|---|---:|---:|---:|
| Training | 34 | 283.025337 | 3.910541 |
| Righe escluse | 19 | 249.210498 | 3.361431 |

Il riferimento ampliato riproduce entrambi gli RMS. La massima variazione
48 -> 72 punti, conservando ogni spazio LAM completo, è
**1.062e-07 MHz**, sotto il budget di 0.01 MHz.
Il replay indipendente della predizione dal restart differisce di
0.0 MHz. Il rango sperimentale e aumentato è 7.
La correzione residua di Gauss–Newton ha norma whitened
0.001240 e massimo spostamento di riga
0.000676 sigma, entro 0.1 e 0.01.
L'overlap principale minimo registrato è 0.999999999800.

La vecchia contrazione a nove stati differisce fino a
40.151508 MHz ai parametri finali:
**non viene adottata nella configurazione congelata**. Il solver completo
nella rappresentazione disponibile evita di certificare quella riduzione.

## Parametri fisici

| Parametro | Unità | QM iniziale | Raffinato | Spostamento / sigma QM | Limite attivo |
|---|---|---:|---:|---:|---|
| A_qm_scale | MHz | 8871.678 | 8790.7014 | -0.304 | no |
| B_qm_scale | MHz | 3548.74 | 3542.8158 | -0.056 | no |
| C_qm_scale | MHz | 2575.2 | 2565.3751 | -0.127 | no |
| F_qm_scale | MHz | 170257 | 136205.6 | -4.000 | sì |
| rho_a_qm_scale | dimensionless | 0.054732262 | 0.05522663 | 0.090 | no |
| V3_qm_scale | cm-1 | 376.12 | 321.64796 | -0.724 | no |
| V6_qm_scale | cm-1 | -1.49 | -5.9677252 | 15.026 | no |

## Interpretazione e arresto

Il miglioramento sulle righe escluse è circa
74.1 volte.
Resta però un RMS di 3.36 MHz contro incertezze di 0.1 MHz. F raggiunge il
limite inferiore di 0.8 del valore QM, mentre V6 si sposta di circa 15 sigma
rispetto al predicato dichiarato. Questi parametri compensano anche
l'incompletezza del modello: non si presentano come una revisione indipendente
accurata delle quantità elettroniche.

La covarianza usa le sei direzioni libere condizionate al valore di F al
confine. I contributi sperimentali e dei predicati sono separati; la quota
QM della varianza di V6 è circa 50.8%. Gli intervalli locali condizionati
coprono 0/19 frequenze escluse: l'errore fisico mancante non è stato
calibrato e non viene nascosto aumentando artificialmente le barre d'errore.
Il residuo non è dominato dall'errore numerico della base.

La decisione finale è **arresto**, con configurazione numerica, dati, residui,
parametri, linearizzazione e checkpoint congelati. Nessuna ulteriore ricerca
di parametri, modifica molecola-specifica o campagna QM è necessaria per
questa chiusura di perimetro. Un modello accurato diverso richiederebbe un
nuovo obiettivo scientifico esplicito.

## Riproduzione

Dalla radice del repository, con i pacchetti nano-MATRIX installati:

```sh
python examples/lock/final_molecular_closure/run.py --out build/lock_final_molecular_replay
```

Il programma verifica gli hash degli input e riparte dal checkpoint archiviato;
non ripete il fit da parametri QM iniziali. Richiede l'estensione nativa già
qualificata. `request.json`, `restart.json`, `checkpoint.json` e
`linearization.npz` preservano configurazione e stato. `residuals.csv`,
`parameters.csv`, `information.json` e `prediction_uncertainty.json`
conservano la qualifica completa, con le limitazioni sopra dichiarate.
