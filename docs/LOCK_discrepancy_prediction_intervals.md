# Intervalli predittivi con discrepanza fisica

LOCK offre `spectroscopic_discrepancy_features` e `spectral_discrepancy_intervals` nell'API pubblica. La procedura usa tre insiemi separati per blocchi fisici: fit dell'Hamiltoniano, calibrazione della discrepanza, verifica finale. Occorre un fit fisico convergente prima della calibrazione.

## Metodo

Il kernel RBF è indipendente fra famiglie dichiarate. Ampiezza e scale automatiche usano soltanto la calibrazione; le risposte di verifica non modificano gli intervalli. Le caratteristiche automatiche comprendono le etichette comuni J/N, K/Ka/Kc e v. Le etichette opzionali assenti vengono segnalate. Sistemi diversi hanno blocchi e famiglie distinti; per blend o stati senza etichette fornire esplicitamente caratteristiche, famiglie e blocchi.

La covarianza fornita deve descrivere i **residui**, includendo rumore, incertezza parametrica e correlazioni pertinenti. Il codice condiziona congiuntamente covarianza nota e discrepanza, conservando i termini incrociati: non somma due volte l'incertezza parametrica. L'integrazione nel fit conserva le correlazioni fra righe del fit e righe escluse.

Il centro pubblico resta la frequenza dell'Hamiltoniano. La semilarghezza è |media condizionale del residuo| + quantile normale × deviazione standard condizionale + eventuale inviluppo numerico. Non si modificano parametri fisici o prior QM. L'incertezza degli iperparametri GP è esclusa.

Il supporto richiede appartenenza all'inviluppo convesso delle caratteristiche di calibrazione della stessa famiglia. Famiglie nuove ed estrapolazioni ricevono `supported_intervals_MHz=None`; `conditional_intervals_MHz` resta una diagnostica condizionale. I trend sono descrittivi e segnalano eventuale collinearità.

Separatamente, il quantile dei massimi standardizzati per blocco usa l'ordine ceil((B+1)×confidence), senza interpolazione. Al 95% servono almeno 19 blocchi per un quantile finito. L'intercambiabilità non è dimostrata automaticamente: `coverage_guaranteed` rimane falso. Nessun inviluppo numerico fornito significa budget incompleto.

## Integrazione nel fit

```python
request['structured_discrepancy'] = {
    'calibration_indices': calibration_rows,
    'validation_indices': final_validation_rows,
    'block_keys': physical_blocks,
    'intervals': {
        'confidence': 0.95,
        'validation_status': 'retrospective',
    },
}
```

Entrambi gli insiemi esclusi devono avere `role='validation'` nel fit nativo. Le liste indicizzano le osservazioni originali. Blocchi del fit, della calibrazione e della verifica devono essere disgiunti. Caratteristiche e famiglie sono automatiche, oppure si possono passare `features`, `feature_names`, `groups` e `block_keys`. Un eventuale `numerical_envelope_MHz` contiene un valore non negativo per osservazione originale.

L'API indipendente accetta anche interrogazioni future con residui NaN, purché tutti i residui di calibrazione e verifica siano finiti. Non usa le risposte future nella calibrazione.

## Esempio riproducibile

La qualifica molecolare, inclusi gli esiti negativi, è in `docs/reports/lock_discrepancy_calibration_20261020/REPORT.md`. Per ripetere solo la calibrazione, senza fit:

```sh
python examples/lock/discrepancy_calibration/replay.py --inputs docs/reports/lock_discrepancy_calibration_20261020/fold_1/calibration_inputs.npz --out build/discrepancy_replay.json
```

Il runner `run.py --out ...` ripete invece i tre fit con budget dichiarato; restituisce codice 1 se almeno un fit non converge. Non è necessario ripeterli per consultare gli esiti conservati.

## Riferimenti metodologici

- Rasmussen e Williams, *Gaussian Processes for Machine Learning* (2006), [testo degli autori](https://gaussianprocess.org/gpml/chapters/).
- Shafer e Vovk, *A Tutorial on Conformal Prediction* (2008), [JMLR](https://jmlr.org/papers/v9/shafer08a.html).
