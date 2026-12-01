# Qualifica della discrepanza predittiva LOCK — 20 ottobre 2026

Implementazione generale: calibrazione correlata della discrepanza fisica, separazione di blocchi fra fit/calibrazione/verifica, diagnostica dei trend e riconoscimento delle estrapolazioni. Le frequenze fisiche e i parametri QM restano invariati durante la calibrazione.

## Prova molecolare limitata

2-metilfurano: 34 righe originariamente destinate al fit, ripartite per blocchi interi di J massimo. Tre partizioni dichiarate in `plan.json`, inizializzazione QM indipendente, massimo 20 valutazioni per fit. Le altre 19 righe, già esaminate, sono solo interrogazioni retrospettive: non partecipano a fit, calibrazione o scelte del modello.

| Partizione | Righe fit/calibrazione/verifica | Valutazioni fit | Esito fisico | Blocchi calibrazione | Verifica entro intervalli condizionali | Punti di verifica nel supporto |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 9/14/11 | 20 | Non stazionario: escluso dalla calibrazione | — | — | — |
| 1 | 11/9/14 | 7 | Convergente | 2 | 14/14 | 1/14 |
| 2 | 14/11/9 | 9 | Convergente | 3 | 8/9 | 1/9 |

Totale: **36 valutazioni**, limite 60. Nessun nuovo calcolo QM. Nessuna estensione del budget dopo aver osservato i risultati. La partizione non convergente resta un esito negativo, senza calibrazione successiva.

Le varianze GP della discrepanza sono rispettivamente 601.8700 e 26.7277 MHz² nelle due partizioni convergenti. I rispettivi RMS grezzi di verifica sono 13.388 e 5.182 MHz. La forte variazione segnala dipendenza dalla partizione con dati scarsi. Il centro condizionale dei residui non migliora uniformemente la previsione; pertanto non viene applicata una correzione alle frequenze fisiche.

## Conclusione scientifica

**Non è validata una copertura predittiva del 95%.** Solo un punto di verifica per ciascuna partizione convergente è nel supporto convesso della propria famiglia. Gli altri intervalli sono diagnostiche condizionali di estrapolazione; il campo pubblico `supported_intervals_MHz` restituisce `null` per questi punti.

Con 2–3 blocchi di calibrazione, il quantile finito dei massimi per blocco al 95% non è disponibile: la regola dell'ordine statistico richiede almeno 19 blocchi. Questa numerosità è solo una condizione necessaria; l'intercambiabilità dei blocchi deve essere giustificata separatamente. La copertura delle 19 righe già esaminate è retrospettiva e correlata fra partizioni, non una nuova validazione cieca.

Gli intervalli GP escludono l'incertezza degli iperparametri. Qui non è fornito un nuovo inviluppo numerico per ciascun fit ridotto: il budget completo resta dichiarato incompleto. La covarianza nota include rumore sperimentale e covarianza locale delle direzioni libere, condizionata ai limiti attivi, ed è interpretata solo fuori dalle righe del fit fisico.

## Riproducibilità e chiusura

Regressione finale: **680 test superati in 36.61 s**. Gli input compressi delle due calibrazioni convergenti sono conservati insieme ai checkpoint. La calibrazione è stata riprodotta da questi punti senza ripetere il fit fisico. Configurazione e procedura sono in `examples/lock/discrepancy_calibration/`; gli input salvati permettono di ripetere solo la parte statistica con `replay.py`.

Il precedente congelamento `lock-qualification-freeze-20261020` e le sue evidenze restano invariati. Questa estensione chiude l'implementazione e documenta il limite dei dati disponibili; non richiede altri fit su questa molecola.
