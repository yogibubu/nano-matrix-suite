# Completamento del workflow di assegnazione LOCK

## 1. Checkpoint e ripresa

Il file NPZ conserva l'intero workflow con serializzazione nativa senza pickle e
sostituzione atomica. La prova interrompe dopo il primo fit e verifica che la
ripresa esegua solo il secondo: numero di variabili dei fit invocati [1,2], senza
ripetizione del catalogo. Il replay terminale non invoca il fitter. Dati modificati
vengono rifiutati. Il salvataggio è per stadi accettati: non viene dichiarata una
ripresa dell'iterazione interna incompleta. I fit già conclusi non vengono ripetuti.

## 2. Covarianze per ID

La rimappatura conserva il marginale, ordine e correlazioni delle misure accettate.
Un esempio riordina 38 righe con covarianza sperimentale correlata e ne conserva 30,
escludendo le otto ambigue. I prior QM correlati rimangono integri nel fitter.
Una misura nuova priva di covarianza dichiarata viene rifiutata. Non si condiziona
sulle righe escluse e non si aggiusta il rumore per favorire la convergenza.

## 3. Spin e blend

Il nuovo adattatore usa l'assemblatore fisico accoppiato in F, con chiusura N,
contractioni/derivate, matrici di Wigner, diagonalizzatore e minimizzatore esistenti.
Supporta superfici e coefficienti scalari operatoriali generali. La prova del
manifest Ja² coincide con la corrispondente direzione del tensore rotazionale,
per energie e derivate. I pesi statistici nucleari normalizzati sono preservati.

Un esempio sintetico con S=1/2 assegna 52 misure e riprende il secondo stadio da
checkpoint. Recupera delta A=0.100000008 MHz (imposto 0.1) e gamma=20.200000007 MHz
(imposto 20.2). L'RMS finale è circa 1.63e-8 MHz. Non si tratta di un confronto
sperimentale o di un nuovo risultato di accuratezza molecolare.

Un secondo controllo sintetico include anisotropia spin-rotazione, intensità E1,
fattori termici a 5 K e covarianza correlata: 64 misure accettate, di cui tre blend.
Recupera delta A=0.010000009 MHz e gamma=20.020000013 MHz. La differenza massima
fra Jacobiano analitico dei centroidi e differenze finite è 4.35e-8. Anche il
percorso LAM senza spin completa il fit con il modello dei componenti.

Le componenti di un blend vengono raggruppate solo mediante risoluzione dichiarata.
I loro pesi possono restare fissi o dipendere dalle intensità native durante il fit;
nel secondo caso il Jacobiano include la derivata dei pesi. Un centroide non viene
usato come falsa differenza di combinazione fra due singoli autostati.

## Limiti dichiarati

Il fit con spin usa uno spazio Galerkin LAM fisso all'interno di ciascuno stadio,
con trasferimento tramite Gram delle basi e possibilità di ampliarlo fra gli stadi.
Il frame dei tensori deve restare fisso. Componenti individuali degeneri richiedono
osservabili di proiettore: non vengono assegnate automaticamente. Per la previsione
quantitativa rimane necessaria la normale qualifica delle basi; questi esempi sono
solo controlli dell'implementazione, con Hamiltoniano e verità noti.

## Verifiche e riproducibilità

Regressione esistente: **680 test superati in 36.14 s**. Ruff e controllo del diff
passano. I driver e gli input dei controlli brevi sono conservati in questa cartella.
Essi riusano `examples/lock/initial_assignment/run.py` e i relativi input generati.
Nessun nuovo fit molecolare, job QM, accesso a Oracle o mac-studio, commit o push.
