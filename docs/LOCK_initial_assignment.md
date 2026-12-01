# Dalla predizione QM alle prime assegnazioni

`matrix lock assign` collega un Hamiltoniano esplorativo, una ricerca delle
assegnazioni e il fit progressivo. Non richiede un algoritmo diverso per ogni
molecola. Non garantisce l'assegnazione automatica di spettri arbitrari.

## 1. Hamiltoniano esplorativo

`build_assignment_exploration` conserva coordinate, potenziale, metrica cinetica,
accoppiamenti LAM, potenziale geometrico, tensori di spin e metadati di simmetria.
Il limite di ordine 2, 4, 6 o 8 riguarda solo le correzioni puramente rotazionali.
I gruppi di termini che condividono un parametro sono indivisibili: se un termine
è essenziale, di ordine inferiore o contiene dipendenza/momento LAM, il gruppo
rimane completo. I parametri esplicitamente essenziali possono essere protetti.
Non si usa il valore del nome della molecola o di un coefficiente per scegliere
una formula. Il normale solver resta responsabile delle azioni di simmetria.

`exploration_catalog` usa Fourier/DVR e il calcolo delle intensità nativi e
fornisce ID di stato e indici espliciti, senza ricostruirli da etichette ambigue.
La dimensione LAM è dichiarata; questa approssimazione serve all'assegnazione,
non dimostra convergenza del modello finale.

## 2. Famiglie, competizione e differenze di combinazione

`propose_spectral_assignments(peaks, catalogue, ...)` accetta cataloghi di
qualsiasi backend, anche rotori rigidi o modelli con spin. Ogni transizione
deve dichiarare ID, frequenza, incertezza predittiva, famiglia e selettori degli
stati inferiori/superiori con `state_id` persistenti. Usare ID distinti fra
sistemi e isotopologhi. Le famiglie native contengono ramo, stati LAM e simmetrie.

La finestra usa la somma delle varianze sperimentale e predittiva QM. Questa
incertezza di ricerca NON modifica le incertezze sperimentali o i prior del fit.
Le righe concorrenti vengono confrontate insieme mediante assegnazione globale
uno-a-uno, con un'alternativa esplicita di non assegnazione. Ricalcoli vincolati
misurano il costo di ciascuna alternativa globale; il costo non è una probabilità.
Le alternative entro la soglia dichiarata restano ambigue. Non si scelgono
arbitrariamente i pareggi. Le intensità relative possono contribuire solo con
scala logaritmica e incertezza dichiarate; in assenza di tali informazioni non
si inventa una distribuzione degli errori di intensità.

Per impostazione predefinita servono almeno due righe non ambigue della stessa
famiglia. Il solver esistente delle reti di transizioni controlla le differenze
di combinazione con le sole incertezze sperimentali. Una componente incoerente
non viene esportata al fit. Il numero di cicli indipendenti è riportato: una rete
ad albero non contiene evidenza indipendente di chiusura. Coerenza di rete e
unicità entro il catalogo non dimostrano la correttezza molecolare assoluta.

Righe marcate `role='validation'` sono escluse dalla ricerca. I ruoli dichiarati
nelle misure sorgente vengono conservati; dichiarazioni discordanti sono rifiutate.
I picchi marcati `blended=true` possono essere confrontati con gruppi di componenti
predetti mediante una risoluzione strumentale esplicita (`blends.resolution_MHz`).
Il raggruppamento limita l'intera ampiezza di ogni gruppo, senza concatenare
indefinitamente righe vicine. Le differenze di combinazione si applicano alle
righe risolte: il centroide di un blend non diventa una falsa differenza di livelli. Budget su archi,
dimensioni delle componenti e numero di ricalcoli impediscono ricerche illimitate;
i casi oltre budget restano irrisolti invece di passare a un metodo approssimato.

## 3. Raffinamento progressivo

`refine_exploratory_assignments` ripristina il completo Hamiltoniano fornito dal
primo stadio del fit; inizialmente libera solo un piccolo insieme di variabili,
poi insiemi annidati e spazi LAM eventualmente più ampi. Le variabili non libere
rimangono ai valori QM o agli ultimi valori accettati. Il fitter globale già
esistente applica bersagli affini ai parametri locali: non ribasa impropriamente
operatori di scala e offset. Prior e predicates QM correlati restano integri.

Prima e dopo ciascuno stadio gli autovettori vengono trasferiti con il tracking
nativo. ID, settori di simmetria e irreps devono restare coerenti, con soglie di
sovrapposizione esplicite. Assegnazioni individuali in spazi degeneri vengono
bloccate e richiedono un trattamento dei componenti. Un fit non convergente o
un trasferimento insufficiente interrompe la progressione; l'output conserva
valori e osservazioni dell'ultimo stadio accettato. Non si rilassano soglie o
limiti dopo aver visto il risultato. Il budget totale viene verificato prima
di iniziare i fit.

Il percorso LAM usa il fitter globale esistente anche per blend con pesi fissi
o intensità native dipendenti dai parametri. Specificare `spin_model` nel template
seleziona l'adattatore accoppiato in F: conserva lo spin elettronico e tutti i nuclei,
chiude automaticamente gli N richiesti da ciascun F e riusa `physical_spin_matrices`,
le matrici Wigner, il diagonalizzatore e il minimizzatore LOCK/MORPHEUS esistenti.
Sono disponibili direzioni dei tensori/superfici fisiche e manifest operatoriali
scalari generali, con derivate analitiche. I pesi statistici nucleari seguono le
convenzioni normalizzate del solver nativo.

Il fit interno con spin usa uno spazio Galerkin LAM fisso; fra gli stadi lo spazio
può crescere e il trasferimento include il Gram delle basi LAM e gli indici N,K,
J e dei percorsi di accoppiamento nucleare. Nessun indice di livello è reinterpretato
come numero quantico. Per i blend nativi il centroide e il suo Jacobiano includono
la risposta degli autovettori, le intensità E1 e gli eventuali fattori termici. Una
normalizzazione termica comune cancella nel centroide. Componenti degeneri non
identificabili individualmente richiedono misure di proiettore; non vengono assegnate
arbitrariamente. Il frame dei coefficienti resta fisso, come nel produttore fisico
esistente. La qualifica di base del fit definitivo resta separata.

## Checkpoint dell'intero workflow

```sh
matrix lock assign configuration.json --surface surface.npz --out partial.json \
  --checkpoint workflow.npz --stage-limit 1
matrix lock assign configuration.json --surface surface.npz --out final.json \
  --resume workflow.npz
```

Un solo file NPZ, scritto con sostituzione atomica dal serializzatore nativo senza
pickle, conserva catalogo, candidati, misure accettate, autovettori, basi, valori e
stadi completati. `--stage-limit` limita gli stadi eseguiti in questa invocazione;
non cambia i budget scientifici del piano. La ripresa salta catalogo, assegnazione
e fit già conclusi. Se `--checkpoint` indica un file esistente, il caricamento è
automatico; per iniziare un calcolo diverso usare un nuovo percorso.

Il contratto vincola superfici, picchi, valori iniziali, soglie, covarianze, modello
di spin e piano/budget degli stadi. Input diversi sono rifiutati. Un risultato
terminale viene restituito senza nuovi fit, anche se il motivo finale era un
fallimento. In caso di interruzione durante un fit, lo stadio incompleto riparte
dall'ultimo stadio accettato; questo checkpoint di workflow non sostituisce un
checkpoint dell'ottimizzatore a ogni iterazione. Non si ripetono gli stadi completati.

## Covarianze e cambiamenti dell'insieme delle misure

`covariance_MHz2` può accompagnarsi a `covariance_labels`. In assenza delle etichette
esplicite si usano quelle delle osservazioni sorgente o, se assenti, gli ID dei
picchi nella configurazione. `remap_assignment_covariance` seleziona e riordina il
sottomatriciale marginale per gli ID accettati, preservando i termini fuori diagonale.
Non condiziona sui dati esclusi e non riscalibra le varianze. I blend hanno una sola
riga di covarianza per misura, indipendentemente dal numero dei loro componenti.
Per nuove misure devono essere dichiarate anche le nuove covarianze: non viene
inventata un'ipotesi di indipendenza.

Prior e predicates QM rimangono nel completo spazio locale dei parametri,
comprese le correlazioni fra direzioni libere e fissate. La covarianza delle righe
sperimentali e quelle QM vengono sbiancate separatamente dal codice numerico già
esistente. La documentazione del controllo numerico è in
`docs/reports/lock_assignment_completion_20261020/REPORT.md`.

## Esempio breve e comando pubblico

```sh
python examples/lock/initial_assignment/run.py --out build/initial_assignment
matrix lock assign build/initial_assignment/configuration.json \
  --surface build/initial_assignment/surface.npz \
  --out build/initial_assignment/replayed_result.json
```

Il secondo comando ripete il workflow completo: per consultare il risultato
senza ricalcolare aprire `summary.json` o `result.json`.
La configurazione conserva esplicitamente i picchi e le soglie; omettere
`stages` per produrre solo proposte di assegnazione, senza fit.

L'esempio è sintetico, privo di rumore aggiunto, con verità nota. Illustra il
passaggio fra i tre stadi e non costituisce una nuova validazione sperimentale.

## Sampled spectra and review

For direct channel-profile fitting, bounded comparison of competing assignment
maps and the LOCK Studio review panel, see
[Sampled spectra and review](LOCK_spectral_profiles_and_review.md).
