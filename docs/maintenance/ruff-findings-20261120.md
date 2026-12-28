# Correzione dei rilievi Ruff — 20 novembre 2026

Base: `98d138a6121705ded64441937e17ac7de7f487f8`. I 998 rilievi sui sorgenti
versionati sono stati eliminati senza nuove esclusioni, `noqa`, modifiche della
configurazione Ruff o riduzione dei controlli.

| Regola | Prima | Dopo |
|---|---:|---:|
| F401 — import inutilizzati | 421 | 0 |
| F403 — import wildcard | 15 | 0 |
| F405 — nomi ereditati dai wildcard | 406 | 0 |
| F821 — nomi non definiti | 87 | 0 |
| F841 — assegnazioni inutilizzate | 69 | 0 |

## Correzioni

Gli import necessari ai consumatori e agli export pubblici restano espliciti;
gli altri import inutilizzati sono rimossi. I quindici wildcard sono sostituiti
con le dipendenze effettivamente utilizzate. Il confronto sullo stesso host di
257 binding importati, distribuiti su 21 moduli, comprende costanti, simboli,
array e liste `__all__`.

Il driver delle Hessiane OH/CH4 ricava la frequenza trasversa di riferimento
dal pacchetto TS già caricato. Le cache e i piani catturati dai callback sono
rilasciati senza cancellare le celle delle variabili prima dell'analisi degli
scope. La fixture saccharin dichiara il tipo della policy e il callback di test
obbligatorio, senza sostituire il proiettore con un calcolo elettronico.

Tre helper storici dei rapporti SPARKS/BANE ricevono ora esplicitamente il
contesto di calcolo. Non eseguono prefissi di script privati tramite `exec`.
I controlli della qualifica BANE restano attivi; il confronto Coulomb ripristina
il backend originale anche quando le contrazioni non coincidono. Dieci test
coprono il contesto, l'ordine alternato delle misure e i casi di qualifica
fallita. Gli helper richiedono un chiamante esplicito: l'avvio diretto del file
restituisce istruzioni invece di ricostruire implicitamente un esperimento.

Sono rimosse le assegnazioni inutilizzate e alcune allocazioni certamente
inutili. Le valutazioni che possono validare input, produrre checkpoint,
eseguire un job esplicito o contribuire a una misura temporale sono mantenute.
Nella bonifica statica, il confronto AST delle espressioni aritmetiche non
rileva cambiamenti fuori dai tre helper di rapporto, dove cambiano soltanto
contesto, clock e guardie. Le successive correzioni numeriche richieste sono
descritte separatamente qui sotto.

## Riferimento Wagner e domini numerici

Il riferimento originale Wagner, prima reperibile soltanto nella cache locale,
è ora una fixture da 17.553 byte con provenienza, licenza CC BY-NC 4.0 e SHA-256
dell'archivio e dei tre membri originali. Non viene incorporato nel runtime di
produzione. Il sorgente viene estratto senza modifiche, verificato e compilato
in una cache legata a compilatore, opzioni, sistema e architettura. Un archivio
corrotto o un sorgente locale alterato vengono rifiutati, non sovrascritti.

La coordinata a massa costante integra ora esattamente un rapporto di massa
costante: con massa unitaria restituisce i nodi originali rispetto al centro.
Questo evita che quadratura e somma cumulativa spostino gli estremi di pochi
ulp. Per una massa variabile resta il percorso di integrazione esistente,
controllato contro un integrale analitico indipendente.

La continuazione C1 trasla i nodi del polinomio sorgente mantenendone i
coefficienti, anziché riportare ogni query nel dominio sorgente con una somma
che può uscire dall'intervallo per arrotondamento. Non introduce nuovi fit,
extrapolazioni o tolleranze di clipping. I valori agli estremi appartengono
all'operatore; il wrapper di trasmissione non li ripara più separatamente.
La sorgente finita condivisa conserva esattamente i campioni forniti ai due
estremi, evitando un ulp introdotto dalla valutazione di Horner al nodo finale.
Derivate e radici restano quelle del polinomio originale. Lo stesso contratto
si applica alla continuazione switched, alle code mascherate e al core preparato.
I punti anche di un solo ulp fuori dal supporto continuano a essere rifiutati
o restituiti come non disponibili, secondo il contratto del rispettivo owner.

## Verifica e limiti

La qualifica avviene su copie isolate di MAC-STUDIO e Oracle, con identità del
calcolatore verificata. I moduli nativi della stessa ABI vengono riutilizzati
solo dopo il confronto dei rispettivi input di build. Il portatile esegue
ispezione statica e orchestrazione.

Il controllo comprende Ruff sul checkout intero, audit di igiene, dipendenze e
schemi, raccolta completa dei test, protocolli KeyMaker, import isolati dei
pacchetti e regressioni selezionate in 129 moduli/test. La raccolta completa
non equivale all'esecuzione dell'intera suite scientifica.

La suite estesa aveva rilevato tre test Wagner senza riferimento e, su Linux,
un test di continuazione coerente e nove casi del core di reazione falliti ai
bordi del dominio interpolato. Tutti erano riprodotti sul commit base. Dopo
le correzioni, 94 test mirati passano su ciascun host, comprese tutte le 606
righe dell'esempio pubblicato e le verifiche negative di dominio e integrità.
Non sono state modificate soglie o aspettative numeriche per farli passare.

La suite estesa conclusiva su Oracle riporta 1.310 test passati, 152 saltati e
uno deselezionato, senza fallimenti. Su MAC-STUDIO passano 1.310 test; il solo
fallimento del nuovo test di serializzazione dipendeva da una funzionalità
assente anche nell'interpolatore SciPy originale installato sul Mac. Il test
è stato corretto per coprire il contratto richiesto (estremi, derivate, radici
e dominio): tutti i 39 test del core di reazione passano nel controllo finale
su entrambi gli host. I 151 test saltati e quello deselezionato sul Mac restano documentati
nel log originale. Nessuna modifica di produzione è seguita a questa correzione
del test. La raccolta completa trova 10.098 test selezionati su 10.101.

Ruff e gli audit di igiene, dipendenze e schemi sono verdi; KeyMaker conferma
contratti validi, copertura completa e implementazioni verificate senza rilievi.
I 45 controlli di import dei pacchetti passano e i 257 binding pubblici
confrontati restano identici alla base su ciascun host.
Un controllo intermedio di import isolato su Oracle era fallito senza traceback
durante la sovrapposizione dei due runner di verifica; il controllo conclusivo,
senza una seconda copia concorrente dei moduli nativi, passa per tutti i pacchetti.
I log intermedi sono conservati insieme a quelli conclusivi.

Le evidenze complete sono in `../nano-matrix-ruff-20261120/`. Le modifiche
preesistenti ai benchmark sono separate dalla correzione mediante confronto
a tre vie: il commit contiene soltanto le modifiche di questa manutenzione.
Nessun push e nessuna riscrittura dei repository di lavoro.
