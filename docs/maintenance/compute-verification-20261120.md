# Qualifica remota ripetibile — 20 novembre 2026

## Comando unico

`tools/audit/verify_compute_checkout.py` si esegue esclusivamente sul calcolatore
remoto, tramite SSH e il suo Python MATRIX. Non eseguirlo sul portatile.
Richiede hostname, sistema, architettura e, su macOS, modello hardware attesi;
li confronta prima di creare directory o lanciare compilazioni e test.
Gli indirizzi e le opzioni del linker restano parametri del chiamante.

Esempio da eseguire sul calcolatore remoto, con variabili già valorizzate:

```bash
python tools/audit/verify_compute_checkout.py \
  --expected-host "$MATRIX_COMPUTE_HOSTNAME" \
  --expected-system "$MATRIX_COMPUTE_SYSTEM" \
  --expected-machine "$MATRIX_COMPUTE_ARCH" \
  --source "$MATRIX_CLEAN_SOURCE" \
  --expected-commit "$MATRIX_COMMIT" \
  --output "$MATRIX_NEW_VERIFICATION_DIR" \
  --lapack-flag=-lopenblas
```

Su macOS aggiungere `--expected-model` e le opzioni esplicite `-L`/rpath
della libreria BLAS installata, ciascuna tramite `--lapack-flag=...`.
È necessario il pacchetto `coverage` nell'ambiente Python di verifica.
È incluso nell'extra di test del repository.

Il checkout sorgente deve essere pulito. Il comando crea una copia privata del
commit, con oggetti Git condivisi in lettura dal checkout sorgente: quest'ultimo
deve rimanere disponibile per la durata della verifica. Un eventuale candidato
non ancora committato si passa con `--overlay` e `--manifest`: elenco JSON di
`path` relativi e `sha256`, controllati prima della copia. Il rapporto distingue
il commit base, l'albero Git e la patch, senza presentare un candidato come un
commit già esistente.

## Isolamento e risultati

Un lock per utente e host, in `~/.cache/nano-matrix/checkout-verification.lock`,
esclude un secondo esecutore anche se usa un altro checkout o output. Il file
non viene cancellato, evitando lock su inode differenti. I processi di verifica
ereditano il descrittore; un timeout termina e raccoglie il gruppo dei processi
prima di rilasciare il lock.

Sorgenti, eseguibile vibronico, libreria dei kernel, dati coverage e risultati
dei test appartengono alla nuova directory di verifica. Le dipendenze Python
sono quelle dell'ambiente MATRIX remoto e le loro versioni principali sono
registrate; non viene creato né dichiarato un nuovo ambiente di dipendenze.
Gli import MATRIX privilegiano la copia privata. I moduli nativi già installati
sullo stesso host vengono copiati soltanto dopo il confronto degli input di
build e della ABI Python. Non si copiano binari da una macchina all'altra.

Il build vibronico usa il proprietario `build_native_harmonic_runner`, con la
sua provenienza di sorgenti, compilatore e binari. Il rapporto non può essere
PASS se i test del modulo nativo mancano, sono saltati o falliscono.
Eseguibile e kernel sono compilati con `-ffp-contract=off`, registrato anche
come `fp_contract: off` nella provenienza. Sul Mac la contrazione implicita
del compilatore alterava di un ulp valori delle ricorrenze confrontati
esattamente con Python. La compilazione conserva ora l'arrotondamento separato
di prodotti e somme, senza modificare formule, checkpoint o soglie dei test.
`--test` aggiunge un modulo/nodo; `--test-list` aggiunge un elenco con una voce
per riga. Il modulo nativo e i test dell'esecutore sono sempre inclusi.

Ogni fase conserva comando, codice di uscita, durata e log. Il JSON viene
aggiornato atomicamente e un errore interrompe la verifica senza dichiarare
verdi le fasi non eseguite. I sorgenti verificati sono ricontrollati al termine.
Il comando non aggiorna checkout di produzione, non acquisisce punti QM,
non sincronizza repository e non esegue push.

## Copertura e warning

`report_test_coverage.py` avvia `python -m coverage run -m pytest`, inoltra gli
argomenti pytest e conserva il codice di fallimento dei test anche quando il
rapporto coverage riesce. Il precedente avvio di coverage nel processo padre
non misurava il codice eseguito dal sottoprocesso pytest. I test nuovi verificano
righe eseguite e non eseguite su un modulo indipendente, sia con test riusciti
sia con un fallimento intenzionale nel sottoprocesso.
La misura include i file Python `*.py` sotto la directory corrente, evitando
sia le dipendenze esterne sia gli pseudo-file generati dai runtime dei plugin
(per esempio `pyscript`) che non hanno sorgente da riportare. Avviare quindi il
comando dalla radice del checkout, come fa l'esecutore di verifica.

Il filtro globale che nascondeva qualsiasi warning contenente il messaggio di
errore di arrotondamento è rimosso. Le eccezioni già locali a test specifici
restano tali. Un test usa i filtri pytest effettivi e controlla che siano
visibili sia `IntegrationWarning` sia un warning indipendente con quel messaggio.
Non sono cambiate tolleranze o aspettative scientifiche.

La raccolta completa non equivale all'esecuzione di tutta la suite. La copertura
misurata si riferisce soltanto ai test effettivamente richiesti al comando.

## Esito della qualifica

Su MAC-STUDIO (arm64, Clang 21) e Oracle (Linux x86_64, GCC 8.5) passano tutti
i 251 test selezionati, senza fallimenti o salti. Comprendono i 160 test del
modulo vibronico nativo, inclusi i 150 prima saltati per mancanza di eseguibile,
19 test della verifica e della copertura e le regressioni selezionate dei
percorsi di reazione, degli helper e del catalogo. I confronti esatti delle
ricorrenze e le soglie scientifiche esistenti restano inalterati.

Le undici fasi dell'esecutore passano su entrambi gli host: Ruff, igiene,
dipendenze, schemi, build nativo, test, esportazione coverage, raccolta completa,
KeyMaker e import isolati dei pacchetti di release e sviluppo.
La raccolta completa trova 10.117 test selezionati su 10.120.
Il rapporto di copertura misura sorgenti eseguiti del checkout, non il processo
padre o il codice virtuale di Qt; non è una qualifica della suite intera.

Dopo il giro numerico sono stati aggiunti soltanto il requisito `coverage`
all'extra di test e questo resoconto. Il confronto strutturato del TOML
conferma che le opzioni pytest non cambiano; sorgenti Python e test coincidono
con il candidato verificato. Le versioni delle dipendenze usate sono nei JSON.
Le evidenze sono in `../nano-matrix-verification-20261120/`, con log, JUnit,
copertura e provenienza dei build distinti per host. I binari restano sui loro
calcolatori e non sono inclusi nel commit.
