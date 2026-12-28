# Riconciliazione dei rami scientifici — 26 novembre 2026

Ambito: cataloghi degli strumenti, classificazione degli schemi, dipendenze e
rilievi statici dei cinque worktree scientifici individuati nell'audit precedente.
I rami restano separati: non sono stati uniti modelli fisici o storie Git.
`main` e LINK non richiedevano queste correzioni di codice.

## Esito

| Worktree | Ruff iniziale | Ruff finale | Test selezionati passati su ciascun host |
|---|---:|---:|---:|
| KeyMaker mixed VCD | 1 | 0 | 15 |
| KeyMaker thermal | 518 | 0 | 18 |
| LOCK/pruning | 691 | 0 | 33 |
| Ozone/rovibrazionale | 841 | 0 | 35 |
| ZAFF incrementale | 691 | 0 | 33 |

Cataloghi, schemi e audit delle dipendenze passano in tutti e cinque i rami.
Gli archi non dichiarati, i cicli obbligatori e i cicli di importazione sono
vuoti. Le baseline delle dipendenze sono aggiornate dal grafo effettivo soltanto
dopo questo controllo: non contengono nuove eccezioni per nascondere errori.

I 2.742 rilievi iniziali sono conteggi complessivi nei cinque checkout; molti
erano le stesse manutenzioni ereditate da basi comuni precedenti. Sono state
riutilizzate le correzioni già verificate di `0b5f80c0e`, con fusione dei soli
file pertinenti e controllo delle espressioni prima e dopo. Non sono state
importate indiscriminatamente le correzioni numeriche o le nuove funzionalità
degli altri rami.

## Cataloghi e schemi

Gli strumenti non censiti sono registrati con descrizione, responsabilità e
stato: `review` o `development` non equivalgono a qualifica scientifica.
I vecchi rami KeyMaker riutilizzano il controllore canonico del catalogo.
La copia identica di `tools/export_nnxtb_codeocean.py` è ora un wrapper verso
`tools/build/export_nnxtb_codeocean.py`, preservando CLI, `Encoder`, `digest`
e `main`. Le campagne storiche con impostazioni distinte restano separate.

La classificazione degli schemi riporta i produttori reali, i punti sorgente
aggiornati e lo stato della validazione. I contratti privi di un validatore
dimostrato restano `producer-only`: non sono inventati validatori o certificati.
Le vecchie registrazioni non più dichiarate sono conservate come storico;
manifest, versioni e fingerprint dei protocolli KeyMaker non sono riscritti.

## Import, API e correzioni funzionali

Le integrazioni opzionali sono dichiarate negli extra appropriati. Nei punti
che chiudevano il ciclo DVR/GF/SMITH/ORACLE/kinetics/TRINITY, gli import avvengono
al momento d'uso, conservando gli alias pubblici. Anche i tre export di
`mixed_transverse` nel ramo termico sono lazy: importare kinetics di base non
richiede di installare in anticipo l'extra TRINITY.

La conversione in cm-1 del GF richiama esplicitamente il proprietario QM;
il lettore kinetics di ORACLE viene risolto quando serve. I callback non
cancellano più le celle delle variabili catturate prima della fine del loro
uso. Gli helper storici di rapporto ricevono contesti espliciti invece di
eseguire prefissi di script privati tramite `exec`.

Nel confronto formamide è eliminata una copia irraggiungibile della ripresa:
`--mixed-refinement` è già inoltrato al proprietario canonico. Il lettore dei
checkpoint e i suoi controlli di identità restano intatti. Un test controlla
sia il blocco dei vecchi percorsi large-P senza campo richiesto sia l'inoltro
unico al proprietario, tramite un sostituto sintetico che non calcola molecole.

Nel materiale di riferimento ozone, la rimozione delle chiavi ripetute conserva
esattamente ordine ed effettivi valori della tabella delle masse. Gli import
delle conversioni sono espliciti e i corpi delle funzioni EpiPan restano
identici. Nessuna costante sperimentale è corretta o riadattata.

## Verifiche e conservazione dei lavori

Su Oracle Linux x86_64 e MAC-STUDIO arm64, con identità verificata, passano
134 casi di regressione distribuiti nei cinque rami, senza fallimenti residui
o salti. Passano anche gli import isolati dei pacchetti di release e sviluppo,
KeyMaker con verifica delle implementazioni e copertura completa, e il
confronto delle API esistenti prima/dopo senza regressioni rilevate.

I log iniziali conservano i fallimenti intermedi: un import anticipato di
TRINITY, tre test con il vecchio conteggio di 44 pacchetti anziché i 45 reali
(incluso `matrix-numerics`) e un nuovo test che ometteva il campo richiesto dal
dispatcher formamide. I controlli pertinenti sono stati rieseguiti dopo le
correzioni, senza ripetere le parti numeriche già passate e invariate.

Questo è un insieme mirato di regressioni e controlli di integrazione, non
l'esecuzione dell'intera suite né la qualifica di ogni modello molecolare.
Non sono state lanciate acquisizioni elettroniche, nuove campagne PDVCI o
controlli molecolari vietati dalle regole correnti. Nessuna soglia scientifica
è stata allentata e nessun checkpoint è stato riscritto.

Durante la qualifica gli HEAD dei cinque rami erano rimasti invariati. Le
modifiche preesistenti sono preservate; nei due benchmark già sporchi è cambiata
soltanto la rimozione di import inutilizzati, con identità dell'AST restante
verificata. La successiva registrazione locale è descritta qui sotto.

Evidenze, impronte dei candidati, confronti, JUnit e log distinti per host:
`../nano-matrix-reconcile-20261126/`. Gli archivi temporanei di trasferimento
e le copie remote dei sorgenti sono rimossi al termine della verifica.

## Commit locali

Su richiesta dell'utente, il 26 novembre sono stati creati i seguenti commit,
senza push e senza unire i rami scientifici:

| Ramo | Commit |
|---|---|
| `codex/reconcile-keymaker-mixed-vcd-20261126` | `719764228b` |
| `codex/thermal-rovibrational-protocol` | `93a155a811` |
| `codex/lock-lam-energy-pruning` | `7987f7a602` |
| `codex/zaff-reduced-ozone-20261122` | `734ab7ffb1` |
| `codex/zaff-incremental-20261117` | `7dcef6e6d4` |

Il ramo mixed VCD è stato nominato per conservare il commit che altrimenti
sarebbe rimasto su un HEAD detached. I commit includono anche le quindici
separazioni di istruzioni, con AST identico, della pulizia precedente.

Sono state controllate separatamente le proiezioni dei soli file destinati ai
commit: cataloghi, schemi, dipendenze e whitespace passano in tutti e cinque
gli alberi. Nei due benchmark con lavoro preesistente sono stati registrati
soltanto gli hunk di import della manutenzione, mediante confronto a tre vie.

Undici voci del catalogo ZAFF descrivono script scientifici preesistenti ancora
non tracciati: restano nel working tree con quegli script, anziché creare un
commit che cataloghi file assenti. Le altre modifiche scientifiche preesistenti
restano non committate. Nel materiale di riferimento ozone sono stati eliminati
soltanto sette terminatori di riga con whitespace aggiunto; gli AST completi
prima e dopo questa normalizzazione sono identici.

Gli indici Git sono vuoti dopo i commit. Le evidenze della separazione e della
registrazione sono in `commit-plans.json`, `commit-normalization.json` e
`commits.json` nella directory esterna della riconciliazione. I due rapporti
di manutenzione sono registrati separatamente su main; nessun codice scientifico
o lavoro preesistente di main è incluso in quel commit.
