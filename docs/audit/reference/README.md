# nano-MATRIX: consolidamento della versione di riferimento

Data: 23 ottobre 2026. Repository di lavoro: `nano-matrix-reference`.

La base comprende tutti i 44 pacchetti trovati nelle sorgenti complete: 41 della suite e 3 sperimentali. LOCK è incluso in `matrix-rovib`; SATI usa le implementazioni vibroniche di `matrix-trinity`. I nomi pubblici risolvono questi proprietari senza duplicare i kernel.

## Provenienza e fusione

La versione di agosto del primo commit è stata sostituita dai contenuti delle due sorgenti complete:

- ramo LOCK: `c7a751b796460c7d667651af985c56915044e9ef`;
- ramo principale: `df97fb4dc52577127e1d66601254e5708c9e80b2`;
- antenato comune: `7f421700591450aa5aa8a099f53ca421f8e283d8`.

Le cronologie sono disponibili nel nuovo Git sotto `refs/reference-sources/lock` e `refs/reference-sources/main`. Il ramo LOCK contieneva 166 commit esclusivi e quello principale 16. La fusione a tre vie ha mantenuto le modifiche non conflittuali di entrambi e dato precedenza al ramo LOCK nei 43 file con conflitti; l'elenco è in `merge-conflicts.txt`. La successiva revisione dei 43 conflitti è registrata in `merge-conflict-decisions.json`, con motivazione, impronte delle sorgenti e regressioni associate. Ha recuperato anche le funzioni perse dalla precedenza automatica: il risultato non coincide più con una semplice scelta del ramo LOCK. La revisione riguarda il recupero delle funzioni e le regressioni selezionate; la qualifica scientifica generale resta distinta.

Le modifiche locali delle due sorgenti sono conservate nei file `secondary-working-tree.patch` e `lock-working-tree.patch`; non sono state applicate indiscriminatamente. Le copie integrali storiche sono state preservate e archiviate; le due sorgenti sono ora nel Cestino di macOS. La copia storica è conservata nell’archivio esterno verificato `../nano-matrix-history-20261023.tar.gz`, con manifesto e SHA256 adiacenti.

## Libreria unica di KEYMAKER

Il punto di accesso è `matrix_core.load_keymaker_protocol_library()`. Il catalogo installabile è `packages/matrix-core/src/matrix_core/data/keymaker_protocol_catalog_v4.json`; gli 80 manifesti risiedono nella directory adiacente `keymaker_protocols`. L'atlante v19 copre 78 rotte, tutte associate a un manifesto della stessa libreria.

Il caricamento controlla impronte, appartenenza al catalogo, proprietà delle API, unicità di ID e alias, sovrapposizione delle rotte, tipi dei campi, dipendenze e corrispondenza con l'atlante. Il controllo esteso importa ogni API dichiarata e ne verifica la disponibilità senza eseguire calcoli. Gli schemi JSON dei manifesti vengono verificati nei test. La registrazione di una procedura non certifica l'accuratezza fisica di una sua esecuzione: i relativi criteri sono i gate del proprietario scientifico.

## Aggiornamento del riferimento

Integrati il cutover LOCK `f4d3d5593f2a030f5a7ff61081214e0ba2dc1da7`, le modifiche locali ARCHITECT/ZAFF4 e CM5, il collegamento QM/QM eccitato, il nuovo fitter nativo condizionato (protocollo v3) e i suoi controlli. L'altra chat ha congelato i sorgenti locali. Catalogo v4, atlante v19 e gerarchia ARCHITECT v7 preservano le versioni storiche.

Audit installazioni e contratti: 44 pacchetti, 41 distribuibili, 80 protocolli, 78 rotte, nessuna API registrata mancante. Registro schemi: 234 identificatori e nessuna voce mancante. I controlli di scambio strutturali non sono una qualifica fisica dei risultati.

Il riferimento è pubblicato nel repository privato [yogibubu/nano-matrix-reference](https://github.com/yogibubu/nano-matrix-reference). La qualifica locale è completata: **6.896 test superati, 55 saltati, 3 esterni deselezionati, nessun errore residuo**. Il conteggio è per caso distinto dopo le riesecuzioni del launcher, non somma gruppi sovrapposti. La qualifica generale dei backend esterni resta distinta. La prima suite completa ha prodotto errori riproducibili e incongruenze storiche, conservati in `release/initial-suite-findings.json`. Le regressioni corrette sono state rieseguite senza aumentare le tolleranze QM/QM. Rapporto conclusivo: `release/VALIDATION.md` e `release/local-test-qualification.json`. Restano esterni il calcolo GDV+FAST_TDA su Mac Studio e la qualificazione dei campi CM5 corretti su Oracle. Il limite dell'Hessiano della formaldeide SCF standard resta documentato.

## Risultati riproducibili

- Audit trasversale: 44 pacchetti, tutte le API registrate risolvibili; nessun modulo MATRIX importato da altri checkout.
- Dipendenze: 336 collegamenti dichiarati, nessun collegamento interno mancante, nessun ciclo obbligatorio o di importazione immediata.
- Test estesi di KEYMAKER e degli strumenti selezionati: **999 superati** (`functional-tests-final.log`).
- Test di integrazione dei percorsi scientifici selezionati: **190 superati** (`integration-contracts.log`). I gruppi hanno test in comune; i numeri non vanno sommati.
- Ricontrollo dedicato della libreria e dei registri: **38 superati** (`catalog-regressions.log`).
- Analisi statica dell'intero repository: nessun errore (`lint-final.json`).
- Sei estensioni native compilate nel nuovo checkout, compresa quella LOCK. I log sono `build-matrix-*.log`.

## Recupero delle funzionalità di entrambi i rami

Il confronto usa esclusivamente le revisioni congelate delle due sorgenti. I controlli sono ripetibili con `tools/audit/audit_feature_recovery.py`.

- **6.814 esportazioni pubbliche distinte**, verificate nelle dichiarazioni dei due rami: 12.751 controlli complessivi, 44 pacchetti e 45 namespace pubblici. Nessuna esportazione irrisolvibile.
- **37 moduli storici** accessibili mediante alias espliciti verso i proprietari canonici. Le basi di fit, i termini, il fit robusto, i pesi e le utility vibrazionali TRINITY effettivamente mancanti sono recuperati in `matrix_trinity.fitting_kernel`; geometria, primitive e trasformazioni restano in SMITH.
- **57 percorsi assenti** rispetto alle sorgenti hanno una destinazione documentata: 37 alias di moduli e 20 ricollocazioni di script o dati. Nessun percorso irrisolto in `source-path-recovery.json`.
- Nessun nome di comando, alias o opzione CLI dei parser delle sorgenti risulta perduto (`cli-recovery-input.json`). Ripristinati `sonic-scan`, `--sonic-coordinate`, `wmsrot-input` e `wmsrot-run`.
- Recuperati predittore e raffinamento MPS di GFN2, extra GPU e modelli GEOMLEARN distribuiti. LINK mantiene insieme dipolo, Hessiana analitica e cache con copie indipendenti. Corretti due tipi GF esportati dal modulo errato. Conservati anche i gruppi opzionali storici `isotope` e `multilevel`.
- Il parametro Qim storico `step_size` viene accettato come nome del budget di spostamento `trust_radius` dell'ottimizzatore canonico. Non reintroduce l'algoritmo precedente, che non gestiva coerentemente le unità del gradiente.
- La funzione benchmark `vscf_pair_modals` conserva il contratto della tupla delegando al solver GF. L'entry point storico SMITH ora espone le utility disponibili e i dati della coordinate kernel sono inclusi nella distribuzione.
- I due risultati sperimentali in conflitto sono conservati integralmente sotto `source-reports/main` e `source-reports/lock`; non sono stati mescolati dati di esperimenti differenti.

Regressione estesa dopo il recupero: **1.107 test superati**, tre avvisi PySCF sulla mancanza di OpenMP (`recovery-functional-tests.log`). Confronti numerici dedicati: **15 superati** (`merge-numerics-tests.log`), comprese tutte le rappresentazioni e le riduzioni A/S del rotore, la metrica LAM e la compatibilità Qim. Revisione e regressione dei 43 conflitti: **274 test superati** (`merge-regression-tests.log`). Controlli finali del recupero: **78 test superati** (`recovery-final-tests.log`). I gruppi hanno test in comune e non vanno sommati.

## Punti aperti per la qualifica della release

Il registro classifica ora i **98 identificatori** rimasti aperti: risultati numerici, modelli serializzati, checkpoint, griglie binarie, richieste e risultati di workflow. Il controllo comprende 223 identificatori dichiarati, 104 schemi JSON e 22 tag interni storici; non vi sono identificatori mancanti, tag obsoleti o sovrapposizioni non ammesse. Le categorie si sovrappongono nel caso della richiesta pubblica che dispone anche di uno schema JSON. Ogni nuova classificazione ha proprietario e sorgente verificabile. **87 contratti hanno soltanto i controlli del produttore**: la classificazione non li presenta come validati da uno schema o da un lettore indipendente. Gli altri 11 indicano il lettore o validatore del proprietario. Il dettaglio è in `schema-registry-audit.json` e nel registro `docs/schemas/matrix.schema-registry.v1.json`.

I test eseguiti non costituiscono una verifica completa di tutti i metodi numerici, di tutti i benchmark molecolari o dei backend esterni sulle altre macchine. La base è utilizzabile come unico riferimento di consolidamento; la qualifica scientifica della release resta aperta.

## Ripetere i controlli

Impostare `MATRIX_REFERENCE_PYTHON` su un interprete dotato delle dipendenze dichiarate. Da questo repository:

```sh
./scripts/reference-python -m matrix_core.protocol_library --verify-implementations --require-complete --output docs/audit/reference/protocol-catalog-audit.json
./scripts/reference-python -m tools.audit.audit_reference_suite --output docs/audit/reference/suite-audit.json
./scripts/reference-python -m tools.audit.audit_feature_recovery
./scripts/reference-python tools/audit/check_schema_registry.py
./scripts/reference-matrix --help
```

I launcher usano i sorgenti di questo repository anche quando il percorso contiene spazi. I comandi già installati nell'ambiente globale possono ancora puntare al vecchio checkout: per questa base utilizzare i launcher indicati.

## Inventario completo

| Pacchetto | Stato | Ruolo | Operazioni proprietarie |
|---|---|---|---|
| matrix-apoc | suite | electronic-analysis | apoc |
| matrix-architect | suite | field-authoring | architect |
| matrix-cfour | suite | qm-provider | cfour |
| matrix-chem | suite | perception-engine | chem |
| matrix-cli | suite | command-orchestrator | cli |
| matrix-composite | suite | composite-method-orchestration | composite |
| matrix-core | suite | infrastructure | environment, host_qualification, execution_routing, workflow |
| matrix-cypher | suite | ensemble-analysis | cypher |
| matrix-dvr | suite | large-amplitude-solver | dvr |
| matrix-engines | suite | execution-runtime | remote_transport |
| matrix-epoc | suite | boundary-field-runtime | epoc |
| matrix-et | suite | qm-provider | et |
| matrix-fragment-ndo | sperimentale | experimental |  |
| matrix-fragments | suite | fragment-service | fragments |
| matrix-gaussian | suite | qm-provider | gaussian |
| matrix-geomlearn | sperimentale | experimental |  |
| matrix-gf | suite | harmonic-analysis | gf |
| matrix-gfn2 | suite | resident-semiempirical-runtime | gfn2 |
| matrix-gui | suite | keymaker-orchestrator | keymaker |
| matrix-kinetics | suite | kinetics | kinetics |
| matrix-link | suite | realization-and-optimization | link |
| matrix-mifune | suite | molecular-dynamics | mifune |
| matrix-molpro | suite | qm-provider | molpro |
| matrix-morpheus | suite | semiexperimental-refinement | morpheus |
| matrix-mrcc | suite | qm-provider | mrcc |
| matrix-niobe | suite | inspection-exploration | niobe |
| matrix-numerics | suite | numerical-runtime | numerical_backend |
| matrix-oracle | suite | perception-service | oracle |
| matrix-orca | suite | qm-provider | orca |
| matrix-pdvci | sperimentale | experimental |  |
| matrix-pyscf | suite | qm-provider | pyscf |
| matrix-qm | suite | qm-contract | qm |
| matrix-rama | suite | reaction-path-ensemble | rama |
| matrix-rovib | suite | rovibrational-analysis | rovib |
| matrix-sentinel | suite | sampling-service | sentinel |
| matrix-seraph | suite | solvent-environment | seraph |
| matrix-smith | suite | coordinate-authoring | smith |
| matrix-switch | suite | structure-seeding | switch |
| matrix-thermo | suite | thermochemistry | thermo |
| matrix-trinity | suite | anharmonic-field | trinity |
| matrix-turbomole | suite | qm-provider | turbomole |
| matrix-vpt2-vci | suite | anharmonic-solver | vpt2_vci |
| matrix-xtb | suite | qm-provider | xtb |
| matrix-zaff | suite | resident-field-runtime | zaff |
