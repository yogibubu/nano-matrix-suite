# Qualifica locale del riferimento unico — 23 ottobre 2026

Repository privato: https://github.com/yogibubu/nano-matrix-reference.
Riferimento locale: `/example/local-workspace/Documents/New project/nano-matrix-reference`.

## Esito e perimetro

**PASS per il perimetro locale Darwin arm64.** Conservati tutti i 44 pacchetti delle due sorgenti: 41 distribuibili e 3 di ricerca. LOCK risiede in matrix-rovib, SATI in matrix-trinity; i proprietari scientifici e i relativi instradamenti sono verificati. Sono inclusi ARCHITECT/ZAFF4, gli script CM5, il fitter condizionato v3 e il collegamento QM/QM eccitato.

- Suite completa, con riesecuzioni per file dopo la correzione del percorso fisico dell'interprete: **6.896 casi superati, 55 saltati, 3 esterni deselezionati**. Nessun caso raccolto senza esito e nessun fallimento residuo. I gruppi sovrapposti non sono sommati: vedere `local-test-qualification.json` e tutti gli XML originali.
- Libreria unica installabile KEYMAKER: **80 manifesti, 78 rotte**, catalogo v4, atlante v19, gerarchia ARCHITECT v7. Controllati schema, digesti, alias, dipendenze, corrispondenza delle rotte e disponibilità dei proprietari. Le versioni precedenti restano leggibili e immutabili.
- Audit su tutti i 44 pacchetti: nessuna API registrata assente, nessuna importazione da un checkout storico. Inventario storico: 6.814 esportazioni distinte recuperate; verificate anche le nuove implementazioni dei protocolli al cutover.
- Registro dei contratti: 234 identificatori, 104 schemi JSON, 22 tag interni, 109 classificazioni, nessuna voce mancante. La validazione strutturale degli scambi non certifica fisicamente i risultati numerici.
- **41 wheel ricostruite e installate in un ambiente vuoto**: pip check e manifesto runtime PASS; le sei estensioni native, compresa LOCK, sono caricabili. I sorgenti dei pacchetti coincidono con quelli della build `b6dd747b`.
- QM/QM eccitato: 26 test dedicati superati e assemblaggio nativo numerico rieseguito nel riferimento; proiezione degli atomi di collegamento per gradienti e Hessiani, riferimenti APOC separati e continuità delle radici. Tolleranze invariate.
- Parità dell'ottimizzazione delle correzioni non legate: differenza massima E/G/H/HVP **1,39e-17**, per scala 1 e 0,5; eliminato soltanto il contributo moltiplicato per zero. Aumentato il budget di passi della rilassazione soft ZAFF0, senza aumentare le soglie di convergenza.
- Ruff e controllo del diff dei sorgenti: PASS. Le catture diagnostiche originali sono conservate integralmente.

## Riconciliazione delle aspettative storiche

La suite iniziale ha evidenziato conflitti di inventario e riferimenti superati. Le correzioni non sono presentate come nuove misure di accuratezza fisica:

1. Contatori e schemi seguono i pacchetti/protocolli realmente recuperati; esportazioni duplicate rimosse senza eliminare nomi pubblici.
2. Il test del compilatore di termini fisici usa distanze e angoli primitivi; una SALC può avere riferimento nullo o negativo e non è una distanza Morse.
3. I test di contatto seguono le prescrizioni congelate di ORACLE: pseudobond per il contatto aperto classificato dell'acido formico/acqua, pose per il caso imidazolo/acqua senza tale prescrizione. Restano gli altri controlli di protezione dei pseudobond e di rango.
4. Il baseline deterministico del piccolo workflow è aggiornato alla famiglia radiale permanente già approvata: energia finale -0,24518574662578077 Eh; precedente valore conservato nel fixture. Soglia numerica invariata, 5e-10.
5. Nel corpus del ferrocene il supporto efficace è misurato alla soglia di rango già esistente, 1e-8; la matrice sparsa conserva tutte le derivate più piccole ed è confrontata con la matrice densa a 1e-14. Nessuna potatura del kernel per soddisfare il test.
6. Il test della campagna MP2 verifica tutti i record dichiarati completi; i punti ancora `PENDING` non vengono certificati. L'overlay LCB25 è rigenerato verificando le identità geometriche di 27 record, senza inventare dati.
7. Il collegamento `.venv` viene risolto alla directory fisica: il percorso dell'interprete non viene troncato sullo spazio in «New project». Tutti i file di test coinvolti sono stati rieseguiti integralmente.

## Pubblicazione, attivazione e conservazione

La cronologia delle due sorgenti è pubblicata nei rami `reference-sources/main`, `reference-sources/lock` e `reference-sources/lock-cutover`; i confronti usano SHA fissati e funzionano anche senza i vecchi riferimenti locali.

I due ambienti Python precedentemente attivi e la configurazione MATRIX locale puntano al riferimento. Verificati CLI, libreria installata e importazioni dopo il trasferimento delle sorgenti.

**Finder ha trasferito nel Cestino** `nano-MATRIX` e `nano-MATRIX-lock-rovib-v01`. Prima del trasferimento sono stati verificati 46.465 file, senza differenze; fsck della cronologia PASS. L'archivio esterno completo contiene 59.097 voci ed è stato letto integralmente e verificato con SHA256. Vedere `historical-retirement.json`. Nessuna cancellazione permanente.

Per ripristinare l'archivio, estrarlo e usare `git worktree repair` sui percorsi estratti: il checkout LOCK condivide la cronologia con il vecchio checkout principale. Il riferimento pubblicato è autonomo e non dipende dall'archivio.

## Limiti dichiarati

- Calcolo reale **GDV + FAST_TDA su Mac Studio** ancora da eseguire, come già concordato.
- Qualifica indipendente dei campi **CM5/ZAFF4 corretti su Oracle** demandata alla chat che esegue i fit. Registrare un protocollo o superare i controlli del solver non promuove un campo fisico. I fit precedenti respinti restano respinti.
- L'Hessiano della formaldeide con SCF standard resta soggetto al limite documentato del controllo mixed-Fock; nessuna tolleranza è stata allargata per accettarlo.
- I tre pacchetti di ricerca, i modelli opzionali assenti e i backend esterni non sono dichiarati universalmente qualificati.
