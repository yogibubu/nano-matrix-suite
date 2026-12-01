# FAST_XTB: stato recuperato il 1 ottobre 2026

Questo file registra risultati e limiti osservati; non definisce o modifica il
protocollo di benchmark esistente. Le soglie SCC e la selezione dei dati del
protocollo rimangono quelle dei rispettivi file sorgente.

## Tre regimi e geometria

- Il manoscritto `FAST_XTB/manuscript/FAST_XTB.tex`, circa righe 187–200,
  registra fino a 34 AO per il kernel monolitico, 35–2999 AO per LAPACK denso,
  e almeno 3000 AO come soglia di candidatura allo SP2 sparso.
- Il crossover archiviato in
  `FAST_XTB/data/benchmarks/orbital_regime_crossover_20260929.json` usa repliche
  di metano separate: a 2904 AO denso/sparso 5,62/6,36 s; a 3000 AO
  9,50/6,44 s. È un pilot a singola campagna sopra 1600 AO, non un crossover
  certificato per liquidi compatti o catene covalenti.
- Il router con ellissoide PCA, limite di fill e stima memoria si trovava in
  `stash@{1}` del repository software ed è stato ripristinato nel checkout.
  I cluster quasi sferici restano densi; le catene allungate sono soltanto
  candidate allo sparso, con fallback denso se la purificazione automatica
  non certifica e il sistema covalente entra nel budget di memoria.

## Frammenti non covalenti e ORACLE

- La percezione delle regioni orbitali ORACLE è nel commit
  `71bef4038758970099e58066a8facdb235045035`; l'albero
  `packages/matrix-oracle` era pulito prima del recupero dei prototipi.
- La guess elettronica sperimentale recuperata da `stash@{1}^3` alimenta
  anche lo SCF denso. Un controllo sull'overlap AO tra componenti respinge
  la guess neutra quando il suo accoppiamento è forte. Non modifica le soglie
  di convergenza dello SCF globale.
- Il benchmark riproducibile è
  `benchmarks/matrix_gfn2_tblite_scaling/fragment_guess_dense.py`; risultato
  a tre campagne in `FAST_XTB/data/benchmarks/fast_xtb_fragment_guess_dense_20261001.json`. Sul
  controllo sintetico di 64 acque separate: 7→2 cicli, mediana densa
  0,1390→0,1255 s, differenza energia 9,55e-12 Ha, massima differenza
  gradiente 4,54e-7 Ha/bohr. Sul prefisso MD reale da 64 acque la guess è
  respinta: 8 cicli, stessa energia e gradiente del denso ordinario. Questo
  non dimostra un vantaggio su un liquido coesivo.

## Orbitali localizzati e percorso sparso

- `stash@{1}^3` conserva i prototipi di ibridi atomici, rotazioni di legame,
  orbitali molecolari localizzati, frammenti con embedding e diagnostica della
  concentrazione dei blocchi di Hamiltoniana. I moduli sono stati recuperati
  selettivamente; 11 test di localizzazione e rilassamento passano.
- Questi prototipi non formano ancora un percorso SCF sparso end-to-end
  certificato. Parte dei test archiviati richiede API native o risposte SCF
  presenti soltanto in `stash@{1}` e non è stata integrata nel checkout.
- Il test forzato su 366 acque (2196 AO, cutoff 20 bohr, quattro thread)
  richiede circa 650–656 s contro 19,77 s del denso, con differenza energia
  5,54e-7 Ha e differenza massima gradiente 1,67e-6 Ha/bohr. Il profilo
  attribuisce soprattutto 346,7 s a SP2, 178,1 s agli osservabili sparsi,
  66,6 s ai prodotti e 56,2 s alle congruenze. Il cutoff 16 bohr aveva
  prodotto instabilità SP2. Non esiste ancora una prova di scaling lineare
  su un sistema reale certificato.
- La catena (Gly)160 del manoscritto ha 3046 AO. I dati storici non
  certificano lo sparso: un pilot sceglie il denso per il budget di memoria,
  un altro registra un tentativo sparso fallito con fallback denso.

## Denso piccolo e confronto TBLite

- Il protocollo molecolare residente già presente in
  `benchmarks/matrix_gfn2_tblite_scaling/keymaker_molecular_dense.py` non è
  stato modificato in questo lavoro. I risultati finali 5 campagne × 9
  chiamate, un thread, target SCC numericamente identici a TBLite sono in
  `FAST_XTB/data/benchmarks/fast_xtb_molecular_dense_matched_20261001.json`.
  Il fenolo è a 0,853 contro 1,236 ms; aspirina, caffeina, triptofano e
  saccarosio sono a 3,323/3,444, 4,022/4,279, 4,728/5,001 e
  9,052/12,875 ms (FAST_XTB/TBLite). Il guadagno di 4–6% nei tre casi
  intermedi resta modesto. L'energia dei casi 21–45 differisce al più di
  1,32e-8 Ha, il gradiente cartesiano al più di 1,49e-5 Ha/bohr.
- Il kernel nativo piccolo usa ora la stessa norma RMS del vettore mixer
  TBLite; gli integrali AO sono completi per i sistemi fino a 114 AO. Le
  soglie SCC del confronto non sono state allentate. Un test numerico con
  aspirina e saccarosio protegge la parità energia/gradiente.

## Stato editoriale e verifica

- I file principale e SI del manoscritto sono aggiornati con i dati misurati,
  distinguendo i pilot storici dalle conclusioni attuali.
- Nel checkout software i test mirati restituiscono 140 passed dopo l'ultimo
  aggiornamento. Le modifiche
  locali preesistenti e gli stash originali sono conservati. Nessun commit è
  stato creato per il lavoro in corso.

## Audit successivo del denso su catene allungate (1 ottobre)

- La prova a freddo end-to-end, con un thread e target SCC TBLite invariati,
  è stata ripetuta con lo script già presente nel manoscritto
  `scripts/benchmark_extended_glycine.py`. I JSON a tre campagne sono in
  `FAST_XTB/data/benchmarks/fast_xtb_glycine_nNNN_dense_20261001.json`,
  con NNN=008,012,016,020,024,028,032,064,128. Mediane FAST_XTB/TBLite
  in secondi: n8 0,048/0,039; n12 0,110/0,086; n16 0,180/0,157;
  n20 0,287/0,262; n24 0,503/0,395; n28 0,710/0,570;
  n32 0,933/0,788; n64 4,357/4,844; n128 36,019/37,981.
  Quindi non esiste ancora un intervallo denso interamente più veloce di
  TBLite prima del crossover sparso.
- Per le catene allungate con almeno 600 AO, il percorso denso usa ora la
  riduzione generalizzata LAPACK già disponibile anche al primo calcolo.
  Il percorso delle molecole piccole fino a 114 AO resta separato. La catena
  n16, 310 AO, aveva una risalita energetica di 1,92e-5 Ha al ciclo 11 che
  provocava 79 cicli; un'accettazione limitata alla catena covalente, con
  residuo mixer in calo di oltre metà e risalita sotto 2e-7 Ha per atomo,
  consente la convergenza agli stessi target in 13 cicli. n12, 234 AO,
  passava analogamente da 90 a 14 cicli. Questa correzione non elimina il
  divario cronometrico con TBLite nel tratto n8–32.
- Il protocollo molecolare congelato, rieseguito senza alcuna modifica,
  conferma FAST_XTB più veloce per tutte le otto molecole 5–45 atomi;
  i controlli 21–45 atomi mantengono parità di energia/gradiente. I 129 test
  mirati `test_matrix_gfn2_core.py` e `test_fast_xtb_regime_recovery.py`
  passano. Il file di protocollo ha modifiche locali preesistenti che non
  sono state alterate in questo audit.
- Il troncamento AO denso da 20 a 12 bohr su (Gly)32/64 modifica energia di
  4,45e-9/9,98e-9 Ha e il massimo gradiente di circa 4,97e-9 Ha/bohr;
  le mediane a tre repliche 20/12 bohr sono 0,950/0,936 s e 4,267/4,305 s.
  Su (Gly)128 il pilot singolo dà 36,116/36,769 s. Nessun cutoff di
  produzione è stato cambiato: il guadagno end-to-end non è stabile.
- Le matrici Fock/overlap hanno fill rispettivamente ~0,167 e ~0,086
  su (Gly)32/64. Il riordino AO lungo l'asse della catena riduce la banda
  esatta congiunta da 525/1037 a 57; tuttavia `dsbgvd` con tutti gli
  autovettori richiede 0,086/0,568 s contro 0,031/0,165 s del solver denso.
  Il commutatore SCF con CSR×denso richiede 0,0233/0,0937 s contro
  0,0052/0,0453 s dei prodotti BLAS densi. Script e JSON in
  `FAST_XTB/scripts/audit_glycine_dense_{cutoff,algebra}.py` e
  `FAST_XTB/data/benchmarks/fast_xtb_glycine_n{032,064,128}_*20261001.json`.
  Il collo di bottiglia residuo è la diagonalizzazione che produce tutti gli
  autovettori; occorre mantenere località nel sottospazio occupato, non solo
  azzerare elementi prima delle moltiplicazioni.
- Il testo principale e la SI riportano esplicitamente il divario a
  158–614 AO. Entrambi i PDF sono stati compilati e le pagine modificate
  sono state ispezionate visivamente. Hash dei file sorgente e dei JSON in
  `FAST_XTB/data/benchmarks/fast_xtb_dense_locality_provenance_20261001.json`.
  Nessun nuovo commit è stato creato.

## Sottospazio occupato locale sperimentale (1 ottobre)

- Il nuovo modulo `packages/matrix-gfn2/src/matrix_gfn2/occupied_local_subspace.py`
  conserva soltanto le orbitali occupate in CSC. Calcola `P=2CCᵀ` e la matrice
  pesata non canonica `W=2C(CᵀFC)Cᵀ`, corregge l'ortogonalità entro i supporti
  atomici e riapre selettivamente i blocchi esclusi quando occorre. Il solver
  opt-in usa il residuo Fock occupato con precondizionamento locale, ricerca
  energetica e raggio/supporto adattivi. Non usa orbitali virtuali né una
  diagonalizzazione globale del Fock alla geometria bersaglio; Fock e overlap
  sono ancora densi e non si dichiara scaling lineare.
- Su sette acque (42 AO, 28 occupate) e (Gly)8 (158 AO, 92 occupate), la
  compressione statica certificata mantiene rispettivamente 83,2% e 74,7% dei
  coefficienti: |ΔE| 1,37e-11/2,36e-8 Ha, massimo |Δg| 1,52e-7/4,45e-8
  Ha/bohr. I gradienti relativi sono ottenuti da differenze finite centrali
  dello stesso funzionale nativo con trasporto metrico; i termini geometrici
  comuni si cancellano.
- Dopo lo spostamento di +0,02 Å lungo y dell'atomo di indice zero-based 3,
  la rilassazione occupata converge con residuo Fock <1e-7. Sette acque:
  26 passi, fill 83,8%, |ΔE| 1,09e-12 Ha, massimo |Δg| 1,57e-7 Ha/bohr.
  (Gly)8: 121 passi, fill 87,9%, |ΔE| 1,90e-12 Ha, massimo |Δg| 3,18e-8
  Ha/bohr. Il riferimento denso bersaglio usa target di accuratezza più
  stretti (energia 1e-9 Ha, mixer 1e-7): non è un confronto cronometrico a
  parità di arresto. Il controllo del passo 5e-4/1e-3/2e-3 bohr è stabile.
- Il prototipo resta lento: rilassamento occupato 0,056/4,11 s contro
  0,005/0,064 s per i riferimenti densi stretti sulle due geometrie. Serve
  eliminare Fock/overlap densi e accelerare il mantenimento del supporto
  prima di integrarlo nel routing o rivendicare un vantaggio. Sono passati
  16 test mirati, incluso l'audit di integrazione reale sulle sette acque;
  il protocollo congelato non è stato toccato.
- Script, geometria e JSON misurati sono in
  `benchmarks/matrix_gfn2_tblite_scaling/occupied_subspace_*` e copiati in
  `FAST_XTB/data/benchmarks/occupied_subspace_*_20261001.json`; hash e
  comandi esatti sono in
  `FAST_XTB/data/benchmarks/occupied_local_subspace_provenance_20261001.json`.
  Il manoscritto principale e la SI sono stati aggiornati e compilati, con
  controllo visivo delle pagine 11 e S17–S18. Nessun commit è stato creato.

## Follow-up sottospazio occupato e gradiente analitico (1 ottobre)

- Il precondizionatore del rilassamento occupato riusa la fattorizzazione di
  Cholesky dell'overlap per ciascun supporto distinto. Con identici 71 passi,
  soglia iniziale 1e-12 e fill finale 0,9503 su (Gly)8, lo stesso audit sotto
  cProfile passa da 2,317 a 0,993 s per il rilassamento. I tempi assoluti sotto
  profiler non sono un benchmark competitivo.
- `occupied_analytic_gradient.py` passa P e W non canonica al gradiente GFN2
  completo senza modificare il routing SCF denso. Le differenze massime del
  gradiente analitico occupato rispetto al denso stretto sono 1,53e-7 Ha/bohr
  sulle sette acque e 1,68e-7 su (Gly)8; il confronto indipendente con la
  differenza finita relativa dà discrepanze massime 7,24e-9 e 1,37e-7.
- Il pilot end-to-end finale a nove repliche include preparazione, energia e
  gradiente analitico della geometria bersaglio. Mediane denso/TBLite/occupato
  in ms: aspirina 4,388/5,193/132,656; sette acque
  2,018/1,788/37,353; (Gly)8 24,570/25,658/861,391. I due motori sono
  caricati prima di imporre un
  thread a tutti i runtime OpenMP/BLAS rilevati. I due percorsi ordinari usano
  gli stessi target SCC: il denso è più rapido per aspirina e (Gly)8,
  TBLite per sette acque in questo pilot residente.
  L'occupato usa residuo Fock massimo 1e-7, non il residuo mixer SCC, e richiede
  una soluzione densa alla geometria precedente; i suoi tempi sono diagnostici.
  Includendo anche quel seed, i totali a due geometrie sono rispettivamente
  13,019/12,315/218,741, 6,186/4,193/62,040 e
  72,541/63,703/1503,854 ms. Tutte le ripetizioni occupate passano i gate
  di energia 1e-7 Ha e gradiente 1e-6 Ha/bohr rispetto al denso stretto.
  Il fill occupato di aspirina è 0,9995: lì non c'è sparsificazione utile.
- I JSON nuovi, distinti dai risultati storici a soglia iniziale 1e-10, sono
  `occupied_subspace_relaxation_*_optimized_analytic_20261001.json` e
  `occupied_subspace_end_to_end_20261001.json`. Il manifest con hash, comandi
  e copia dei dati nel manoscritto è
  `FAST_XTB/data/benchmarks/occupied_local_subspace_followup_provenance_20261001.json`.
  Il protocollo molecolare congelato mantiene SHA256
  `7bd8ef196b9b5520d7029deb5e8e6896c115e1cb0da8df8ad080a97686a6c2dc`.

## Restart nativo denso con criterio SCC TBLite (1 ottobre)

- Per geometrie successive, il percorso denso chiuso 35--200 AO usa il DIIS
  residente nativo solo se il gap di frontiera è almeno 0,01 Ha e valgono i
  guard preesistenti per Fock nativo e diagonalizzazione diretta. Il controllo
  energia 1e-6 Ha e mixer RMS 2e-5 resta invariato. Il flag
  `MATRIX_GFN2_DISABLE_NATIVE_TBLITE_RESTART=1` ripristina il percorso
  precedente per audit. Il protocollo congelato non è stato modificato.
- Due esecuzioni indipendenti del protocollo congelato, ciascuna con cinque
  campagne di nove chiamate a un thread, sono nei JSON
  `fast_xtb_molecular_dense_{native,disabled}_restart_20261001.json` (il primo
  nome completo usa `native_restart`). Per aspirina, caffeina e triptofano i
  tempi FAST_XTB vecchio/nuovo sono 3,283/2,904, 4,311/3,831 e
  4,950/4,419 ms; TBLite nel run nuovo è 3,545, 4,344 e 5,024 ms.
  Il fenolo misura 0,859 ms contro 1,255 ms di TBLite. Gli otto casi del
  protocollo restano più rapidi di TBLite; il massimo scarto energetico dei
  casi 21--45 atomi è 8,69e-9 Ha e il massimo scarto di gradiente
  1,53e-5 Ha/bohr. Le differenze minime nei casi piccoli tra i due run
  indipendenti non sono attribuibili con sicurezza al nuovo restart.
- Nel pilot caldo a due geometrie il denso supera TBLite alla singola
  geometria bersaglio per (Gly)8, ma perde sui totali a due geometrie e sulle
  sette acque. Non è dimostrato un vantaggio universale fino al crossover
  sparso. I gruppi di test separati passano; l'esecuzione combinata di core e
  regime recovery produce un segfault nell'interfaccia TBLite anche con il
  nuovo restart disabilitato, quindi è un limite dell'harness combinato da
  indagare separatamente.

## Riconciliazione delle misure e stabilità numerica (1 ottobre)

- Tre script del manoscritto caricavano TBLite dopo aver imposto il limite di
  un thread. In una riproduzione, i runtime OpenMP/BLAS caricati in ritardo
  usavano 12 thread. Gli script aggiornati caricano entrambi i motori prima
  del limite, verificano ogni pool e salvano i thread effettivi nei JSON.
  Le vecchie misure restano archiviate, ma i relativi speedup non sono prove
  attuali a un thread.
- Il passaggio SCC a FMM a 2048 shell produceva su 600 acque un errore di
  circa 0,00542 Ha rispetto a TBLite. Il cutoff AO non ne era la causa.
  La produzione passa ora a FMM da 4096 shell, con correzione 48 bohr e
  apertura 0,05. Un test su 1025 acque sintetiche (4100 shell) confronta
  potenziale ed energia elettrostatica contro la matrice diretta. Sul bagno
  reale di 600 acque il percorso diretto SCC dà FAST_XTB 79,921 s contro
  96,582 s di TBLite, differenza energetica -3,206e-6 Ha e massimo scarto
  del gradiente 9,591e-6 Ha/bohr. È una sola campagna a freddo.
- La serie MD residente, otto dimensioni da 48 a 1098 atomi, cinque campagne
  intercalate per punto, è in
  `FAST_XTB/data/benchmarks/fast_xtb_md_water_corrected_threads_20261001.json`.
  Tutti i pool sono a un thread; a 1098 atomi il denso richiede 3,616 s
  contro 10,414 s. L'esponente end-to-end 384--1098 atomi è 2,02 per
  FAST_XTB e 2,12 per TBLite: non è scaling lineare.
- La glicina con thread verificati resta più lenta di TBLite per tutti i
  punti 8--32 residui, mentre a 64 e 128 residui il denso richiede
  4,351/36,174 s contro 4,836/37,834 s, con tre campagne ciascuno.
  I JSON sono `glycine_nNNN_corrected_threads_three_campaigns_20261001.json`.
  A 160 residui la selezione automatica sparsa ha prodotto un overflow SP2;
  il routing ora ripiega sul denso soltanto quando la memoria lo consente e
  lascia fallire le richieste esplicite dello sparso. Un test di regressione
  verifica entrambi i comportamenti. La campagna completa a n=160 include il
  tentativo fallito e misura 68,793 s contro 74,031 s per TBLite, con un
  thread verificato; il JSON è
  `glycine_n160_corrected_threads_one_campaign_20261001.json`.
  Il crossover sparso su catene covalenti
  resta non dimostrato.
- Il protocollo molecolare congelato mantiene SHA256
  `7bd8ef196b9b5520d7029deb5e8e6896c115e1cb0da8df8ad080a97686a6c2dc`.
- La percezione ORACLE delle regioni orbitali descritta nel testo principale
  è nel commit `71bef4038` (`orbital_regions.py` e relativa esportazione).
  Il modulo sperimentale `link_fragments.py` è ancora un file locale non
  tracciato e non costituisce una rivendicazione prestazionale del manoscritto.

## Fattore occupato non ortogonale a errore controllato (1 ottobre)

- Il prototipo opt-in `occupied_local_subspace.py` conserva un fattore CSC
  localizzato `C` senza ortogonalizzazione globale. Usa la metrica occupata
  `G=C^T S C` per costruire `P=2 C G^{-1} C^T` e la matrice Pulay pesata.
  La rilassazione L-BFGS aggiorna solo i coefficienti nei supporti locali;
  il residuo Fock completo decide la convergenza. Una potatura successiva
  accetta incrementi energetici fino a 1e-8 Ha. Questo e il limite di
  residuo 1,5e-6 sono approssimazioni deliberate, non equivalenti allo SCC.
- Il benchmark `occupied_metric_relaxation_audit.py` usa tre campagne
  intercalate, un thread verificato, geometria sorgente e bersaglio separate
  da +0,02 Å sull'atomo 3, e confronto fuori tempo con un denso stretto.
  Gate osservati: |ΔE| <= 1e-7 Ha e massimo |Δg| <= 1e-6 Ha/bohr. Per
  (Gly)12/16/24/32/64, tutti i run passano; i fill finali sono
  0,570/0,385/0,321/0,299/0,157. I massimi errori del gradiente sono
  6,32e-8/3,56e-7/1,80e-7/2,38e-7/2,24e-7 Ha/bohr.
- Le mediane a due geometrie denso/TBLite/localizzato in secondi sono:
  (Gly)12 0,165/0,139/0,360; (Gly)16 0,264/0,251/0,605;
  (Gly)24 0,691/0,624/1,921; (Gly)32 1,311/1,193/4,610;
  (Gly)64 6,163/7,373/31,588. Sulla sola geometria bersaglio (Gly)64
  richiede 1,817/2,379/2,823 s. Non c'è crossover prestazionale.
  `occupied_metric_locality_audit.py` mostra sul caso statico (Gly)8 che
  il fill può scendere a 0,665 con ΔE 3,88e-9 Ha e Δg massimo 3,58e-8
  Ha/bohr, ma questa compressione statica non anticipa il costo dinamico.
- I JSON locali sono `occupied_metric_relaxation_glycine{12,16,24,32,64}_lbfgs_20261001.json`
  nella directory dei benchmark. Il percorso resta cubico in parti cruciali:
  localizzazione globale della sorgente, inversa densa della metrica occupata,
  Fock e gradiente densi. Il gate energia/gradiente è stato verificato contro
  il riferimento solo offline: il residuo non è una garanzia generale della
  stessa tolleranza su geometrie non testate. Non usare questi risultati per
  rivendicare scaling lineare o sostituire automaticamente il denso.
- I test mirati di occupato/localizzazione/frammenti passano: 20 test.
  Il protocollo molecolare congelato conserva SHA256
  `7bd8ef196b9b5520d7029deb5e8e6896c115e1cb0da8df8ad080a97686a6c2dc`.
  I JSON, gli hash delle sorgenti e il comando sono copiati nel manoscritto
  (`data/benchmarks/occupied_metric_provenance_20261001.json`). Testo e SI
  riportano il risultato negativo del confronto cronometrico; entrambi i PDF
  compilano e le pagine aggiornate sono state controllate visivamente.

## Diagnosi del vero ostacolo allo scaling lineare (1 ottobre)

- Nelle catene estese, cutoff 20 bohr e un buffer hop producono circa
  100 coppie AO ammesse per AO: (Gly)64/128/160/256 hanno rispettivamente
  122862/250542/314382/505902 coppie per 1222/2438/3046/4870 AO.
  Questo certifica soltanto la crescita lineare del pattern memorizzato,
  non il tempo del calcolo energia+gradiente.
- Su (Gly)64 forzata sparsa, a un thread, l'SP2 iniziale del core converge
  in 29 iterazioni, ma il primo Fock SCC diverge dopo 72 aggiornamenti.
  Anche due buffer hop divergono (62 aggiornamenti). Gli autovalori estremi
  del Fock ortogonale al primo SCC, -0,8992 e +0,5575 Ha, sono inclusi
  nell'intervallo di Gershgorin usato dall'SP2, -2,1119/+1,5090 Ha.
  Pertanto il problema osservato non è un bound spettrale iniziale troppo
  stretto; va indagata la stabilità della ricorrenza con prodotti proiettati
  sul dominio finito. Non è disponibile alcun tempo sparse end-to-end valido
  per questa catena.
- La documentazione MOPAC conferma che MOZYME parte da LMO occupati e
  virtuali ortonormali ottenuti da una guess di Lewis, quindi usa
  pseudodiagonalizzazione sparsa a rotazioni locali. Il troncamento causa
  una piccola deriva dell'ortonormalità; la riortogonalizzazione globale
  resta opzionale perché costosa. Riferimenti primari:
  https://openmopac.net/guides/mozyme/ e
  https://openmopac.net/Manual/mozyme.html.
  Il nostro `hybrid_orbital_rotations.py` prova già rotazioni che preservano
  l'ortonormalità, ma usa matrici dense e non costituisce un solver lineare.
  Il fattore non ortogonale di `occupied_local_subspace.py` usa invece una
  inversa globale densa della metrica occupata. Per un percorso lineare serve
  evitare sia tale inversa sia la localizzazione globale da orbitali canonici,
  mantenendo un test quantitativo sulla deriva ortogonale e sull'errore
  energia/gradiente.
- Un prototipo opt-in ora applica una serie sparsa di ordine al più sei per
  `G^{-1/2}` al fattore occupato già rilassato. Su (Gly)32 e (Gly)64 bastano
  tre termini: fill del fattore ortogonale 0,438/0,240, errore massimo di
  ortogonalità 2,98e-9/2,98e-9, differenza energetica rispetto alla metrica
  esatta 6,86e-9/6,96e-9 Ha, differenza massima del gradiente
  3,26e-10/3,26e-10 Ha/bohr. Contro il denso stretto gli errori di energia
  sono 6,89e-9/7,01e-9 Ha e quelli massimi del gradiente
  2,38e-7/2,24e-7 Ha/bohr. I test mirati sono 21/21.
  Lo script riproducibile è
  `benchmarks/matrix_gfn2_tblite_scaling/occupied_local_orthogonality_audit.py`
  con `--residues 32` o `64`; i JSON omonimi nella stessa directory conservano
  tempi, thread e risultati. Sono pilot singoli di algebra e accuratezza:
  la sorgente usa ancora una diagonalizzazione/localizzazione globale
  (4,03/28,53 s), e Fock e gradiente bersaglio sono densi. Nessun vantaggio
  end-to-end o scaling lineare è stato dimostrato.

## Guess di Lewis e rotazioni LMO sparse: verifica end-to-end (1 ottobre)

- Il nuovo percorso opt-in `MATRIX_GFN2_EXPERIMENTAL_SPARSE_LMO=1`, richiesto
  esplicitamente con `density_solver="sparse-sp2"`, costruisce direttamente
  orbitali occupati e virtuali locali ortogonali dagli ibridi atomici e dal
  piano ORACLE. Include legami sigma, carbonili pi greco e doppietti isolati
  sui sistemi H/C/N/O coperti; le rotazioni occupato-virtuale non usano una
  diagonalizzazione canonica globale. Il proiettore occupato viene respinto
  quando la sua norma omessa fuori dominio supera 1e-5. Il percorso denso e
  quello sparso ordinario non attivano questo esperimento.
- Su (Gly)8, 158 AO, la guess iniziale ha fill circa 0,039 e errore di
  ortogonalità circa 1e-15. Per la catena a cutoff 30 bohr il dominio AO è
  completo: questa prova verifica l'accuratezza della formulazione, non la
  sparsità utile. Il cutoff ATM standard di 25 bohr ometteva
  3,25952e-5 Ha rispetto al grafo D4 completo; il solo percorso LMO usa ora
  50 bohr per tale termine. Il confronto denso è stato eseguito con lo stesso
  cutoff AO sperimentale di 30 bohr senza modificare l'algoritmo denso.
- Una campagna riproducibile energia+gradiente, un thread, SCC TBLite
  invariato (1e-6 Ha, 2e-5 RMS, 250 cicli), dà su (Gly)8:
  LMO 13,051 s/188 cicli, denso 0,0530 s, TBLite 0,0373 s.
  Contro un riferimento denso *separato*, con tolleranze più strette e fuori
  dal confronto cronometrico, ΔE=7,99012e-8 Ha e massimo
  ΔG=2,38614e-7 Ha/bohr. Il percorso LMO richiede anche un gate orbitale
  aggiuntivo di 1e-7; pertanto il suo tempo **non** è ancora un confronto
  rigorosamente a identico criterio di arresto con denso e TBLite. Il
  gradiente contro il denso fermato al normale criterio SCC differisce di
  circa 1,47e-5 Ha/bohr, principalmente perché quel riferimento non è
  sufficientemente stazionario per un confronto a 1e-6 Ha/bohr.
- Su (Gly)16, 310 AO, cutoff 30 bohr, lo SCF LMO rifiuta il proiettore al
  ciclo 8: norma omessa 2,423e-5 > 1e-5. A 35 e 40 bohr il fallimento è
  solo rinviato ai cicli 9 e 18; al ciclo 18 gli orbitali LMO hanno fill
  circa 0,759. Un aumento sperimentale della soglia sui coefficienti da
  1e-8 a 1e-5 ha peggiorato riempimento e convergenza ed è stato annullato.
  È necessario un aggiornamento locale che controlli la crescita del
  supporto occupato/virtuale; il percorso attuale non dimostra linear
  scaling né crossover.
- Lo script indipendente
  `benchmarks/matrix_gfn2_tblite_scaling/sparse_lmo_end_to_end.py` registra
  anche i fallimenti e salva energia, gradiente, tempi, criteri SCC e thread.
  Le due invocazioni riproducibili sono:

  ```text
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmarks/matrix_gfn2_tblite_scaling/sparse_lmo_end_to_end.py --residues 8 --output docs/reports/fast_xtb_sparse_lmo_glycine8_cutoff30_20261001.json
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmarks/matrix_gfn2_tblite_scaling/sparse_lmo_end_to_end.py --residues 16 --glycine-script /example/local-workspace/Documents/git/manuscripts/FAST_XTB/scripts/benchmark_extended_glycine.py --output docs/reports/fast_xtb_sparse_lmo_glycine16_cutoff30_20261001.json
  ```

  La geometria (Gly)8 ha SHA256
  `790b029ad5875a4af83206e8cc119f1eb7285f8094d804eada9e873691300d91`;
  il generatore (Gly)16 ha SHA256
  `5e00978d76d933713cf1a1b57eade935f7ec874644d248aa0b504b49390fa15d`.
  I test mirati sono 137 passed. Il protocollo denso congelato conserva SHA256
  `7bd8ef196b9b5520d7029deb5e8e6896c115e1cb0da8df8ad080a97686a6c2dc`.
  La percezione ORACLE descritta nel manoscritto appartiene al commit
  `71bef4038758970099e58066a8facdb235045035`; il prototipo locale
  `link_fragments.py` è ancora non tracciato e non è descritto nel manoscritto.
  Il manoscritto non è stato modificato per questo esperimento inconclusivo.
