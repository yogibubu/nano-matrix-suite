# LINK: verifica delle ottimizzazioni vincolate

Data: 2 dicembre 2026. Base esaminata: `7a4b4775d`, con le modifiche locali
preesistenti conservate.

## Ambito

Verificati lettura dei vincoli primitivi ed espressivi, unità e periodicità,
retrotrasformazione vincolata, derivate della mappa, scansioni degli anelli e
ripartenze. I test delle mappe includono un valore fissato diverso dalla
geometria iniziale. I controlli MRCC comprendono la trasformazione dei gradienti
fra sistemi di assi.

## Correzioni

- Ogni punto riutilizzato viene verificato sulla geometria cartesiana salvata,
  anche nelle scansioni senza anelli. Vengono controllati atomi, indici,
  bersagli, valori effettivi, residui ed energia finita.
- La misura dei vincoli è condivisa fra acquisizione e ripartenza; le torsioni
  equivalenti modulo 2π vengono riconosciute.
- L'identità della scansione comprende anche il contenuto del campo di forza
  esterno. Un campo cambiato impedisce il riutilizzo dei risultati precedenti.
- Il riepilogo `points.csv` viene sostituito soltanto quando tutta la scansione
  è verificata. Un errore non tronca il riepilogo già completato.
- Eliminato il controllo duplicato sugli atomi nel ramo degli anelli.

## Verifica

Nel checkout di riferimento, con il bootstrap dei sorgenti di `tests/conftest.py`:

```sh
.venv/bin/python -m pytest -q \
  tests/test_link_gic_scan_restart.py tests/test_link_internal_constraints.py \
  tests/test_smith_gic_input.py tests/test_matrix_link_mrcc.py \
  tests/test_matrix_link_integration.py \
  -k 'gic or constrained or constraint or ring or mrcc or gaussian_like_optimization_input'
```

Risultato: **39 superati**, 83 non selezionati.

```sh
.venv/bin/python -m pytest -q tests/test_matrix_link_optimizer.py \
  -k 'optimizer_cache_contract or gradient_projection or transition_state_raw_index or initial_qm_b_prime_lifts'
```

Risultato: **9 superati**, 220 non selezionati.

Sono verifiche leggere con geometrie piccole e valutatori sintetici: nessun
calcolo elettronico, campagna numerica o benchmark produttivo è stato lanciato
sul portatile. Non costituiscono una nuova qualifica elettronica dei backend.
