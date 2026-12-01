# Collaudo KeyMaker → MIFUNE/SENTINEL — 5 ottobre 2026

Base: `683e5ea2354be32ee60ad2208c8f4a5ae1372e39`, checkout isolato. Le
esecuzioni sono state autorizzate dall'utente per gli hash dei tre piani esatti
e avviate tramite il gateway KeyMaker sul Mac locale. Atlante dei protocolli:
`5a2a4f2b5b4faa08cbc67bf31d42c742c7dd06e9d6e5f4573792ba3b4ac0621a`.

## Correzione del percorso GFN2 residente

Il bridge LINK integrato in KeyMaker invocava l'eseguibile esterno `xtb` anche
per `GFN2-xTB`. Ora quel livello usa `QMScanBackend(name="matrix_gfn2",
method="MATRIX-GFN2")`, quindi il `GFN2Calculator` residente. `GFN-FF`
conserva il suo percorso esterno. Un test reale valuta il dimero d'acqua senza
che `xtb` sia reperibile.

## Dinamica glicina II

Piani autorizzati: 100 passi iniziali `4ddc9afc9717d2db0bd2e16a25e8552e0eae8d0bbbe01d264ac39137e19de64c`;
restart fino a 200 passi `8412b87104cf4912cbfc19536c4fbdcfa413ff1d275b714d78808e4b0ceade18`.
Il motore MIFUNE usa energia e gradiente analitico LINK del composito
`GFN2-XTB+Δ(ZAFF)` v4, con il campo residuo archiviato
`docs/reports/glycine_II_v4_computed_trinity_20261005/residual-fit.zaff-field.json`
(SHA-256 `dc207ab4d63f05c19d218e6096dd8f08f3e9dc30a0d2cb86142590fb0c238823`).
La geometria iniziale ha uno spostamento di 0,04 Å sull'atomo 7. Ensemble NVE,
passo 0,1 fs, 10 K richiesti, 10 atomi.

| Controllo | Risultato |
| --- | ---: |
| Campioni e passi | 200; indici consecutivi 1–200 |
| Accordo energia potenziale tra traiettoria ed ensemble | esatto |
| Energia totale iniziale | −17,870782518489303 hartree |
| Deriva finale | −3,3591 × 10⁻⁸ hartree |
| Massima deriva assoluta | 3,4433 × 10⁻⁸ hartree = 2,1607 × 10⁻⁵ kcal/mol |
| Variazione totale tra i campioni 100 e 101 | 4,6553 × 10⁻¹⁰ hartree |

La temperatura della traiettoria varia da 0,0021 a 3,349 K; il valore di
10 K è l'impostazione iniziale, non una temperatura imposta a NVE.

Sugli stessi 200 frame ho ricalcolato gli ordini di legame con il
`GFN2Calculator` residente e applicato `BondOrderEventDetector` di MIFUNE
(soglie 0,30/0,20; persistenza 2). **Zero eventi**: tutti i nove legami
iniziali restano sopra 0,8279, mentre gli altri ordini restano sotto 0,1726.
Il risultato verifica il percorso di analisi su una traiettoria non reattiva;
non prova la sensibilità agli eventi reattivi con il composito v4.

## SENTINEL sul dimero d'acqua

Piano autorizzato `a6d2abd3bac5f4a1dcbf070b0c64595d6dca157067e7804fbd0d7c590b5b68de`:
algoritmo genetico, popolazione 4, due discendenti, una generazione, seed
20261005. SENTINEL ha prodotto quattro geometrie ammesse, senza violazioni
dei vincoli; energia minima −10,14368985729357 hartree. Le quattro energie
dell'ensemble coincidono, entro la precisione numerica riportata, con quattro
valutazioni indipendenti del `GFN2Calculator` residente sulle geometrie salvate
(massima differenza: 0 hartree).

## Verifiche e portata

`tests/test_keymaker_simulation_workflow.py`: 64 test passati. Gateway,
adattatore composito ed eventi MIFUNE: altri 9 test passati. Il controllo
`git diff --check` non segnala errori. I file di esecuzione e le autorizzazioni
sono nelle directory temporanee `matrix-keymaker-glycine-v4-nve-aumpkuwp` e
`matrix-keymaker-sentinel-gfn2-fr6evzy1` del Mac locale.

Il collaudo copre 20 fs di NVE e un ciclo SENTINEL; non misura la stabilità di
una dinamica lunga, altri ensemble o una ricerca conformazionale estesa.
