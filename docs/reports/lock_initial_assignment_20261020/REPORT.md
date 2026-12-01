# Prima assegnazione e raffinamento progressivo LOCK

Implementati i tre passaggi: Hamiltoniano esplorativo con core LAM preservato;
ricerca globale di candidati con alternative esplicite e differenze di combinazione;
trasferimento degli stati e rilascio progressivo dei parametri nel fitter nativo.
Il comando pubblico è `matrix lock assign` e la documentazione è in
`docs/LOCK_initial_assignment.md`.

## Esempio sintetico riproducibile

La configurazione non usa dati sperimentali né calcoli QM nuovi. Un modello con
verità nota genera 38 picchi da un catalogo di 72 transizioni, attraverso J=3.
L'Hamiltoniano iniziale trascura le quartiche; il raffinamento ripristina l'intero
Hamiltoniano fornito, mantenendo inizialmente fisse quasi tutte le costanti.
Il caso è separabile (rho=0): illustra il workflow, non l'accuratezza di una
superficie torsione--rotazione realistica.

- 30 assegnazioni accettate, tutte corrette rispetto alla verità nota.
- 8 assegnazioni ambigue conservate ed escluse dai fit.
- 15 cicli indipendenti coerenti nella rete delle transizioni accettate.
- RMS iniziale 1.306742 MHz; primo fit (A) 0.494482 MHz;
  secondo fit (A,B) 0.000038969 MHz.
- Il secondo fit parte dal primo risultato accettato e amplia lo spazio LAM
  da uno a tre stati.
- Delta A recuperato 0.50001171 MHz (imposto 0.5); Delta B 0.20001141 MHz
  (imposto 0.2). Questi scarti sono compatibili con il criterio di arresto.
- I pesi di 0.02 MHz non cambiano nel fit. La scala QM di ricerca di 5 MHz
  serve solo alla generazione delle ipotesi.

Non si tratta di un test sperimentale, di un fit cieco o di una nuova prova di
convergenza vibrazionale. Nessuna promessa di assegnazione universale.

## Controlli e limiti

Regressione esistente: 680 test superati in 36.15 s. Nove diagnostiche mirate
verificano rete coerente/incoerente, conservazione dei pareggi, esclusione delle
righe di verifica, budget di ricerca, blend, invariabilità all'ordine degli input,
workflow nativo e CLI. Cinque controlli aggiuntivi verificano conservazione dei
gruppi di parametri, operatori misti LAM e core fisico, soppressione delle sole
quartiche pure e immutabilità dell'input.

L'adattatore automatico del fit corrente tratta righe LAM risolte senza spin in
rappresentazione Ir; il matcher generale accetta cataloghi indicizzati anche da
altri backend. Spin attivi, blend non modellati e trasferimenti degeneri non
vengono silenziosamente semplificati. La qualifica finale della base rimane
separata. Le procedure hanno budget finiti, preservano gli ID degli stati e
conservano l'ultimo risultato accettato quando la progressione si interrompe.

## Riproduzione

Dalla radice del checkout con i pacchetti installati:

```sh
python examples/lock/initial_assignment/run.py --out build/initial_assignment
matrix lock assign build/initial_assignment/configuration.json --surface build/initial_assignment/surface.npz --out build/initial_assignment/cli_result.json
```

In presenza di un MATRIX_HOME che identifica un altro checkout, selezionare il
checkout corrente nel launcher. I driver delle diagnostiche qui conservati usano
esplicitamente la radice corrente per la CLI e non modificano altri checkout.
