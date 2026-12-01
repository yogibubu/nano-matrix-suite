# nano-MATRIX — repository di riferimento

Questo repository è il punto di consolidamento incrementale del progetto nano-MATRIX.

## Stato

Il contenuto iniziale è stato importato da `l2-orca/stage` (snapshot del 18 agosto 2026): include i pacchetti `matrix-cli`, `matrix-gui`, `matrix-link`, `matrix-orca`, `matrix-qm` e i test associati. È la base integrata più ampia identificata nel workspace, ma **non è ancora dichiarata versione definitiva**.

Le altre directory sorgente e le patch restano intatte. La provenienza e la selezione dei moduli verranno registrate mentre confrontiamo i componenti; non assumere che copie parziali siano ridondanti finché ogni loro modifica non è stata confrontata.

## Percorso di consolidamento

1. Inventario delle capacità, interfacce pubbliche e dipendenze dei tools.
2. Confronto degli snapshot e selezione delle implementazioni per Architect, Trinity, Sati e Lock.
3. Definizione dei contratti fra tools e degli strumenti condivisi.
4. Consolidamento per componenti, con verifiche mirate e aggiornamento della documentazione.

## Struttura iniziale

- `packages/`: pacchetti applicativi importati dallo snapshot di base.
- `tests/`: test associati allo stesso snapshot.
- `docs/`: audit, decisioni architetturali e provenienza (da creare durante il primo passaggio).
