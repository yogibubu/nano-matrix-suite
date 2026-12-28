# Libreria unica dei protocolli KEYMAKER

La libreria canonica è distribuita con `matrix-core` e si carica con `matrix_core.load_keymaker_protocol_library()`. Il catalogo versionato si trova in `packages/matrix-core/src/matrix_core/data/keymaker_protocol_catalog_v1.json`; i manifesti associati sono nella directory `data/keymaker_protocols` dello stesso pacchetto.

Questa directory contiene documentazione ed esempi di input. Il runtime risolve i protocolli dalle risorse installate di `matrix-core`, senza cercare altre copie nei checkout o nelle directory di lavoro.

La libreria consolidata contiene 76 protocolli e copre tutte le 74 rotte dell'atlante v17. Include le procedure di LOCK e SATI, i backend e gli altri proprietari scientifici. I manifesti storici restano disponibili per riprodurre i piani congelati; gli alias identificano la procedura prevista per le nuove richieste.

Il comando di validazione è:

```sh
./scripts/reference-python -m matrix_core.protocol_library --verify-implementations --require-complete --output docs/audit/reference/protocol-catalog-audit.json
```

La validazione riguarda integrità, tipi, proprietà, rotte, dipendenze e disponibilità delle API. L'esecuzione usa i tipi di richiesta specifici del proprietario; il catalogo non introduce una firma universale né sostituisce i suoi gate numerici. I calcoli elettronici richiedono il normale piano di esecuzione autorizzato.

Per cambiare una procedura congelata occorre introdurne una nuova versione, aggiornare il catalogo e le sue impronte e verificare i contratti. [Rapporto e stato della qualifica](../../docs/audit/reference/README.md).

## Relaxed electronic PMM application

[APOC relaxed electrostatic PMM, application version 5](apoc-relaxed-electrostatic-pmm.v5/README.md)
extends the existing solution sampling profile with qualified relaxed native
GDV densities, exact electrostatic integrals, vacuum/PCM/cluster comparisons
and nested 8/16/24-state checks. Its machine-readable scientific choices are
[recorded separately](apoc-relaxed-electrostatic-pmm.v5/protocol.json); the
registered sampling profile remains unchanged.
