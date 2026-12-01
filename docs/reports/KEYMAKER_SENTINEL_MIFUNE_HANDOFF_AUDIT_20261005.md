# Audit degli handoff KeyMaker verso SENTINEL e MIFUNE — 5 ottobre 2026

Base verificata: `9212d1d1f` sul checkout isolato. I GFN2 sperimentali e
`matrix-fragment-ndo` restano fuori dalla suite stabile.

## Proprietà e contratti

| Passaggio | Proprietario e contratto verificato |
| --- | --- |
| KeyMaker → SENTINEL | La richiesta `matrix.keymaker.simulation_request.v1` seleziona GA o MC; SENTINEL possiede proposta, selezione e checkpoint. LINK realizza le coordinate e valuta l'energia. Il protocollo LINK/SENTINEL usa `matrix.link.sentinel.request/response.v1`. |
| KeyMaker → MIFUNE | La richiesta seleziona MD; MIFUNE possiede propagazione e restart. L'adattatore `LinkCompositeMifuneEvaluator` richiede energia e gradiente analitico al composito LINK `GFN2-XTB+Δ(ZAFF)` e converte le coordinate da bohr ad ångström. |
| KeyMaker → esecuzione | Il workflow di simulazione assegna `sampling.conformer.v1` a GA, `sampling.monte_carlo.v1` a MC e `sampling.molecular_dynamics.v1` a MD. Il gateway congela comando, input, risorse e hash del piano prima dell'avvio. |
| MIFUNE → analisi eventi | Il manifest KeyMaker `mifune-connectivity-events.v1` assegna a MIFUNE gli eventi persistenti su traiettoria. È un passaggio successivo alla propagazione. |

L'atlante dei protocolli di calcolo conserva l'impronta
`5a2a4f2b5b4faa08cbc67bf31d42c742c7dd06e9d6e5f4573792ba3b4ac0621a`;
la biblioteca dei manifest KeyMaker conserva
`50f7ad8d8d60d59e77b206f913dfefb7e4a0f217c034589fa579978b4688fc75`.
I registri dei package e delle operazioni non segnalano proprietari errati.

## Lacuna corretta e collaudo

Il composito LINK restituisce il gradiente cartesiano come vettore piatto;
`AnalyticEvaluation` di MIFUNE richiede la forma `natoms × 3`. L'adattatore
ora rimodella il gradiente in base alle coordinate ricevute. Un test di
regressione copre entrambe le forme senza modificare energia o unità.

La batteria mirata di SENTINEL/LINK, bridge KeyMaker, restart MIFUNE,
eventi e adattatore composito passa con **191 test** dal checkout isolato.
I controlli dei confini KeyMaker, delle dipendenze e delle origini di import
di LINK, SENTINEL e MIFUNE passano.

Con il campo v4 conservato per la glicina II, un collaudo aggiuntivo ha
confrontato la valutazione diretta LINK con quella MIFUNE: differenza massima
del gradiente `2,8 × 10^-15 hartree/bohr`. MIFUNE ha completato due passi NVE
con 10 atomi, due campioni ed energie finite.

## Limiti

- I test del bridge SENTINEL usano un motore LINK controllato; i test del
  protocollo LINK/SENTINEL includono un driver di prova. Non certificano un
  campionamento lungo con un potenziale scientifico specifico.
- Il collaudo con il composito v4 verifica due passi MIFUNE e il passaggio
  analitico energia/gradiente. Non certifica conservazione a lungo termine,
  termostati, NPT o dinamica di produzione con questo campo.
- La rilevazione di eventi MIFUNE ha test propri, ma non è stata eseguita
  insieme alla traiettoria v4 della glicina in questo audit.
- Il percorso generale del menu Exploration è un piano di campionamento
  conformazionale; per avviare GA, MC o MD con il protocollo corrispondente si
  usa il workflow di simulazione, che seleziona il protocollo per sampler.

Questi limiti appartengono al successivo collaudo dei tool dedicati alle
simulazioni; non cambiano il risultato del fit armonico e del percorso fino
a MORPHEUS.
