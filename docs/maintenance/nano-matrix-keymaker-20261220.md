# Revisione dei moduli nano-MATRIX e dei protocolli KeyMaker

L'audit riguarda il checkout scientifico locale. Le dipendenze, gli import
isolati, i punti di ingresso e i protocolli sono stati verificati senza nuovi
calcoli elettronici. Le versioni storiche dei protocolli sono conservate.

| Area | Pacchetti di release |
|---|---|
| Infrastruttura | core, numerics, engines, cli, gui |
| Strutture e dati di ingresso | switch, chem, oracle, apoc, fragments |
| Struttura elettronica | qm, gfn2, composite, gaussian, molpro, mrcc, orca, cfour, turbomole, xtb, pyscf, et |
| Coordinate e campi | smith, architect, zaff, epoc, link |
| Esplorazione | sentinel, mifune, seraph, rama, cypher |
| Ispezione | niobe |
| Spettroscopia e cinetica | sparks, gf, trinity, dvr, vpt2-vci, rovib, thermo, kinetics, morpheus |

Il prefisso dei pacchetti è `matrix-`. I tre pacchetti di sviluppo
`matrix-fragment-ndo`, `matrix-geomlearn` e `matrix-pdvci` conservano lo stato
dichiarato nelle rispettive configurazioni.

## Confini tra i moduli

- ARCHITECT dichiara come integrazione opzionale le dipendenze Engines e
  Kinetics usate per preparare i campi di cattura. Kinetics dichiara il
  fornitore Numerics per la precondizione e la riduzione del problema
  ai minimi quadrati.
- Il registro include i sei strumenti per le tabelle GFN-FF e per la
  qualifica dei potenziali radiali dei lantanidi. Le campagne di
  raffinamento restano strumenti di sviluppo.
- Il catalogo KeyMaker v30 registra il calcolo della risposta del continuo
  e delle righe fotoelettroniche in SPARKS. I due percorsi riusano i
  comandi esistenti, i controlli dell'host di calcolo e l'identità della
  base degli operatori.
- Il protocollo LOCK da `f37101a58` combina il tensore di equilibrio
  BDPCS3 con le correzioni vibrazionali passive B3LYP/6-31+G(d). Richiede
  la mappa degli assi ed esclude i modi quantizzati esplicitamente. È
  una variante selezionabile con
  `matrix-keymaker --assemble-composite-rotational-input REQUEST_JSON`.
  Il catalogo v31 comprende 120 protocolli e 110 azioni nell'atlante.

L'installazione di KeyMaker con l'extra `sparks` rende disponibili questi
comandi. Gli argomenti successivi sono quelli del rispettivo comando SPARKS.

```sh
matrix-keymaker --sparks-response --help
matrix-keymaker --sparks-photoelectron --help
```

## Flussi recuperati dai rami scientifici

| Flusso | Opzione di `matrix-keymaker` | Input |
|---|---|---|
| LINK DPCS3–BDPCS3 | `--link-dpcs3-bdpcs3` | Richiesta JSON per LINK e input elettronico. La geometria corretta è prodotta solo dopo convergenza. |
| TRINITY, energia cinetica non polinomiale | `--trinity-nonpolynomial-kinetic` | Richiesta JSON per congelare il piano. |
| TRINITY, Herman–Wallis e H31 perturbativi | `--trinity-hw-h31` | Richiesta JSON per congelare il piano. |
| TRINITY, convergenza delle intensità | `--trinity-intensity-convergence` | Piano ed evidenze salvati in due file JSON. |
| TRINITY, cascata radiativa | `--radiative-cascade` | Richiesta JSON con il campo, le proprietà e lo stato riprendibile. |
| TRINITY–LOCK, assorbimento termico | `--thermal-rovibrational` | Richiesta JSON e dati TRINITY congelati. |
| LOCK, riduzione della base per moti di grande ampiezza | `--lock-cut-pruning` | Richiesta JSON e directory per confronto e checkpoint sullo stesso campo. |

Il flusso LINK deriva da `9abbbf879`. I protocolli cinetici e
Herman–Wallis/H31 provengono dal ramo `codex/lock-lam-energy-pruning`,
che fornisce anche la riduzione di base di LOCK. L'assorbimento termico e
la cascata radiativa provengono da `codex/thermal-rovibrational-protocol`.
Sono state conservate le verifiche di provenienza, le soglie e le condizioni
di ripresa dei rispettivi proprietari.

Su MAC-STUDIO passano 172 test mirati, inclusi i confronti LINK con le
geometrie di riferimento salvate, le prove di ripresa della cascata,
l'assorbimento termico e i test di proiezione della base LOCK. Il controllo
completo del catalogo verifica le implementazioni di tutti i 120 protocolli.
