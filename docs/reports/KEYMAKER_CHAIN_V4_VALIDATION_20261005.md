# Collaudo della catena GFN2-XTB + Δ(ZAFF) v4 — 5 ottobre 2026

## Protocollo e percorso canonico

Il protocollo di fit attivo in KeyMaker è `zaff-gfn2-residual-fit.v4` (SHA-256
`a9aed23cadbc6ec1ee3227cb8ef5b1d8b35cb7302cdbef5faa90ddfda11097f7`).
La biblioteca immutabile conserva le versioni precedenti per verificare i
piani storici. Dopo l'aggiunta del protocollo isotopologico, la sua identità
è `50f7ad8d8d60d59e77b206f913dfefb7e4a0f217c034589fa579978b4688fc75`;
l'identità precedente resta riconosciuta per i piani già congelati.
Il percorso canonico usa SWITCH, ORACLE, SMITH, LINK, ARCHITECT v4 e TRINITY.
La variante MSR con correzioni isotopologiche congelate arriva fino a MORPHEUS.

## Glicina II e saccarina

Il fit v4 è stato eseguito sulla glicina II con l'Hessiano revDSD conservato in
`glycine_II_computed_trinity_20261004/gly_II.fchk.gz` e sulla saccarina con il
record MP2/def2-TZVP `data/lcb26/harmonic/MP2_def2-TZVP/saccharin.json`.
Gli SHA-256 dei due ingressi sono rispettivamente
`3b68f2f5bed563edd6e5dced3b5e1b28530bfea15be2e6cea128d5d2448c2191`
e `5dd81f40c31134ca1a856385d08885c16537c7cdef9832c6dbb8f689944466c7`.

| Molecola | Errore massimo gradiente composto (hartree/bohr) | Errore relativo Hessiano | XH con due energie | Scarto massimo delle frequenze sopra 2500 cm⁻¹ |
| --- | ---: | ---: | ---: | ---: |
| Glicina II | 6,865 × 10⁻⁹ | 0,001707 | 5 | 18,08 cm⁻¹ |
| Saccarina | 4,358 × 10⁻⁹ | 0,0000850 | 5 | 2,34 cm⁻¹ |

Entrambi i fit sono accettati. I due campi hanno energia correttiva zero al
riferimento, cariche ZAFF nulle e nessun termine van der Waals ZAFF. In
ciascun caso i cinque XH usano esattamente due energie GFN2 aggiuntive per
legame; gli altri stretching mantengono lo stencil di gradienti previsto da
v4. Le frequenze riportate sono confronti armonici ordinati; gli scarti
massimi sull'intero spettro sono 65,70 cm⁻¹ (glicina) e 85,91 cm⁻¹
(saccarina), concentrati nei modi a frequenza più bassa. Questi confronti
non costituiscono un'assegnazione dei modi per overlap.

Il backend pubblico LINK `%Backend=gfn2_zaff_composite_two_morse_energy_xh`
con `%ForceField` ha completato un'ottimizzazione della glicina II dal punto
di riferimento. Il parser conserva il nome del backend, così LINK verifica
la richiesta esplicita del protocollo v4.

## MORPHEUS

Un piano KeyMaker per la glicina II ha completato, nell'ordine, SWITCH →
ORACLE → SMITH → LINK → ARCHITECT v4 → TRINITY armonico → MORPHEUS MSR.
Il fit ARCHITECT è accettato e il piano risulta completo. L'input MORPHEUS è
`docs/reports/morpheus_glycine_II_dpcs3_20261004/glycine_II_dpcs3_table5_constraints.msr`
(SHA-256 `a26e8e0eb2b0c8ed6c6ab8577c57da1f9ff1065dbb288b4d833b5b066dda984d`).
La consegna scientifica resta `REVIEW_REQUIRED` secondo la politica DPCS3
di controllo dei singoli parametri geometrici. Questo percorso usa i
`dbvib` congelati nell'MSR; non certifica le correzioni isotopologiche
ricalcolate dal campo composito v4.

La prova in `docs/reports/glycine_II_v4_computed_trinity_20261005/` confronta
due acquisizioni del medesimo composito v4. La prima calcola energie e
gradienti a due passi lungo i 24 modi di ciascuno dei 10 isotopologhi;
determina soltanto F_{jkk} e F_{iiii} diagonali. La seconda calcola il
tensore cubico completo una volta sul parent mediante differenze di Hessiani
analitici, lo conserva nel campo interno non ridondante e lo trasforma nei
modi GF di ogni isotopologo senza nuovi calcoli elettronici.

| Percorso | Valutazioni elettroniche | Tempo di acquisizione | RMS MORPHEUS |
| --- | ---: | ---: | ---: |
| E/G per isotopologo | 960 energie + gradienti | 3,37 s | 0,281 MHz |
| Hessiani sul parent e trasformazione | 97 Hessiani, incluso il riferimento | 55,06 s | 0,274 MHz |

Per questa glicina con 10 isotopologhi E/G costa circa 16,4 volte meno.
Estrapolando il costo medio misurato per isotopologo, le due strade si
incrociano intorno a 164 isotopologhi; la soglia vale soltanto per questa
molecola, questa implementazione seriale e gli stencil a due passi. Il massimo
scarto relativo dei F_{jkk} tra le due strade è 0,018% e quello di ΔBvib
è 0,335 MHz. Entrambi i fit hanno rango 19/19 e restano `REVIEW_REQUIRED`
secondo la politica geometrica DPCS3. La tabella e gli scarti per isotopologo
sono riproducibili con `compare_acquisition_routes.py` e conservati in
`acquisition-route-comparison.json`.

I due percorsi usano uno stato SCF indipendente per ogni punto, attraverso
GFN2Calculator e il composito LINK. Il riuso sequenziale introduceva errori
nei gradienti sufficienti a falsare le derivate terze e negli Hessiani
sufficienti a falsare il cubico completo. Il residuo di simmetria del cubico
da Hessiani è sceso da 0,000731 a 0,00000844. Le variazioni relative di
F_{jkk} E/G tra i due passi restano sotto 0,09%.

Il controllo supplementare su parent e OD_NH2 usa anche il passo 0,01.
Le due estrapolazioni E/G (0,01/0,02 e 0,02/0,04) differiscono nei ΔBvib
di meno di 0,000001 MHz: lo scarto residuo di 0,335 MHz rispetto alla strada
con Hessiani non è un errore di passo E/G. Metrica e Coriolis coincidono entro
3 × 10^-9 MHz; lo scarto viene interamente dal contributo di potenziale.
Sulla costante A è distribuito su più modi, soprattutto tra 950 e
1670 cm^-1, senza un solo modo anomalo dominante. Gli scarti dettagliati
sono in `step-stability.json` e `acquisition-route-comparison.json`.

KeyMaker espone entrambe le acquisizioni tramite il nuovo protocollo
immutabile `trinity-isotope-deltabvib-acquisition.v1` (SHA-256
`69523edee4145023cbc1e83b80524be8d1647f5bee78cd7d724b1f705997421b`).
L'opzione `auto` misura un punto E/G e un Hessiano sul sistema corrente e
registra la scelta, i tempi, i passi, gli SHA-256 degli ingressi e gli
isotopologhi. Entrambe le strade hanno riprodotto da KeyMaker le correzioni
del rapporto; E/G coincide esattamente e gli Hessiani entro 2 × 10^-8 MHz.
I manifest precedenti rimangono immutati e i piani congelati con la vecchia
impronta di biblioteca rimangono validabili tramite i loro hash di stadio.
Il collaudo salvato in `glycine_II_v4_computed_trinity_20261005/keymaker-eg/`
esegue la selezione automatica KeyMaker, produce le osservazioni corrette,
le passa a MORPHEUS e ottiene 0,280832 MHz RMS con rango 19/19 e stato
`REVIEW_REQUIRED`. L'atlante dei calcoli passa alla nuova versione v7;
le versioni precedenti restano conservate.
L'operazione è esposta da `matrix-keymaker --trinity-isotope-acquire` con
`--trinity-geometry`, `--trinity-hessian`, `--trinity-force-field`,
`--trinity-msr` e `--trinity-output-dir`. `--trinity-method` accetta
`auto`, `isotope_energy_gradient` o `parent_analytic_hessian`;
`--trinity-require-full-cubic` impone la seconda strada.

## Regressioni e pulizia

La batteria trasversale di SWITCH, ORACLE, SMITH, LINK, ARCHITECT, TRINITY,
MORPHEUS, APOC e KeyMaker ha superato 263 test; altri otto test del percorso
operativo KeyMaker hanno superato il controllo. Un test end-to-end include
ora il ramo v4 fino a MORPHEUS MSR. Le versioni storiche dei manifest non
sono state riscritte; la nuova biblioteca aggiunge una versione e conserva
la verifica dei manifest precedenti.

I fit e i calcoli diagnostici sono stati eseguiti in directory temporanee
dal checkout locale, che contiene anche modifiche preesistenti fuori da
questa pulizia. Per una certificazione riproducibile dei numeri scientifici
occorre ripetere questi due casi su un checkout pulito con lo stesso
protocollo e gli stessi ingressi congelati.

## Verifica di chiusura degli handoff

Dopo il commit della catena v4, una seconda regressione degli ingressi pubblici
di SWITCH, ORACLE, SMITH, LINK, ARCHITECT, TRINITY, MORPHEUS, APOC e KeyMaker
ha superato 119 test. La batteria trasversale più ampia ha superato 879 test.
È stata eliminata l'ambiguità della CLI KeyMaker tra acquisizione isotopologica
e operazione canonica: richieste simultanee ora falliscono prima dell'esecuzione.
L'acquisizione TRINITY usa la singola costante del protocollo ARCHITECT v4
attivo definita in `matrix_core`, evitando una seconda selezione indipendente
della versione. Il test mirato della CLI ha superato 8 casi.
