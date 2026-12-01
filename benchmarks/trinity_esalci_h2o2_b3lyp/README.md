# H₂O₂: confronto GVPT2 ESALC-I/ESALC-C

## Controllo con derivate analitiche del dipolo

`python3 -m benchmarks.trinity_esalci_h2o2_b3lyp.analytic_dipole_control`
usa G16.C02 (eseguibile `gdv`) a B3LYP/6-31G(d), sulla geometria salvata
nel confronto precedente, prima proiettata esattamente sul gruppo C₂.
A ciascun punto acquisisce Hessiano e Jacobiano
cartesiano analitico del dipolo. Lo stencil di ciascuna carta contiene soltanto
il riferimento e gli spostamenti ±0,16 lungo ognuno dei sei modi normali:
21 punti elettronici distinti in questa esecuzione, grazie al riuso dei
punti legati da C₂ e del riferimento. La cache
`analytic_point_cache` consente di ripetere tutta l'analisi senza nuovi
calcoli (`MATRIX_H2O2_CACHE_ONLY=1`). Nessuna griglia a due modi è stata
acquisita.

| Modo | ω I/C (cm⁻¹) | IR armonica I/C (km/mol) | ν I/C (cm⁻¹) | IR fondamentale I/C (km/mol) |
|---|---:|---:|---:|---:|
| Torsione | 359,736 / 359,736 | 198,922 / 198,922 | 301,631 / 302,013 | 196,038 / 196,161 |
| OO | 956,990 / 956,990 | 1,641 / 1,641 | 932,881 / 932,891 | 1,517 / 1,410 |
| Modo 3 | 1334,353 / 1334,353 | 106,491 / 106,491 | 1296,947 / 1296,993 | 107,885 / 107,868 |
| Modo 4 | 1467,119 / 1467,119 | 0,467 / 0,467 | 1431,708 / 1431,677 | 0,687 / 0,683 |
| OH 1 | 3704,125 / 3704,125 | 5,376 / 5,376 | 3517,511 / 3517,216 | 2,385 / 2,392 |
| OH 2 | 3706,591 / 3706,591 | 29,028 / 29,028 | 3528,180 / 3528,227 | 20,694 / 20,685 |

Il massimo residuo armonico è 1,18×10⁻⁹ cm⁻¹ e quello delle intensità
armoniche è 3,91×10⁻¹¹ km/mol. La derivata prima OO è lungo l'asse C₂;
le componenti proibite sono nulle già nei tensori acquisiti. La proiezione
C₂ di D1, D2 e D3 non altera le intensità anarmoniche alle cifre mostrate.
Il residuo anarmonico OO è 0,10702 km/mol e il massimo sulle sei bande è
0,12274 km/mol. Sono differenze tra le due carte sullo stesso campo
elettronico, non rumore da perdita di simmetria.

I controlli `oo_second_order_diagnostic.json`, `full_field_control.json`
e `analytic_metric_from_bprime_control` riportati più sotto usano la
precedente geometria, non proiettata alla sorgente. I loro numeri servono
come diagnostica dei termini mancanti, ma non sono direttamente confrontabili
con la presente tabella riacquisita.

G16.C02 e PySCF danno energie diverse di 0,00345 Eh alla geometria qui
utilizzata; il gradiente G16.C02 residuo è 1,18×10⁻⁴ Eh/bohr. Per questo
la tabella confronta **solo** le due carte G16.C02 sullo stesso campo e
sottrae il medesimo gradiente cartesiano di riferimento dai punti spostati.
Il confronto con la tabella PySCF seguente non attribuisce causalmente
le differenze al solo schema di acquisizione del dipolo.

I risultati completi e i tensori sono in `analytic_dipole_control.json` e
`analytic_dipole_field.npz`, generati su Oracle e conservati localmente come
artefatti di benchmark ignorati da Git.

`python3 -m benchmarks.trinity_esalci_h2o2_b3lyp.oo_second_order_diagnostic`
scompone il coefficiente d'intensità di secondo ordine del modo OO usando
soltanto l'archivio, senza nuovi calcoli QM. I contributi sono in km/mol:

| Termine | ESALC-I | ESALC-C |
|---|---:|---:|
| D1 con correzioni della funzione d'onda | −0,42448 | −0,57659 |
| D2 con perturbazione cubica | +0,04738 | −0,02296 |
| D3 diretto | +0,08601 | +0,19944 |
| Totale d'ordine due | −0,29108 | −0,40012 |

Dentro il primo termine, F4 contribuisce −0,69293 / +0,36427 e F3²
+0,25504 / −0,94742 rispettivamente; gli altri termini del campo,
inclusi G′ e G″, compensano parte della differenza. Le grandi cancellazioni
impediscono di attribuire lo scarto a un unico coefficiente. Questa è una
scomposizione algebrica del campo **semidiagonale acquisito**; non dimostra
che le due carte debbano dare la stessa intensità anarmonica quando mancano
derivate a più indici dal singolo stencil. Il rapporto numerico completo è
`oo_second_order_diagnostic.json`, anch'esso generato localmente.

## Campo completo: termini misti a due modi

`python3 -m benchmarks.trinity_esalci_h2o2_b3lyp.full_field_control`
acquisisce i quattro spostamenti ±h lungo ciascuna delle 15 coppie di modi,
per ciascuna carta. Con h = 0,16 il totale è 73 Hessiani e Jacobiani
analitici del dipolo per carta, 145 geometrie elettroniche distinte;
120 erano nuovi rispetto al controllo a modo singolo. Il rerun con
`MATRIX_H2O2_CACHE_ONLY=1` ha riusato tutti e 145 i punti. I nuovi termini
sono il potenziale quartico completo F4, la derivata metrica mista G″ e il
dipolo cubico completo D3. I campi sono salvati localmente in
`full_analytic_dipole_field.npz` e il confronto in `full_field_control.json`.

| Stencil | IR OO ESALC-I | IR OO ESALC-C | Differenza I−C |
|---|---:|---:|---:|
| Modo singolo | 1,324801 | 1,227551 | 0,097250 |
| Campo completo, dipolo ridotto | 1,323306 | 1,323037 | 0,000269 |
| Campo ridotto, dipolo completo | 1,324669 | 1,227562 | 0,097107 |
| Solo F4 completo, G″ ridotto, dipolo completo | 1,332640 | 1,234197 | 0,098442 |
| F4 ridotto, solo G″ completo, dipolo completo | 1,315232 | 1,316178 | −0,000947 |
| Campo e dipolo completi | **1,323174** | **1,323048** | **0,000125** |

Il recupero dell'accordo OO viene dunque soprattutto dai termini misti
di G″. Il dipolo cubico completo e F4 da soli non lo ottengono. Le
frequenze armoniche restano identiche entro 6,2×10⁻¹⁰ cm⁻¹. Con il campo
completo, le fondamentali OO sono 932,333 e 932,312 cm⁻¹, con differenza
0,021 cm⁻¹. Il massimo scarto dei fondamentali sugli altri modi è invece
2,48 cm⁻¹, sulla torsione: il risultato OO non va esteso senza verifica
a tutti i moti anarmonici.

`python3 -m benchmarks.trinity_esalci_h2o2_b3lyp.analytic_metric_from_bprime_control`
verifica il percorso economico: ricava B′ per le coordinate interne H₂O₂
con differenziazione automatica della loro espressione esplicita, forma
analiticamente G′ con la regola del prodotto e calcola G″ da ±0,16 lungo
un solo modo. Riutilizza **13 Hessiani** e i corrispondenti Jacobiani del
dipolo, senza nuovi punti elettronici né spostamenti a coppie nel grande
stencil. Sullo stretching OO ottiene 1,315405 km/mol in ESALC-I; il valore
con G″ acquisito dai valori di G sulle coppie, a parità di F4 e D3 ridotti,
è 1,315363 km/mol. Il massimo scarto tra gli elementi G″ dei due percorsi
è 3,87×10⁻⁴ nelle unità del campo salvato. La differenziazione automatica
è usata qui come provider B′ del **benchmark**; il protocollo generale
KeyMaker richiede B e B′ analitici nel medesimo chart e non assume che
ogni famiglia di primitive di SMITH li fornisca già.

Il file `comparison.json` contiene l'acquisizione completa di riferimento:
B3LYP/6-31G*, Hessiani cartesiani analitici, passo modale 0,16,
allineamento Eckart e gradiente cartesiano residuo sottratto come vettore
fisso. Sono stati usati 504 punti SCF, di cui 145 con Hessiano.

`comparison_single_mode.json` usa **la stessa geometria e lo stesso passo**
con il campo ridotto. Hessiani e matrice metrica sono valutati soltanto al
riferimento e a \(q_k=\pm0,16\) per ciascuno dei sei modi: 13 valutazioni
per carta, 25 Hessiani elettronici distinti. Le derivate del dipolo vengono
da valori ai singoli modi \(q_k=\pm0,16\) e \(\pm0,32\); le derivate miste
non accessibili a questo stencil sono poste a zero. In totale sono serviti
49 punti SCF, senza ripetere l'ottimizzazione. I massimi spostamenti di una
componente cartesiana ESALC-I allo step 0,16 sono 0,02870, 0,00527,
0,01670, 0,01621, 0,00877 e 0,00874 Å per i modi 1–6.

| Modo | ν completo I/C (cm⁻¹) | ν singolo I/C (cm⁻¹) | IR completo I/C (km/mol) | IR singolo I/C (km/mol) |
|---|---:|---:|---:|---:|
| 1 | 293,453 / 295,874 | 293,310 / 294,936 | 194,243 / 194,591 | 198,017 / 189,663 |
| 2 (OO) | 929,648 / 929,632 | 929,386 / 929,406 | 2,024 / 1,511 | 1,394 / 1,216 |
| 3 | 1285,683 / 1285,544 | 1285,623 / 1285,766 | 111,427 / 111,481 | 104,991 / 108,569 |
| 4 | 1426,802 / 1426,547 | 1426,741 / 1426,715 | 1,004 / 1,146 | 0,663 / 0,579 |
| 5 | 3505,821 / 3505,814 | 3505,657 / 3505,072 | 2,641 / 2,668 | 3,316 / 2,099 |
| 6 | 3510,666 / 3511,006 | 3510,525 / 3510,272 | 21,206 / 21,175 | 29,459 / 29,340 |

L'effetto massimo è 0,938 cm⁻¹ sui fondamentali e 8,253 km/mol sulle
intensità. Questo stencil è accurato per le frequenze di questa prova, ma
la perdita delle derivate miste del dipolo incide sulle intensità,
soprattutto sui due OH. Per il modo OO la variazione anarmonica d'intensità
ha ora lo stesso segno in entrambe le carte; la componente vietata dalla
simmetria nel ramo ESALC-I scende a 0,0047 km/mol.

Le sei armoniche ESALC-I/ESALC-C coincidono entro 6,2×10⁻¹⁰ cm⁻¹.
Le differenze dei fondamentali, in ordine crescente di frequenza, sono
2,421, 0,016, 0,139, 0,256, 0,008 e 0,340 cm⁻¹. La differenza maggiore
è sulla torsione HOOH, un moto di grande ampiezza. Non è stata fatta
un'altra griglia elettronica per regolare il passo dello stencil.

Il segno opposto della variazione d'intensità sullo stretch OO è analizzato
in `oo_symmetry_diagnostic.json`. Il momento di transizione ESALC-I contiene
una componente perpendicolare all'asse C₂ che aggiunge 0,435 km/mol, pur
essendo vietata dalla simmetria per questo modo. Limitando il confronto alla
componente consentita, le intensità anarmoniche sono 1,588 e 1,511 km/mol
per ESALC-I e ESALC-C: entrambe inferiori alle rispettive armoniche.
La proiezione è un diagnostico; non sostituisce l'acquisizione di derivate
del dipolo analitiche in un benchmark definitivo.

Sul campo ESALC-I a stencil singolo archiviato è ora disponibile
`python3 -m benchmarks.trinity_esalci_h2o2_b3lyp.property_symmetry_control`.
Il controllo ricava l'azione C₂ sulle coordinate ESALC-I, la trasporta
sui modi normali (inclusa la mescolanza di 0,033 fra i due OH quasi
degeneri) e proietta D1, D2 e D3 senza modificare il campo di forza o
rifare calcoli QM. Per il modo OO il contributo IR perpendicolare
all'asse C₂ scende da 0,004744 a 0,000000593 km/mol; l'intensità totale
passa da 1,393881 a 1,389137 km/mol. Sugli altri cinque fondamentali
la variazione massima è 0,0111 km/mol. Il precedente valore di
0,435 km/mol riguarda invece il campo completo, i cui tensori del
dipolo non sono archiviati: questo controllo non corregge
retroattivamente quel risultato.

I file `diagnostic_nonstationary_step_*.json` appartengono alle prove
precedenti con gradiente numerico residuo non eliminato; le loro armoniche
non coincidono esattamente e non devono essere usate come risultati del
confronto definitivo.
# Controllo Morse locale degli OH

`python3 -m benchmarks.trinity_esalci_h2o2_b3lyp.morse_reduced_control`
legge `tests/fixtures/trinity_h2o2_esalci_field_h016.npz`. Il campo ESALC-I è stato
acquisito una sola volta a B3LYP/6-31G* (PySCF), con passo normale
adimensionale 0,16, 13 Hessiani analitici e 25 punti SCF. Se l'archivio
non è disponibile, `--acquire` lo ricrea; senza quell'opzione il codice
non ripete calcoli elettronici.

Nel sottospazio dei due OH, i fondamentali VPT2 sono 3520,790 e
3524,389 cm⁻¹; il variazionale quartico dà 3587,924 e 3591,298 cm⁻¹,
mentre la continuazione locale completa dà 3519,341 e 3522,945 cm⁻¹.
Le intensità VPT2 e variazionali con lo stesso dipolo cubico sono
3,692/3,605 e 29,730/29,711 km/mol. I dettagli numerici sono in
`morse_reduced_control.json`. Questo controllo esclude torsione,
stretching OO, bending e loro accoppiamenti, quindi non rappresenta
lo spettro completo di H₂O₂.

## Torsione separata e bagno a cinque modi

\`tests/fixtures/trinity_h2o2_torsion_scan_g16.json\` conserva le energie
di 13 punti della scansione
rigida HOOH su Oracle (G16.C02, B3LYP/6-31G*, UltraFine), gli angoli,
la geometria e gli hash dei log. \`torsion_dvr_control.py\` legge solo
questi numeri: costruisce un potenziale periodico in coseni e un DVR
con inerzia angolare dipendente da φ dopo proiezione Eckart. Non avvia
calcoli QM. Il comando
\`python -m benchmarks.trinity_esalci_h2o2_b3lyp.torsion_dvr_control\`
produce \`torsion_dvr_control.json\`.

Il fit Fourier di ordine 6 ha residuo massimo di 0,190 cm⁻¹. Le prime
transizioni DVR sono 25,452 cm⁻¹ (splitting tunnel del doppio pozzo)
e 244,180 cm⁻¹; la barriera trans della scansione rigida è
293,865 cm⁻¹. La variazione 128→256 punti DVR è inferiore a
2×10⁻¹⁰ cm⁻¹ per i primi sei livelli. I cinque modi del bagno nel
campo molecolare PySCF salvato differiscono tra ESALC-I ed ESALC-C
al massimo di 0,340 cm⁻¹ nei fondamentali; la differenza massima
nelle intensità è 0,513 km/mol sullo stretching OO.

La scansione rigida G16.C02 e il campo molecolare PySCF non sono la
stessa superficie. I livelli DVR diagnosticano il carattere di grande
ampiezza della torsione e non sostituiscono i fondamentali PT2D della
tabella molecolare.
