# H₂CO: confronto GVPT2 ESALC-I/ESALC-C con GDV

La tabella usa una sola superficie GDV B3LYP/6-31G(d). Per il campo
quartico semidiagonale \(F_{ijkk}\) lo stencil degli Hessiani è il riferimento
e \(q_k=\pm0,16\), un modo normale adimensionale per volta: **13 Hessiani
per carta**, senza spostamenti simultanei di due modi. In ESALC-I il massimo
spostamento di una componente cartesiana, per i modi 1–6, è rispettivamente
0,01595, 0,01465, 0,01360, 0,00466, 0,01028 e 0,00965 Å. Gli spostamenti
sono applicati tramite la trasformazione modale fissata all'equilibrio;
i valori esatti per entrambe le carte sono in `comparison.json`.

La stessa regola vale per \(G''\) e per le derivate del dipolo: dai Jacobiani
analitici GDV a \(q_k=\pm0,16\) si ottengono \(D_{i,jk}\) di ordine due e
\(D_{i,jkk}\) di ordine tre; le componenti che richiedono lo spostamento
di due modi sono poste a zero. Il confronto ridotto legge **25 geometrie**
elettroniche già persistite in `point_cache/`, senza nuovi calcoli GDV.
Ogni punto contiene Hessiano e Jacobiano cartesiano **analitici** del dipolo
dal FCHK GDV. Le analisi successive leggono questi punti senza ripetere GDV.
Il piccolo gradiente residuo del riferimento è sottratto come vettore fisso
ai gradienti spostati; gli Hessiani restano invariati.

Le sei frequenze armoniche ESALC-I/ESALC-C coincidono entro
4,7×10⁻¹⁰ cm⁻¹. Le intensità armoniche dei due rami e quelle del FCHK
di riferimento concordano entro 7×10⁻⁷ km/mol.

| Modo (armonica, cm⁻¹) | IR armonica I/C | Fondamentale I/C (cm⁻¹) | IR anarmonica I/C |
|---|---:|---:|---:|
| 1 (1198,492) | 1,447 / 1,447 | 1179,833 / 1179,834 | 1,645 / 1,645 |
| 2 (1279,588) | 12,591 / 12,591 | 1258,831 / 1258,828 | 13,411 / 13,281 |
| 3 (1563,090) | 6,440 / 6,440 | 1529,395 / 1529,409 | 4,903 / 5,296 |
| 4 (1849,870) | 98,708 / 98,708 | 1823,609 / 1823,619 | 102,356 / 101,983 |
| 5 (2916,744) | 55,956 / 55,956 | 2757,941 / 2757,961 | 58,535 / 58,462 |

Il modo armonico 6 (2967,782 cm⁻¹; IR 164,700 km/mol) partecipa a una
poliade di Fermi con due combinazioni. La tabella seguente mostra i tre
autostati in ordine energetico, insieme al peso del modo 6. L'etichetta
«fondamentale 6» assegnata dal massimo peso **cambia radice** tra i due
rami perché i due pesi principali sono vicini al 50%; confrontare soltanto
quell'etichetta darebbe uno scarto spurio di 115,6 cm⁻¹.

| Radice della poliade | Energia I/C (cm⁻¹) | IR I/C (km/mol) | Peso modo 6 I/C |
|---|---:|---:|---:|
| Inferiore | 2730,484 / 2718,632 | 93,766 / 94,446 | 0,477 / 0,562 |
| Centrale | 2834,204 / 2844,817 | 87,066 / 85,929 | 0,488 / 0,411 |
| Superiore | 3082,611 / 3083,878 | 3,459 / 3,999 | 0,035 / 0,026 |

La discrepanza di circa 11 cm⁻¹ nasce dai couplings cubici di Fermi
espressi in due carte locali diverse. La connessione quadratica tra le
carte trasporta i couplings nella stessa gauge armonica. Dopo il trasporto
le energie delle tre radici ESALC-I sono 2718,583, 2844,837 e
3083,880 cm⁻¹, contro 2718,632, 2844,817 e 3083,878 cm⁻¹ in
ESALC-C: scarto massimo 0,049 cm⁻¹. Le intensità nella tabella restano
quelle dei due calcoli nativi e differiscono fino a 1,137 km/mol;
una rotazione dei momenti della sola poliade con il generatore della
connessione dà 93,078/87,024/4,178 km/mol, con scarto massimo I/C
di 1,368 km/mol. Il trasporto completo usa anche la connessione cubica
per trasformare \(D_1,D_2,D_3\), poi ricalcola il momento PT2D con
gli stati virtuali esterni alla poliade, la correzione dello stato
fondamentale e la normalizzazione del dressing. Per isolare la parte
del dipolo si usa il campo meccanico ESALC-C acquisito: lo scarto
massimo delle intensità su tutti gli stati è 0,00110 km/mol. Trasportando
anche il campo meccanico ESALC-I lo scarto massimo sulle tre radici
Fermi è 0,093 km/mol e quello su tutti gli stati 0,393 km/mol.
Questi due controlli distinguono l'errore del trasporto della proprietà
dal residuo dei campi meccanici acquisiti con stencil ridotto.
Nel ricalcolo
dalla cache i cinque modi fuori dalla poliade differiscono al massimo di
0,030 cm⁻¹; `comparison.json` distingue questo valore dallo scarto tra
radici della poliade dopo il trasporto di gauge.

Rispetto al vecchio campo completo sulla stessa superficie, l'approssimazione
su singolo modo cambia i fondamentali non risonanti al massimo di
0,077 cm⁻¹ e le intensità delle fondamentali fino a 0,505 km/mol
(ramo ESALC-I, modo 4). Le intensità più deboli possono avere una variazione
relativa maggiore. I valori completi e i pesi sono in `comparison.json`.

## Controllo esterno della poliade PT2D

I file locali `reference_gaussian_h2co.log` e
`reference_gaussian_h2co.fchk` contengono il calcolo anharmonico
G16.C02 B3LYP/6-31G(d) della stessa geometria. I grandi output QM
sono ignorati da Git; su un'altra macchina si indicano con
`--gaussian-log` e `--gaussian-fchk`.
`external_gaussian_comparison.py` verifica l'energia SCF,
le armoniche e le tre radici della poliade di Fermi insieme alle
intensità IR dopo la diagonalizzazione. Dal root del monorepo:

```sh
python3 -m benchmarks.trinity_esalci_h2co_gdv.external_gaussian_comparison
```

Il massimo scarto sulle armoniche è 0,0086 cm⁻¹; sulle tre radici
anarmoniche è 0,163 cm⁻¹ e sulle intensità 0,061 km/mol. Il risultato
e l'hash SHA-256 del log sono in `external_gaussian_comparison.json`.

## Controllo locale Morse, sottospazio ridotto

`python3 -m benchmarks.trinity_esalci_h2co_gdv.morse_reduced_control` usa
il campo e le derivate del dipolo già salvati in `field_diagnostic.npz`;
non avvia nuovi punti QM. Conserva solo C=O e i due stretching CH. I
fondamentali VPT2 del sottospazio sono 1838,794, 2782,286 e
2829,358 cm⁻¹. Sullo stesso campo quartico il variazionale dà 1839,581,
2822,449 e 2873,007 cm⁻¹; con una continuazione locale Morse che
preserva esattamente le derivate fino al quarto ordine dà 1838,682,
2780,971 e 2829,128 cm⁻¹. Le intensità VPT2 e quelle variazionali con
il dipolo cubico salvato sono rispettivamente 102,527/102,568,
59,932/60,198 e 181,363/181,739 km/mol. Il risultato dettagliato è
in `morse_reduced_control.json`. È un controllo del sottospazio di
stretching, senza i bend e senza i partner della risonanza di Fermi;
non è lo spettro completo della formaldeide. Il recupero del limite
Morse al secondo ordine è una proprietà nota del VPT2.
