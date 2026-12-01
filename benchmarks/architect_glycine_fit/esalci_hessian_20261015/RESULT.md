# Glicina: confronto anarmonico QM–ZAFF3

## Risultato

23 fondamentali SAM: scarto medio assoluto 0.871 cm⁻¹, massimo 2.284 cm⁻¹. 22 su 23 entro 2 cm⁻¹.
Le frequenze non entrano nei dati del fit. Sono usate soltanto come certificazione successiva del taglio.

| Modo | QM (cm⁻¹) | ZAFF3 (cm⁻¹) | ZAFF3 − QM (cm⁻¹) |
|---:|---:|---:|---:|
| 2 | 207.720 | 208.913 | +1.193 |
| 3 | 261.567 | 263.852 | +2.284 |
| 4 | 459.026 | 458.572 | -0.454 |
| 5 | 499.596 | 498.558 | -1.038 |
| 6 | 630.571 | 628.674 | -1.897 |
| 7 | 644.238 | 643.329 | -0.909 |
| 8 | 815.489 | 813.541 | -1.948 |
| 9 | 919.377 | 918.948 | -0.429 |
| 10 | 911.936 | 911.634 | -0.302 |
| 11 | 1114.327 | 1115.380 | +1.053 |
| 12 | 1146.830 | 1147.444 | +0.614 |
| 13 | 1169.083 | 1167.215 | -1.868 |
| 14 | 1315.815 | 1315.673 | -0.141 |
| 15 | 1367.788 | 1369.111 | +1.323 |
| 16 | 1396.618 | 1397.136 | +0.518 |
| 17 | 1449.906 | 1449.501 | -0.405 |
| 18 | 1650.980 | 1651.232 | +0.253 |
| 19 | 1818.179 | 1818.748 | +0.568 |
| 20 | 2953.587 | 2952.607 | -0.980 |
| 21 | 2943.630 | 2944.478 | +0.847 |
| 22 | 3251.264 | 3251.080 | -0.184 |
| 23 | 3366.905 | 3367.580 | +0.675 |
| 24 | 3491.822 | 3491.683 | -0.139 |

## Torsione trattata separatamente

Gap DVR sul potenziale QM: 68.957 cm⁻¹; sul potenziale ZAFF3: 69.291 cm⁻¹. Il confronto usa la stessa valle rilassata QM e la stessa inerzia variabile; non comprende una nuova ottimizzazione della valle ZAFF. Il modo 1 è escluso dai tensori anarmonici del confronto SAM e dalle poliadi.

## Campo e procedura

Livello B3LYP-D3BJ/6-31G*. 49 Hessiani salvati, con spostamenti ±0,16 adimensionali sui modi della base interna SMITH archiviata (24 coordinate indipendenti). Il campo fisico usa 42 primitive ridondanti. I dati E/G degli scan sono 216: 169 nel fit e 47 di controllo, già utilizzati durante lo sviluppo.

Si sottrae una volta il campo precedente completo, incluse elettrostatica gaussiana e vdW. Le cariche sono quelle PCS2 congelate del caso diagnostico. Le correzioni hanno energia, gradiente e Hessiano nulli al riferimento. Stretching in 1/R con De di biblioteca, angoli nelle funzioni native, torsioni periodiche e funzioni di spegnimento sono conservati.

Questa proprietà distingue fisicamente ZAFF3 dal campo quartico nei modi normali usato come riferimento locale. ZAFF3 è periodico per le torsioni, si spegne correttamente quando si rompono i legami e conserva gli asintoti delle forme native. Il campo quartico in modi normali è un'espansione polinomiale locale: non è periodico e non possiede limiti di dissociazione corretti. L'accordo spettrale misura quindi la fedeltà locale di un campo che resta fisicamente definito anche fuori dal vicinato armonico.

## Riduzione dei termini

La rappresentazione completa conteneva 5499 termini fisici, inclusi 1670 cubici su tre primitive distinte. La base indipendente e la selezione per contributo ne conservano 828, cioè il 49.6%. Tutti i coefficienti superstiti sono quindi rifittati insieme.

Il campo finale contiene 3933 termini, con una riduzione complessiva del 28.5%. Il rango osservabile passa da 4907 a 3933; il piccolo taglio successivo ha errore normalizzato cumulativo non superiore a 0.000. Le frequenze anarmoniche non sono target del rifit: pongono un limite di 0,10 cm⁻¹ alla variazione ammessa durante la selezione.

L'ultimo taglio combina quattro condizioni: rapporto almeno 4 tra le frequenze locali sqrt(Gii Kii), piccolo contributo individuale ai tensori modali F3/F4, variazione massima delle fondamentali inferiore a 0,10 cm⁻¹ e rifit quadratico vincolato al campo già certificato. Questo elimina 128 termini ulteriori; il massimo spostamento finale è 0.096 cm⁻¹.

Il campo cubico generale di 24 modi possiede già 2600 componenti indipendenti. Una riduzione molto maggiore richiederebbe quindi una nuova approssimazione di località chimica, da certificare separatamente; non è una semplice eliminazione di ridondanze.

Il fit pesa gli Hessiani nella base armonica adimensionale: la matrice di proiezione usa soltanto l'Hessiano centrale e le masse. I vincoli E/G degli scan sono inclusi nella stessa soluzione. Nessuna frequenza anarmonica è usata per determinare i coefficienti.

QM e ZAFF sono confrontati usando gli stessi punti lungo i modi normali cartesiani, differenze finite dei soli Hessiani, media delle permutazioni, quartico semidiagonale e identica procedura TRINITY GVPT2, inclusi Coriolis e selezione delle risonanze. Gli stati sono associati tramite gli autovettori.

Per le differenze seconde QM lungo spostamenti che abbassano la simmetria, si usa il limite centrale della medesima branca numerica, verificato su punti indipendenti a passi diversi. I due limiti concordano entro 0.043 cm⁻¹. I dati analitici QM originali e l'Hessiano armonico centrale non sono modificati. Il confronto con il centro grezzo resta registrato nel JSON diagnostico.

## Verifiche e stato

Errore energetico massimo sui 47 punti di controllo: 1.770 cm⁻¹. Gradiente centrale massimo: 7.81e-09 Eh/bohr. Gli Hessiani analitici sono verificati con differenze di gradienti; i test di ricostruzione, periodicità, riferimento, proiezione e riduzione passano (14 test). Il distacco di ciascuno dei nove legami verifica il limite asintotico della parte legata.

Il confronto spettroscopico è completato. La continuazione dinamica aggiunge
termini LAM--SAM periodici, spenti con valore, gradiente e Hessiano esattamente
nulli su tutto lo stencil spettroscopico. Un rappresentante ORACLE fissa la fase
di ciascun asse flessibile; i diedri ridondanti sullo stesso asse restano
coordinate di risposta. La selezione per contributo E/G seguita da rifit riduce
i nuovi termini da 962 a 874. Gli errori massimi di training sono 0.150 cm⁻¹ e
0.0004718 Eh/Å. Sui dodici punti QM fuori griglia, mai usati nel fit o nella
riduzione, sono 0.413 cm⁻¹ e 0.0004387 Eh/Å.

Il collaudo MIFUNE NVE usa 500 passi velocity-Verlet da 0.1 fs e condizioni
iniziali a 100 K. Campiona entrambe le regioni di attivazione periodica, con
escursioni massime di 0.169 e 0.189 rad. La deriva finale è -1.66e-9 Eh e la
fluttuazione RMS 1.48e-7 Eh. LINK converge in nove iterazioni dal punto
perturbato, con gradiente massimo 2.14e-5 Eh/bohr e RMSD 0.000269 Å. Il campo
serializzato `zaff3_dynamics_final_field.json` è `DYNAMICS_CERTIFIED`.

## Riproduzione

Eseguire in sequenza `fit.py`, `evaluate.py`, `check_scans.py`,
`compare_frequencies.py`, `compare_reference_limit.py`, `finalize.py`,
`improve_dynamics.py`, `refine_cn_dynamics.py`, `reduce_cn_dynamics.py`,
`compare_dynamics_frequencies.py` e `validate_dynamics.py` con i dati salvati
nella cartella. `zaff3_field.json` contiene il campo spettroscopico;
`local_fit_dynamics_final.pkl`, `final_dynamics_reduction.json` e
`dynamics_nve_validation.json` descrivono la continuazione dinamica. I nuovi
punti QM fuori griglia sono definiti da `offgrid_points.json` e dal piano
KeyMaker congelato `offgrid_oracle_launch_plan.json`.
