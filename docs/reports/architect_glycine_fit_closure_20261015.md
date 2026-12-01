# Glicina — verifica finale del candidato ZAFF3

**Esito: non certificabile per uso vibrazionale.**

Il candidato congelato ha 622 coefficienti liberi e 1070 termini fisici di
correzione. È stato selezionato esclusivamente da energie e gradienti QM,
con vincoli sul campo armonico al riferimento.

| Controllo | Risultato |
|---|---:|
| Errore massimo E sui 47 punti di selezione | 2,459 cm⁻¹ |
| Errore massimo G sui 47 punti | 0,01370 Eh/Å |
| Gradiente totale al riferimento | 6,94 × 10⁻⁹ Eh/bohr |
| Errore relativo dell'Hessiano al riferimento | 1,68 × 10⁻⁵ |
| Differenza E fra funzioni produttive e matrice del fit | 5,00 × 10⁻¹⁶ Eh |
| Differenza G fra funzioni produttive e matrice del fit | 1,23 × 10⁻¹⁵ Eh/Å |

Sono stati calcolati 49 Hessiani analitici completi, includendo elettrostatica
e vdW, e simmetrizzati prima dell'uso. Differenze finite lungo singoli modi
forniscono F3 e il quartico con indici ripetuti. TRINITY usa il contributo
Coriolis e la selezione delle risonanze già disponibile. Questo controllo
riguarda i SAM: il modo torsionale 1 è escluso dai termini anarmonici del
potenziale. Non sono state calcolate intensità né uno spettro accoppiato LAM/SAM.

Le frequenze fondamentali risultano non fisiche, con valori negativi fino a
circa −388000 cm⁻¹. Dimezzando il passo adimensionale da 0,16 a 0,08 il problema
persiste. Gli Hessiani ai punti spostati riproducono le differenze dei gradienti
produttivi con errori relativi di 2,52 × 10⁻⁹ e 3,72 × 10⁻¹⁰ nei due controlli.
Il candidato è respinto per uso vibrazionale, senza usare come requisito
l'accordo con un quartico QM. Le cause specifiche dell'instabilità del fit
richiedono un'analisi della determinazione dei coefficienti.

I punti sono già stati usati nello sviluppo: non sono una certificazione cieca.
Input, coefficienti, Hessiani e programma di riproduzione sono salvati in
`benchmarks/architect_glycine_fit/eg_only_20261015/`. Non sono stati lanciati
nuovi calcoli QM. Il rapporto JSON contiene tutti i valori e gli hash.

I tre percorsi scientifici restano distinti: differenze finite degli Hessiani
QM nei modi normali; fit E/G QM nei modi normali ESALC-C/I; fit ZAFF3 sulle
primitive, seguito dalla differenziazione della PES fittata. Questa verifica
riguarda il terzo percorso e questo specifico candidato.
