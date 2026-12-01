# Pirazina S0 → S1(nπ*): VH analitico in vuoto e ALPB/acqua

## Risultato

**Il primo stato nπ* della pirazina ha 24 curvature vibrazionali positive su 24,
sia in vuoto sia in ALPB/acqua.** Il VH-FCHT completo a 0 e 300 K è stato
calcolato su Oracle con TRINITY/SATI, mantenendo entrambi i campi armonici
analitici, il gradiente finale e il mescolamento dei modi. Nessun modo è stato
eliminato, reso positivo artificialmente o sostituito con la curvatura S0.

La scelta precedente era inadeguata: il filtro «energia grezza positiva e
transizione luminosa ππ*» escludeva gli stati bassi rilevanti e spostava la
ricerca su radici più alte. Inoltre «stati con curvature negative» significava
almeno una curvatura negativa per stato, non tutte le curvature negative.
H2 resta un controllo minimale archiviato, non il caso applicativo.

La pirazina S1 è una scelta motivata anche dalla letteratura: Dinkelbach e
Marian studiano la struttura vibronica S1←S0 in approssimazione Herzberg–Teller
e discutono minimi S0/S1 di simmetria D2h:
[Vibronic and spin–orbit coupling effects in the absorption spectra of pyrazine](https://doi.org/10.2298/JSC190510048D).
Questa fonte motiva il sistema; non costituisce un confronto quantitativo già
effettuato fra il nostro spettro e l'esperimento.

## Identificazione dello stato

È stata scelta **prima del calcolo in solvente la radice 1, S1 nπ***.
Non si cerca una radice alta soltanto perché ha una matrice di forza positiva.
Al riferimento planare, il peso π della buca è trascurabile e quello della
particella è 1; la buca ha popolazione Löwdin sugli azoti circa 0.71 in vuoto
e 0.70 in acqua. La dichiarazione del canale nπ* è una assegnazione chimica
esplicita, non un nuovo classificatore automatico n/σ.

APOC, con densità di transizione e overlap AO incrociato fra le geometrie,
restituisce overlap **0.99989253** e margine **0.98977354** rispetto alla
seconda migliore radice in solvente. La stessa radice è isolata e stabile nei
due ambienti.

## Modello energetico e correzione a posteriori

Si usa il percorso derivabile nativo GFN2/sTDA, non il percorso con orbitali
DFT importati. L'energia grezza S1 è negativa: **-2.98731119 eV** in vuoto e
**-2.98676730 eV** in acqua. Non si nasconde questa limitazione del riferimento
GFN2 usato con il kernel sTDA letterale.

Per riportare lo spettro in energia si applica soltanto l'endpoint nπ* già
stimato nel lavoro precedente, **+6.545663990650025 eV**, copiato da
`docs/reports/tda_three_channel_20261021/three_channel.json`. La copia dei
parametri è `previous_three_channel_parameters.json`. Nessun nuovo fit sulla
pirazina, sul solvente o sui picchi vibronici è stato effettuato.

Questa è una **traslazione costante dell'intero spettro finale**. Non si
ricalcola la correzione lungo le coordinate, non si deriva il classificatore
e non si presenta la superficie come derivata del modello corretto dipendente
dalla geometria. Gradienti, Hessiani, frequenze e forme delle bande rimangono
quelli analitici del modello nativo. Gli spostamenti relativi fra gli ambienti
non sono imposti da questa costante comune.

| Quantità | Vuoto | ALPB/acqua |
|---|---:|---:|
| Modi finali con curvatura positiva | 24/24 | 24/24 |
| Frequenza finale minima (cm^-1) | 229.103 | 228.940 |
| Frequenza finale massima (cm^-1) | 3075.147 | 3085.788 |
| Energia verticale grezza (eV) | -2.98731119 | -2.98676730 |
| Energia verticale dopo correzione (eV) | 3.55835280 | 3.55889669 |
| Origine VH 0–0 dopo correzione e ZPE (eV) | 3.36799746 | 3.37133000 |
| Variazione relativa del campo F1 rispetto a F0, norma Frobenius | 9.71% | 8.96% |
| Frazione di intensità esatta catturata dal TI | 99.9049% | 99.9030% |

Spostamento dell'origine in solvente: **+0.00333254 eV**. Questo risultato
riguarda ALPB come nel fondamentale, con riferimento orbitale e sue derivate.
Non è un modello aggiuntivo di polarizzazione specifica dello stato eccitato
o di solvatazione fuori equilibrio.

## Qualificazione numerica

1. **Hessiano molecolare analitico:** H(S1) = H(S0) + H(energia di eccitazione),
   con CPSCF misto e risposta della radice TDA. La geometria S0 viene ottimizzata
   indipendentemente in ciascun ambiente; traslazioni e rotazioni sono proiettate
   in uno spazio cartesiano costante pesato in massa a 24 dimensioni.
2. **Controllo indipendente con energie riconvergenti:** derivate seconde
   centrali lungo l'autovettore più soffice e quello più rigido, per ciascun
   ambiente, con passi 0.006, 0.003 e 0.0015 bohr. Le direzioni sono normalizzate
   in cartesiane. APOC conserva la radice con overlap >0.99999. Il massimo
   errore al passo più piccolo è **3.67e-6 Ha/bohr²** in vuoto e
   **2.66e-6 Ha/bohr²** in acqua; il segno positivo è confermato. Il criterio
   dichiarato nel driver è 2e-5 Ha/bohr² per queste due direzioni, non un
   controllo numerico di ogni elemento della matrice.
3. **Campo finale indipendente da S0:** variazione del campo circa 9–10%; mappa
   di Duschinsky completa salvata in CSV. È un VH con curvatura finale propria,
   non VG e non una copia dell'Hessiano fondamentale.
4. **Spettro TD:** 0 e 300 K, passo 0.125 fs, 8193 punti, finestra 1024 fs,
   sigma gaussiana 80 cm^-1. Confronto con 0.25 fs e 4097 punti: errore relativo
   L1 <5e-15. La finestra è convergente; area negativa residua <2e-16 a.u.^2.
5. **TI indipendente a 0 K:** 5120 transizioni in vuoto, 4096 in acqua,
   target 99.9%. La differenza integrale relativa TI/TD è rispettivamente
   0.00095120 e 0.00097034, pari alla frazione omessa dal TI entro precisione
   numerica. Non è stata rinormalizzata la progressione troncata. Il TD usa la
   correlazione armonica analitica completa, indipendente dal troncamento TI.

Il confronto riguarda la consistenza numerica del VH, non una validazione
sperimentale delle energie assolute, delle forze o del modello di solvente.
L'accoppiamento dinamico fra più stati elettronici non è incluso in questo
spettro a due superfici.

## Controllo sul trans-gliossale

Il primo stato ha **11 curvature positive e una debole curvatura negativa**;
il segno della direzione soffice è confermato dalle differenze finite delle
energie. Perciò il gliossale non viene usato per uno spettro armonico completo.
Anche questo risultato smentisce l'idea che tutte le curvature fossero negative.

Il primo passaggio sul gliossale ha incontrato il controllo molto stretto di
simmetria del tensore A_Rv (2e-11 assoluto). Una valutazione diagnostica con
somma spettrale completa ha misurato una asimmetria massima 5.82e-11, Hessiano
proiettato simmetrico entro 4.7e-12 e il controllo energetico indipendente
superato. Questa valutazione non modifica il controllo nel codice di produzione.
La pirazina non richiede tale rilassamento numerico: in acqua l'asimmetria del
tensore è <1e-12. Il driver permette la risposta iterativa di produzione o la
somma spettrale completa per una riproduzione esplicita dei due percorsi.

## File

- `pyrazine_VH_vacuum_water.pdf`, `.png`: figura verificata mediante rendering PDF.
- `summary.json`: risultati, criteri e qualificazione.
- `pyrazine/{vacuum,water}/spectrum_{0,300}K.csv`: spettro totale e componenti
  FC, HT, interferenza; nessuna normalizzazione arbitraria dell'intensità.
- `pyrazine/{vacuum,water}/lines_0K.csv`: progressione TI troncata e qualificata.
- `normal_frequencies.csv`, `duschinsky.csv` nelle rispettive cartelle:
  frequenze ordinate e mappa fra i modi. L'ordine delle frequenze non è una
  assegnazione uno a uno dei modi.
- `root_1.npz`, `model.npz`: campi, dipolo, derivate analitiche e modello VH.
- `independent_energy_curvature.json`: controllo con energie riconvergenti.
- `oracle_provenance.json`, log e `manifest.json`: provenienza e hash.

Calcolo isolato su Oracle:
`/example/compute-workspace/MATRIX-runs/tda-vh-vacuum-water-20261022-v1`.
Interprete `/example/compute-workspace/.venvs/matrix/bin/python`, OMP/OPENBLAS a un thread;
TRINITY/SATI letto da
`/example/compute-workspace/Documents/git/software/nano-MATRIX-lock-rovib-v01` tramite
`SATI_SOURCE`.

Riproduzione: `prepare.py --case pyrazine --environment vacuum --response iterative`,
`prepare.py --case pyrazine --environment water --response spectral`,
`verify.py --case pyrazine --environment vacuum` e `--environment water`,
poi `spectrum.py` con `SATI_SOURCE` impostato. `analyze.py` genera il rapporto,
i CSV e il grafico locale. Per il gliossale utilizzare `--response spectral`.
Le geometrie archiviate vengono riutilizzate; rimuovere il solo cache della
geometria in una nuova directory di calcolo per ripetere l'ottimizzazione.

Modifiche di questa richiesta: esclusivamente driver e risultati in questa
cartella. Nessuna modifica a produzione, manoscritto, parametri, commit o push.

I checkpoint TI sono cache di esecuzione conservate localmente e su Oracle;
non sono necessari per ricominciare il calcolo e non vengono versionati.
Il manifest distingue queste cache dagli artefatti pubblicati.
