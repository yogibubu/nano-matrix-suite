# Protocollo Keymaker: correzione ZAFF residua a GFN2-XTB

## Scopo

Costruire con ARCHITECT, orchestrato da Keymaker, un campo ZAFF additivo a
GFN2-XTB. Il campo riproduce al punto di riferimento l'Hessiano differenza fra
un calcolo QM accurato e GFN2-XTB, e annulla il gradiente GFN2 assumendo nullo
quello del riferimento. Non è un campo ZAFF autonomo e non sostituisce
GFN2-XTB:

\[
E_{\mathrm{modello}}(\mathbf R)=E_{\mathrm{GFN2}}(\mathbf R)
 + E_{\mathrm{ZAFF,res}}(\mathbf R).
\]

La correzione è interpretata come una parametrizzazione empirica di
correlazione locale intra-legame e inter-legame. I termini diagonali associati
agli allungamenti rappresentano la componente intra-legame; i termini accoppiati
fra coordinate primitive, incluse le coordinate angolari, rappresentano la
componente inter-legame. Questa interpretazione motiva il modello, ma non
equivale a un calcolo MP2.

## Dati di ingresso

Keymaker deve congelare un unico record di riferimento contenente:

1. \(G\): migliore geometria disponibile, coordinate cartesiane, ordine degli
   atomi e provenienza del metodo geometrico;
2. \(F\): Hessiano cartesiano del miglior metodo QM disponibile, con metodo,
   base, carica, molteplicità, unità e geometria effettiva del calcolo, se
   disponibile; il gradiente QM, se presente, è conservato soltanto come
   informazione di provenienza;
3. gradiente e Hessiano cartesiani GFN2-XTB valutati sulla geometria \(G\),
   con identico ordine atomico, carica e molteplicità, includendo i termini
   energetici attivi nel calcolo GFN2-XTB dichiarato;
4. topologia, coordinate primitive e matrice B congelate da ORACLE/SMITH;
5. provenienza, hash e log di entrambi i calcoli.

Non si ottimizza nuovamente \(G\) e non si cambiano le corrispondenze atomiche
durante il fit. Come nel campo GF, \(G\) e \(F\) possono provenire da metodi e
geometrie non perfettamente coincidenti: si assume la coppia migliore
disponibile come riferimento. L'Hessiano \(F\) è usato come curvatura target a
\(G\), dichiarando l'approssimazione quando la sua geometria di calcolo è
diversa. Prima della sottrazione, i blocchi cartesiani di \(F\) sono portati
nel frame di \(G\) mediante allineamento rigido, se necessario; la differenza
geometrica residua viene registrata, senza fingere che sia nulla. Il gradiente
QM target è posto a zero per questa convenzione, anche
se \(G\) non è rigorosamente un minimo del metodo usato per \(F\). Un eventuale
gradiente QM calcolato non modifica il target e non è una condizione di
ammissione al fit. Keymaker registra separatamente le provenienze di \(G\) e
\(F\), le rispettive geometrie disponibili e questa assunzione.

## Target del fit

Alla geometria di riferimento \(G=\mathbf R_0\), ARCHITECT deve costruire i
target cartesiani convenzionali

\[
\Delta \mathbf g = -\mathbf g_{\mathrm{GFN2}},
\qquad
\Delta \mathbf H = \mathbf H_{\mathrm{QM}}-\mathbf H_{\mathrm{GFN2}}.
\]

Il gradiente del campo ZAFF residuo alla geometria fornita deve quindi essere
\(\Delta\mathbf g=-\mathbf g_{\mathrm{GFN2}}\). Il gradiente del modello
composto, \(\mathbf g_{\mathrm{GFN2}}+\mathbf g_{\mathrm{ZAFF,res}}\), deve
essere nullo al riferimento per assunzione. Un eventuale gradiente QM calcolato
non sposta il target del fit.

Analogamente, l'Hessiano del campo ZAFF deve ricostruire \(\Delta\mathbf H\),
così che il modello composto ricostruisca \(F\) come target a \(G\).
Sottrazione, conversione delle unità e proiezione nelle coordinate primitive
devono mantenere lo stesso ordine: prima si verificano unità e simmetria in
cartesiane, poi si proiettano residuo di gradiente e residuo di Hessiano sulla
stessa matrice B congelata.

## Fit ARCHITECT

ARCHITECT usa simultaneamente residuo di gradiente e di Hessiano, non l'Hessiano
QM assoluto, per stimare le costanti forza, gli accoppiamenti e i parametri di
equilibrio \(R_0,\theta_0\). La geometria fornita è il punto in cui si
valutano i residui; i parametri \(R_0,\theta_0\) del solo campo correttivo non
vanno fissati ai valori geometrici di quel punto. Devono poter produrre lì un
gradiente ZAFF non nullo pari a \(\Delta\mathbf g=-\mathbf g_{\mathrm{GFN2}}\).
In tal modo il modello composto ha gradiente nullo al riferimento, mentre i
parametri di equilibrio del correttivo possono essere spostati rispetto alle
coordinate geometriche misurate. Il fit non deve imporre che il campo ZAFF sia
stazionario da solo nella geometria di riferimento.

Il campo prodotto è una correzione bonded-only da sommare a GFN2-XTB. Non deve
aggiungere una seconda energia elettrostatica, dispersione o repulsione
non-bonded ZAFF. Tali contributi appartengono al calcolo GFN2 di base; il
residuo QM-GFN2 può comunque riflettere empiricamente il loro errore al punto di
fit tramite i parametri locali. In questo protocollo tutte le cariche ZAFF
sono poste esattamente a zero e non sono definiti termini van der Waals ZAFF:
le funzioni locali non dipendono dalle cariche. Dal campo QM si sottrae solo il
gradiente e l'Hessiano completi di GFN2-XTB, senza un'ulteriore sottrazione
elettrostatica o van der Waals ZAFF. La costante energetica della correzione è
fissata in modo che \(E_{\mathrm{ZAFF,res}}(G)=0\) esattamente: al riferimento
l'energia del modello composto è quella di GFN2-XTB.

## Controlli e artefatti Keymaker

Keymaker conserva almeno questi artefatti, legati agli hash degli ingressi e
del protocollo:

- bundle QM dell'Hessiano \(F\), con geometria effettiva e gradiente QM quando
  disponibili;
- bundle GFN2-XTB di gradiente/Hessiano alla geometria di riferimento;
- residui cartesiani \(\Delta\mathbf g\), \(\Delta\mathbf H\) e loro versioni
  proiettate;
- manifest delle coordinate primitive e matrice B congelata;
- campo ZAFF residuo, parametri \(R_0,\theta_0\), costanti e accoppiamenti;
- rapporto di ricostruzione che confronta, alla geometria di riferimento,
  gradiente composto con zero e Hessiano composto con il target QM.

I controlli bloccanti sono: GFN2 valutato esattamente a \(G\) e stesso ordine
atomico fra \(G\), \(F\) e GFN2; allineamento dei frame e registrazione
dell'eventuale differenza geometrica fra \(G\) e \(F\); unità esplicite e
coerenti; Hessiani simmetrici; corrispondenza completa delle
coordinate primitive; registrazione dell'assunzione di gradiente QM target
nullo; gradiente ZAFF confrontato con \(-\mathbf{g}_{\mathrm{GFN2}}\), senza
azzerarlo; gradiente composto nullo e Hessiano composto ricostruito contro il
dato QM; registrazione dei residui e
della condizione/rango del fit. Le tolleranze numeriche sono quelle dichiarate
dai backend e dalla precisione dei dati di riferimento, non soglie allentate per
favorire il fit.

## Collegamento Keymaker

Il protocollo canonico installato `zaff-gfn2-residual-fit.v4` è esposto con
`--fit-gfn2-residual-zaff`, `--zaff-smith-xyzin` per \(G\), `--zaff-hessian`
per \(F\) e `--zaff-fit-output` per il rapporto. Keymaker usa il calcolatore
residente `matrix_gfn2.GFN2Calculator` alla geometria \(G\) e congela nello
stesso passaggio il bundle GFN2 di energia, gradiente e Hessiano analitico.
Il ramo canonico `--canonical-architect-model gfn2-residual` usa lo stesso
fitter ARCHITECT, senza dipendere da cariche APOC o da un seed non-bonded ZAFF.

ARCHITECT sottrae una sola volta gradiente e Hessiano GFN2 da quelli target,
proietta sulla base primitiva SMITH congelata e salva le costanti, gli
accoppiamenti, i parametri di equilibrio inferiti e gli errori di
ricostruzione. Produce il campo solo se i controlli sul gradiente e
sull'Hessiano composti passano. Il campo emesso è la compilazione funzionale
sulle **primitive SMITH**. ARCHITECT proietta separatamente il campo
quadratico QM e quello GFN2. Per ogni stretching costruisce la Morse QM con
l'alpha della biblioteca ZAFF e una Morse GFN2 con alpha ricavato dalla
derivata cubica GFN2: la correzione è la differenza fra le due funzioni. Per
ogni legame XH la derivata cubica GFN2 deriva da due sole energie aggiuntive
lungo la tangente della primitiva, a spostamenti di ±0,04 Å. Gli altri
stretching conservano lo stencil di gradienti della v3; gli XH non richiedono
gradienti o Hessiani nei punti aggiuntivi. La biblioteca ZAFF usa gli ordini
di legame nativi GFN2 e cariche locali ZAFF nulle. I termini incrociati che
contengono uno stretching usano il fattore
di smorzamento radiale già presente per gli accoppiamenti geminali, così si
annullano alla dissociazione di quel legame. Il valore, il gradiente e la
curvatura in \(G\) restano quelli del fit. L'energia correttiva in \(G\) è
esattamente zero. Le derivate cartesiane provengono dalla matrice B e dalle
derivate seconde delle primitive, non da una Taylor cartesiana.

Le versioni v1–v3 restano immutabili per i piani storici; KeyMaker seleziona
v4 per i nuovi fit canonici. Su richiesta esplicita, v2–v4 possono sostituire
la curvatura di un
unico modo immaginario del target QM con una frequenza reale dichiarata;
registra frequenza originaria, frequenza scelta e aggiornamento di rango uno
senza modificare l'Hessiano sorgente.

## Metodo composito residente in LINK

Il protocollo KeyMaker corrente `link-gfn2-zaff-composite.v3` seleziona il
backend LINK `gfn2_zaff_composite_two_morse_energy_xh` e richiede il campo
fittato con `zaff-gfn2-residual-fit.v4`. A ogni geometria il backend valuta

\[
E=E_{\mathrm{GFN2}}+\Delta E_{\mathrm{ZAFF}},\qquad
\mathbf g=\mathbf g_{\mathrm{GFN2}}+\Delta\mathbf g_{\mathrm{ZAFF}}.
\]

Quando è richiesto l'Hessiano, somma l'Hessiano **analitico** di
`GFN2Calculator.ground_state_hessian` e quello analitico della correzione sulle
primitive SMITH. Il backend verifica ordine atomico, versione e hash del fit,
carica, molteplicità, cariche ZAFF nulle, assenza di vdW ZAFF ed energia
correttiva nulla al riferimento. Può essere passato a `LINK.optimize_geometry`
come `QMScanBackend(name="gfn2_zaff_composite_two_morse_energy_xh", force_field=...)`, oppure
richiesto alla CLI KeyMaker con `--optimize-gfn2-zaff`, `--zaff-smith-xyzin`,
`--zaff-field` e `--gfn2-zaff-run-dir`. L'input pubblico LINK accetta
`%Backend=gfn2_zaff_composite_two_morse_energy_xh` e `%ForceField=<campo JSON>`.
Il risultato KeyMaker registra SHA-256 della geometria e del campo; il
contratto di resume LINK include l'hash dei byte del campo, così un JSON
modificato allo stesso percorso invalida la cache precedente.

## Ambito

Questo protocollo non cambia i protocolli esistenti, non modifica il percorso
denso GFN2-XTB e non aggiorna il manoscritto. L'accettazione al riferimento
non costituisce da sola una validazione di trasferibilità del campo.
