# TODO: valutare Ito–Kurashige (2026) per nano-MATRIX / TRINITY

Riferimento: Takuma Ito e Yuki Kurashige, “Incorporating Anharmonicity of Selected Modes into Fermi’s Golden Rule Rate Calculations for Large Molecular Systems”, *Journal of Chemical Theory and Computation* (2026), DOI [10.1021/acs.jctc.6c00696](https://doi.org/10.1021/acs.jctc.6c00696). Copia del manoscritto: [`docs/papers/ito_kurashige_fgr_anharmonicity_2026.pdf`](../papers/ito_kurashige_fgr_anharmonicity_2026.pdf).

## Commento

Sì, può essere utile a nano-MATRIX, soprattutto come riferimento per estendere TRINITY verso il calcolo dei tassi di transizione non adiabatica. L’articolo di Ito e Kurashige propone di trattare anharmonicamente solo alcuni modi e mantenere gli altri armonici, usando una formulazione nel dominio del tempo della regola d’oro di Fermi.

La connessione con il tool è concreta: il flusso TRINITY ha già un percorso per costruire campi anharmonici in coordinate normali. L’articolo offre un possibile uso a valle di quei dati: combinare i modi selezionati con il contributo armonico degli altri per stimare tassi di decadimento o di intersystem crossing. Nel caso del 4-pyrone, due modi anharmonici bastavano a riprodurre quasi il tasso pienamente anharmonico; la correzione rispetto al risultato armonico era di circa tre ordini di grandezza.

## Attività da valutare

- Verificare se i campi anharmonici e le proprietà già disponibili in TRINITY forniscono gli input necessari per un prototipo di tasso Fermi: superfici dei due stati, spostamenti e accoppiamento elettronico.
- Definire una selezione dei modi candidata basata su fattori di Huang–Rhys, frequenze elevate e differenze di frequenza tra gli stati; includere anche modi con basso fattore di Huang–Rhys quando la forma della superficie potenziale indica forte anharmonicità.
- Confrontare il trattamento selettivo con il limite armonico e un riferimento anharmonico su un caso piccolo riproducibile prima di considerare sistemi più grandi.
- Valutare esplicitamente il limite dell’ipotesi di modi anharmonici non accoppiati. L’articolo trascura l’accoppiamento tra i modi selezionati e non costituisce direttamente un’estensione del calcolo degli spettri vibronici.
- Tenere presente che una torsione a bassa frequenza può avere un effetto modesto sul tasso anche quando il suo fattore di Huang–Rhys è grande.

## Esito iniziale della valutazione

Decidere se sviluppare un modulo separato per tassi di transizione non adiabatica basato su Fermi, riutilizzando i campi anharmonici di TRINITY, oppure limitare l’uso dell’articolo a una guida per scegliere i modi anharmonici nei futuri modelli vibronici.

## Rivalutazione per SATI: divario e sviluppo prioritario

La direzione utile è SATI, non LOCK. Nel codice SATI/TRINITY esistono già due
mattoni distinti:

- `harmonic_nonradiative_rate` calcola una Fermi Golden Rule armonica con
  somma TI o correlatore TD e accetta accoppiamenti costanti e lineari in
  posizione/momento;
- `vpt2_vibronic_ti` calcola ampiezze FC/HT fra stati SAM VPT2 dei due stati
  elettronici, ma su una lista esplicita di transizioni.

Prima dell'incremento qui sotto mancava il ponte fra questi mattoni. In
particolare, il calcolo SAM corrente è
un’espansione perturbativa vibronica multimodo; non è il metodo di Ito–Kurashige,
che fattorizza il correlatore in un sottoinsieme di modi trattati
anarmonicamente e nel resto armonico, trascurando l’accoppiamento fra i due
insiemi. Non chiamare Golden Rule il fit GVPT2 dei tassi Einstein-A: quello
sviluppo riguarda emissione radiativa e predizione di tassi da dati risolti,
non il tasso nonadiabatico FGR dell’articolo.

### Primo incremento SATI: FGR anarmonica su transizioni esplicite

Implementato come `sam_vpt2_nonradiative_rate` in
`packages/matrix-trinity/src/matrix_trinity/vibronic_rates.py`, documentato in
`docs/SATI_SAM_VPT2.md` ed esportato dall'API TRINITY/SATI. Riusa le ampiezze
SAM per un operatore di accoppiamento elettronico (costante Condon e, se
dichiarati, termini lineari), le energie vibrazionali SAM dei due stati e una
delta energetica Voigt esplicita. Il coupling è espresso in Hartree e non è
interpretato come dipolo elettrico. Popolazioni iniziali, gap elettronico,
larghezze e pesi dei canali sono input espliciti.

Quattro regressioni coprono il limite armonico contro `harmonic_nonradiative_rate`,
confronti anarmonici contro DVR indipendente in una e due dimensioni, e i
controlli di input. La
suite mirata è stata eseguita con successo. La somma usa il quadrato
nonnegativo dell'ampiezza corretta d'ordine due, include quindi ordini
meccanici superiori; le intensità strettamente d'ordine due restano esposte
separatamente. Non è una qualifica molecolare né del metodo ibrido
Ito–Kurashige.

Questa prima API ha una lista di stati finali finita e restituisce il
contributo calcolato con `target_space_complete=false`, senza convertirlo in un
tasso totale certificato. La somma usa il quadrato nonnegativo dell'ampiezza
corretta d'ordine due; non usa in silenzio le intensità perturbative
strettamente troncate, che possono essere negative. Entrambe le convenzioni
sono esposte per rendere visibile la differenza.

### Verifiche numeriche già eseguite e qualifica molecolare successiva

Il limite armonico è stato confrontato con
`harmonic_nonradiative_rate(method="TI")`; un modello a un modo debolmente
anarmonico è stato confrontato con DVR 1D indipendente. È stato aggiunto anche
un confronto DVR 2D con rotazione Duschinsky non nulla e termini cubici e
quartici misti su entrambe le superfici. La finestra di stati è stata estesa
da sei a dieci livelli; il contributo FGR aumenta come deve, mentre uno
spostamento del gap e una variazione della larghezza cambiano il risultato.
Il confronto energetico SAM-DVR sui dieci livelli è entro 3.5 cm^-1 e il tasso
entro il 5% per questo modello sintetico debole.

Prima dell'uso molecolare resta da:

acquisire superfici e accoppiamento elettronico nonadiabatico per un caso
molecolare riproducibile; confrontare il tasso a convergenza rispetto a stati,
gap e larghezza, documentando le norme SAM. Senza copertura della regione
energetica rilevante per la delta broadened, non dichiarare un tasso totale.

Il benchmark H2O/H2O+ attuale qualifica overlap FC anarmonici per ionizzazione,
ma ha operatore costante unitario, nessuna superficie di accoppiamento
nonadiabatico e nessuna delta di conservazione energetica: non è un benchmark
FGR. È utile come regressione di ampiezze, non per qualificare il nuovo tasso.

### Riduzione Ito–Kurashige: baseline semplificata, non target scientifico

Come osserva l'utente, la formulazione dell'articolo è più rozza del modello
SAM disponibile in SATI: trascura la rotazione Duschinsky e tratta
l'anarmonicità modo per modo, senza termini anarmonici fuori diagonale. Il
correlatore `c_A^anh(t) * c_B^harm(t)` va quindi implementato solo se serve
una riduzione di costo, e confrontato come baseline semplificata con il
risultato SAM completo sullo stesso sistema. La priorità scientifica è
conservare Duschinsky e accoppiamenti cubici/quartici nel sottospazio attivo;
la separazione armonica del resto va considerata un'approssimazione con
errore misurato, non la direzione di maggior accuratezza.

Un eventuale benchmark su 4-pyrone richiede prima geometrie, PEC e parametri
di accoppiamento riproducibili nel supporting information.

La selezione basata su Huang–Rhys, frequenze alte e differenze di frequenza è
un ranking di candidati, non un certificato: il paper trova anche un modo con
Huang–Rhys quasi nullo ma quartico e differenza di frequenza importanti. Le
torsioni a bassa frequenza possono invece essere poco influenti anche con
Huang–Rhys alto.
