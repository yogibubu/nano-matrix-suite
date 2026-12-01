Confronto TDA-xTB: riferimento GFN2 residente e xtb4stda
======================================================

21 ottobre 2026. Calcoli eseguiti sul calculator originale al commit
``b542ff627``. Il calculator, i kernel produttivi, gli Hessiani, APOC e LINK
non sono stati modificati per questo confronto.

Risultato
---------

Il kernel residente riproduce std2 sul medesimo riferimento orbitale:
su 828 radici positive, distribuite in 16 calcoli, lo scarto massimo rispetto
agli autovalori nativi di std2 e 1.50e-5 eV. Il riferimento GFN2 residente
riproduce inoltre i gap e le energie orbitali dell'eseguibile xTB ufficiale.

La combinazione del riferimento GFN2 con la parametrizzazione letterale
``std2 -xtb`` produce pero eccitazioni molto sottostimate: sette dei dieci
stati bersaglio hanno autovalori negativi. Sul riferimento specifico xtb4stda,
lo stesso kernel produce dieci energie positive e una MAE di 0.332 eV rispetto
ai riferimenti QUEST selezionati.

Questi dati identificano un problema di trasferibilita della combinazione
riferimento-parametrizzazione. Non motivano una riscrittura del calculator,
del solutore TDA o del suo operatore Hessiano. Non isolano, invece, quanto
del miglioramento dipenda separatamente dalla base aumentata, dal diverso
Hamiltoniano orbitale e dalle correzioni dello spazio virtuale di xtb4stda:
questi fattori cambiano insieme nel confronto.

Protocollo
----------

* Otto molecole: etilene, formaldeide, acetaldeide, acetone, acroleina,
  butadiene, 4-aminobenzonitrile e dimetilaminobenzonitrile twisted.
* Dieci transizioni singoletto: quattro locali n-pi*, quattro pi-pi* locali
  e due stati con carattere CT, debole e forte secondo QUEST.
* Geometrie pubblicate QUEST senza ottimizzazione. Per la formaldeide viene
  usata la geometria ground-state ``formaldehyde_1``; per DMAB la struttura
  twisted ``dimethylaminobenzonitrile_2``. La formaldeide eccitata e esclusa.
* Riferimenti indipendenti: TBE/aug-cc-pVTZ di QUEST, tutti marcati safe.
  Il metodo composito specifico di ogni TBE e conservato in ``comparison.json``.
* Ogni geometria viene valutata con il riferimento GFN2 residente a zero K
  e con xtb4stda standard, che usa entrambi i suoi stadi parametrizzati.
  A xtb4stda sono passate coordinate in bohr per evitare la sua conversione
  angstrom/bohr storica, leggermente diversa da quella moderna.
* Ogni wfn.xtb viene dato sia al kernel residente invariato sia a
  ``std2 -xtb -e 12 -vectm 0``. Non vengono introdotti parametri aggiustati.
* Le assegnazioni ai bersagli usano il carattere di riflessione dei settori
  lacuna/elettrone e le parita di transizione nel frame delle geometrie.
  Viene selezionato il primo stato con il carattere dichiarato nel driver;
  non il valore energetico piu vicino al riferimento. Per DMAB il bersaglio
  CT A2 usa le due riflessioni del gruppo C2v.
* APOC controlla poi l'associazione fra i due riferimenti attraverso
  densita di transizione e overlap AO fra basi differenti. Tutti i dieci
  accoppiamenti selezionati coincidono con l'assegnazione APOC e superano
  i suoi controlli di overlap e ambiguita. Gli overlap sono 0.824--0.989.
* I label di simmetria QUEST possono riferirsi a una diversa convenzione
  degli assi. I criteri cartesiani effettivamente applicati sono dichiarati
  nel driver e nel JSON; non vengono equiparati automaticamente ai label.
* Tutti i programmi sono eseguiti a un thread. I tempi grezzi sono conservati,
  ma non sono usati per un'affermazione di speedup: il riferimento residente
  restituisce anche radici oltre la finestra dello spettro stampato esterno.

Energie e carattere degli stati
------------------------------

Tutte le energie sono in eV. Le due colonne sTDA usano lo stesso kernel;
cambia il riferimento orbitale. I valori negativi sono mantenuti visibili
come instabilita del modello eccitato, non interpretati come assorbimenti.

.. list-table:: Dieci transizioni selezionate
   :header-rows: 1
   :widths: 28 16 14 14 14 14

   * - Sistema
     - Carattere
     - QUEST TBE
     - sTDA/GFN2
     - sTDA/xtb4stda
     - Overlap APOC
   * - Etilene
     - pi-pi*
     - 7.897
     - 2.778
     - 8.147
     - 0.943
   * - Formaldeide
     - n-pi*
     - 3.966
     - -2.781
     - 4.299
     - 0.971
   * - Acetaldeide
     - n-pi*
     - 4.304
     - -2.280
     - 4.453
     - 0.967
   * - Acetone
     - n-pi*
     - 4.468
     - -1.970
     - 4.529
     - 0.959
   * - Acroleina
     - n-pi*
     - 3.723
     - -2.691
     - 3.826
     - 0.964
   * - Acroleina
     - pi-pi*
     - 6.671
     - 0.551
     - 5.997
     - 0.946
   * - Butadiene
     - pi-pi*
     - 6.222
     - 1.025
     - 5.924
     - 0.961
   * - 4-aminobenzonitrile
     - pi-pi* locale
     - 4.448
     - -0.661
     - 4.304
     - 0.965
   * - 4-aminobenzonitrile
     - CT debole
     - 5.092
     - -0.047
     - 4.703
     - 0.824
   * - DMAB twisted
     - CT forte
     - 4.117
     - -1.970
     - 3.200
     - 0.989

Su xtb4stda, le MAE delle tre famiglie sono 0.161 eV per n-pi*,
0.342 eV per pi-pi* locali e 0.653 eV per CT. Sono statistiche di questo
piccolo campione, non stime generali dell'accuratezza del metodo.

Su GFN2, tutti i quattro bersagli n-pi* e i due CT hanno autovalori negativi,
oltre al primo stato locale dell'aminobenzonitrile. Sui tre bersagli rimasti
positivi, la MAE e 5.479 eV. Lo scarto assoluto medio formale su tutti i dieci
bersagli e 5.895 eV; includendo stati instabili, non va presentato come una
MAE di dieci assorbimenti fisicamente validi.

Controlli per interpretare il risultato
--------------------------------------

1. Ground-state residente contro xTB ufficiale 6.7.1: differenza massima
   del gap 1.29e-4 eV, delle energie orbitali 1.65e-4 eV, dell'energia totale
   2.15e-8 Eh. Questi residui non spiegano scarti ottici di 5--7 eV.
2. Parita dello stesso kernel: i 16 confronti coprono 828 radici positive.
   Scarto massimo dagli autovalori nativi std2: 1.50e-5 eV. Rispetto alla
   tabella arrotondata a 0.0001 eV lo scarto massimo e 6.21e-5 eV.
   Due confronti DMAB superano di poco il criterio stampato originario
   6e-5 eV; i loro booleani di fallimento restano nel JSON. La separazione
   tra residuo nativo e arrotondamento evita di nascondere questi fallimenti.
3. std2 ricerca radici nell'intervallo positivo: nel sorgente ``stda.f``
   il solutore SSYEVR usa ``vl=0`` e ``vu=thr``. Le radici negative del
   modello GFN2 non compaiono nella tabella esterna. Il driver registra
   la corrispondenza esplicita tra indici stampati e indici residenti.
4. Per la formaldeide e stata ricostruita anche la matrice selezionata nel
   percorso Python, separato dall'assemblaggio nativo, e diagonalizzata con
   NumPy: la radice negativa -2.780683 eV e confermata, con residuo massimo
   dell'intero spettro di 3.33e-14 eV. Questo controllo riguarda l'energia,
   non costituisce una nuova validazione dei gradienti o degli Hessiani.
5. Le distanze fra i centroidi elettrone-lacuna dei bersagli DMAB sono
   2.565 e 2.592 angstrom sui due riferimenti. Insieme all'overlap 0.989
   e alle parita, sostengono l'identita dello stato CT confrontato.

Conseguenze per gli sviluppi
---------------------------

Il miglioramento da studiare riguarda il modello ottico sul riferimento
GFN2. Usare letteralmente i parametri Grimme ottimizzati con xtb4stda su
orbitali GFN2 non e sostenuto da questo campione. Una correzione universale
del gap non puo essere dedotta e validata dagli stessi dieci punti.

Il calculator originale e i suoi strumenti analitici restano la base di
sviluppo. La correttezza delle derivate di un modello e una proprieta
distinta dall'accuratezza delle sue energie rispetto alla chimica reale.
Questo confronto non riesamina ne sostituisce gli Hessiani esistenti.

Per gli spettri, il riferimento xtb4stda e gia importabile dal nostro
kernel tramite ``read_wfn_xtb``. Gli ulteriori modelli std2 sTD/XsTD e RSH
restano accessibili attraverso il backend esterno LINK. In questa campagna
non sono stati confrontati XsTDA, RSH, stati tripletto, spin-flip, proprieta
nonlineari, solvente o geometrie eccitate; non vengono assegnati loro
gli errori misurati qui.

Un eventuale profilo ottico specifico GFN2 deve avere un'identita distinta,
un campione indipendente di verifica e derivate coerenti con ogni dipendenza
introdotta. Questa campagna non modifica parametri e non introduce tale
profilo. Il suo primo risultato operativo e evitare di equiparare la
parita implementativa con la trasferibilita della parametrizzazione.

Riproducibilita e fonti
----------------------

Verifica successiva della parametrizzazione Grimme
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Il controllo dei sorgenti conferma, per il singoletto closed-shell
``std2 -xtb``, ax=0.50, alpha_K=2, beta_J=4, soglia PT2=1e-4 Eh e
lo shift diagonale K-dipendente con massimo 0.50 eV, larghezza 0.10 eV
ed esponente 4. Il nostro kernel contiene questi termini. Tutti i 94
valori della tabella delle durezze coincidono esattamente con ``setrep``.
I diversi ax=0.36 e beta=3 appartengono al profilo spin-flip.

Il riferimento xtb4stda aggiunge inoltre ai virtuali uno shift uniforme
di 3.10 eV: ``.param_stda2.xtb`` definisce ``lshift=3.1000`` e la routine
``shifteps`` lo somma alle energie degli orbitali non occupati. La chiamata
in ``xtb.f`` precede la conversione da eV a hartree. Tutti gli otto output
di questa campagna riportano ``lshift(virt): 3.1000``; l'hash del file dei
parametri coincide con quello registrato nel manifest del confronto.
Lo shift e gia presente nei wfn.xtb di xtb4stda utilizzati qui.

Il ramo GFN2 usa invece le energie orbitali GFN2 originali. La parita del
kernel non rende identica questa preparazione del riferimento. Lo shift
3.10 eV e parte del modello xtb4stda insieme al suo Hamiltoniano e alla base
aumentata: non puo essere attribuita automaticamente a quel solo numero
l'intera differenza misurata, ne va aggiunto nuovamente ai risultati xtb4stda.
Gli eventuali Delta applicati a posteriori ai risultati GFN2 sono una
correzione distinta, da dichiarare e qualificare come tale.

Dettagli del controllo: ``grimme_parameter_audit.json``. Sorgenti:
https://github.com/grimme-lab/xtb4stda/blob/238db6c7df81d5a2ed829f4f682f00aaa87e137d/src/shifteps.f
e https://github.com/grimme-lab/xtb4stda/blob/238db6c7df81d5a2ed829f4f682f00aaa87e137d/.param_stda2.xtb.

Driver: ``tools/qualification/compare_tda_orbital_references.py``.
Il driver rifiuta una directory di output gia esistente. Esempio dal root
del repository, dopo aver clonato le due sorgenti indicate sotto::

    python tools/qualification/compare_tda_orbital_references.py \
      --quest-root /tmp/matrix-tda-questdb-20261021 \
      --xtb4stda-home /tmp/matrix-tda-xtb4stda-20261021 \
      --output-dir /absolute/path/new-comparison

QUESTDB e fissato a ``460482bcc6231dab41fe32188dc43959a7c2bdaa``;
xtb4stda a ``238db6c7df81d5a2ed829f4f682f00aaa87e137d``.
xtb4stda e stato compilato in una directory temporanea con GNU Fortran
16.2 e OpenBLAS, tramite Meson, ``-fallow-argument-mismatch``,
``la_backend=custom``, ``custom_libraries=openblas``, ``static=false`` e
``buildtype=release``. Non e stato installato nel calculator.

``comparison.json`` contiene hash di geometrie, wfn.xtb, parametri,
eseguibili, estensione nativa e driver; gli autovettori, i descrittori
e i risultati APOC sono conservati insieme agli output esterni.
``summary.json`` contiene la tabella e le statistiche aggregate.
``negative_root_cross_check.json`` documenta il controllo matriciale.
``comparison.png`` e ``comparison.pdf`` visualizzano i dieci bersagli.
Le copie delle geometrie e dei dati QUEST mantengono attribuzione
QUESTDB e licenza CC-BY-SA-4.0.

* QUESTDB: https://github.com/pfloos/QUESTDB e
  https://doi.org/10.1021/acs.jctc.5c00975.
* xtb4stda: https://github.com/grimme-lab/xtb4stda e
  Grimme e Bannwarth, https://doi.org/10.1063/1.4959605.
* std2: https://github.com/Theoretical-Chemistry-Group-UCLouvain/std2 e
  Beaujean et al., https://doi.org/10.1063/5.0349975.
