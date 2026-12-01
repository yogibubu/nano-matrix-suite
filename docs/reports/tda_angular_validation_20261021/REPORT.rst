Validazione della correzione angolare TDA: 21 ottobre 2026
========================================================

Sono stati ricalcolati ground-state GFN2 e spettri TDA delle otto molecole
del confronto precedente, alle medesime geometrie QUEST e con finestra di 12 eV.
Le dieci radici selezionate conservano le assegnazioni originali; non e stato
eseguito un nuovo matching basato sulle energie corrette.

Parametri e interpretazione
--------------------------

* Delta sigma -> pi*: 6.545663990650 eV.
* Delta pi -> pi*: 5.386182130919 eV.
* Nessun nuovo fit: il primo valore e la precedente media dei quattro n -> pi*,
  qui usata come limite sigma -> pi*. Il secondo e la media dei quattro pi -> pi*.
* Gli otto stati di valenza appartengono al campione di stima dei parametri.
  I due CT non erano inclusi nella stima. Questo non e un benchmark indipendente
  della trasferibilita del modello, ne una calibrazione generale delle eccitazioni sigma.

Risultati con pairing same_atom
------------------------------

.. csv-table:: Energie e scarti rispetto a QUEST, in eV
   :header: "Sistema", "Famiglia", "Radice", "QUEST", "TDA originale", "Peso pi-pi", "TDA corretto", "Scarto"

   "ethylene", "ppi", 3, 7.897000, 2.778425, 1.000000000, 8.164607, +0.267607
   "formaldehyde", "npi", 1, 3.966000, -2.780683, 0.000000000, 3.764981, -0.201019
   "acetaldehyde", "npi", 1, 4.304000, -2.279619, 0.000000000, 4.266045, -0.037955
   "acetone", "npi", 1, 4.468000, -1.969968, 0.000000000, 4.575696, +0.107696
   "acrolein", "npi", 1, 3.723000, -2.691385, 0.000000000, 3.854279, +0.131279
   "acrolein", "ppi", 4, 6.671000, 0.551175, 0.993917677, 5.944409, -0.726591
   "butadiene", "ppi", 5, 6.222000, 1.024655, 0.992501196, 6.419531, +0.197531
   "aminobenzonitrile", "ppi", 1, 4.448000, -0.660983, 0.998564896, 4.726863, +0.278863
   "aminobenzonitrile", "CT", 3, 5.092000, -0.047116, 0.997474142, 5.341995, +0.249995
   "dmab_twisted", "CT", 1, 4.117000, -1.969604, 0.000000000, 4.576060, +0.459060

Tutte le dieci energie corrette sono positive. Nessuna configurazione pesata
dei dieci stati ha un descrittore irrisolto. Le etichette npi/ppi sono quelle
del benchmark preesistente e non entrano nel calcolo dei pesi angolari.

.. csv-table:: Metriche sui dieci stati
   :header: "Modello", "MAE (eV)", "RMSE (eV)", "Massimo scarto assoluto (eV)"

   "GFN2-TDA originale", 5.895310, 5.930236, 6.746683
   "GFN2-TDA corretto same_atom", 0.265760, 0.325614, 0.726591
   "GFN2-TDA corretto all_atoms", 0.266561, 0.326254, 0.726827
   "xtb4stda-TDA confronto precedente", 0.331728, 0.420205, 0.916774

Il riferimento xtb4stda-TDA e ripreso dal confronto precedente; in questa
esecuzione non sono stati rilanciati programmi esterni. Per i quattro npi,
quattro ppi e due CT, le MAE same_atom sono rispettivamente 0.119487,
0.367648 e 0.354527 eV. Il maggiore scarto resta acrolein ppi (-0.726591 eV).

Controlli numerici
------------------

* Spettri originali ricalcolati: differenza massima rispetto ai file salvati 0 eV.
* Selezione occupato/virtuale identica; coefficienti MO, ampiezze ed energie
  originali non modificati dalla correzione.
* Hash del calculator e del modulo nativo identici a quelli del confronto precedente.
* Contrazione indipendente dei tensori e identita energia corretta-originale:
  errore massimo 8.89e-16 eV.
* Test sintetici di limiti parallelo/ortogonale, miscela 0.36/0.64, segno
  degli orbitali, rotazione/traslazione e ordine richiesto delle radici superati.
* Ricalcolo completo SCF/TDA dopo rotazione rigida e traslazione per formaldehyde
  e dmab_twisted: differenza massima di energia corretta 3.71e-14 eV;
  differenza massima del peso angolare 4.98e-17.
* Sia same_atom sia all_atoms superano i controlli. Il default same_atom
  resta invariato; la MAE all_atoms e 0.266561 eV.

Riproduzione e dati
-------------------

Eseguire dalla radice del repository, scegliendo una directory di output nuova::

    python tools/qualification/validate_tda_angular_correction.py \
        --output /tmp/tda-angular-validation-new

``validation.json`` contiene risultati completi, parametri, hash, controlli e diagnostiche.
Il calcolo usa soltanto il backend residente e NumPy. Le geometrie e i riferimenti
QUEST provengono dal confronto precedente e mantengono la relativa attribuzione
QUESTDB (https://github.com/pfloos/QUESTDB), CC-BY-SA-4.0.

Questa validazione riguarda energie verticali. Non valida derivate della correzione.
