Analisi dei miglioramenti della correzione TDA a posteriori
==========================================================

Sono stati completati i quattro controlli richiesti. Il risultato non sostiene
l'aggiunta della pendenza del gap o l'uso automatico del criterio n/sigma
provato. La correzione operativa a tre Delta e i suoi parametri espliciti
restano invariati. Nessuna parte entra in ottimizzazioni o derivate.

1. Origine degli scarti e ampliamento del campione
-------------------------------------------------

Il confronto ora comprende 26 molecole e 38 transizioni: 13 n-pi*, 11 pi-pi*,
14 sigma-pi*. Le sigma coprono 11 molecole, contro cinque nel confronto
precedente (sette stati). Sono stati aggiunti CClF, SiCl2, HCCl, CF2, CCl2,
HCF e un ulteriore sigma-pi* del borolo. Stati, geometrie, parita e assegnazioni
sono congelati nel driver; non si selezionano radici per vicinanza alle energie.

La selezione precedente escludeva etichette JSON nspi. La Tabella 2 della
fonte primaria QUESTDB (https://arxiv.org/html/2011.14675v2) identifica come
sigma-pi* le sei nuove molecole elencate sopra. Questa verifica e esplicita:
non si assume che ogni nspi del database sia sigma-pi*. Formaldeide nspi
(carattere non determinato nella tabella) e diazete restano non aggregati.

Le famiglie sigma sono dichiarate prima del confronto: sistemi ciclici
(ciclopropene, borolo, diazirina), catione aromatico (piridinio), carbèni e
sililèni (HSiF e sei nuove molecole). La denominazione sigma nelle fonti puo
includere sorgenti di carattere non legante nei carbèni: il carattere di
legame e la simmetria sigma non sono classificazioni equivalenti.

Correlazioni di Pearson descrittive con lo shift necessario (14 stati):

* gap_ev: +0.299685.
* hole_orbital_energy_ev: -0.584343.
* particle_orbital_energy_ev: -0.503657.
* source_atomic_ipr: -0.163121.
* configuration_participation: -0.002013.

La correlazione con il gap e solo +0.300. L'energia della sorgente mostra
una relazione descrittiva maggiore, ma non e stata promossa a modello o
presentata come causalita. Parte delle correlazioni puo riflettere le famiglie.

2. Correzione lineare del gap: prova e decisione
----------------------------------------------

Il candidato usa Delta_sigma(ia) = a + b [epsilon_a - epsilon_i - 5 eV],
con media |X|^2 dei contributi sigma. Il centro 5 eV e fissato a priori;
cambiarlo modifica soltanto l'intercetta. Delta_n e Delta_pi restano congelati.
La regressione attribuisce uguale peso totale a ciascuna molecola.

.. csv-table:: Errori predittivi sui 14 stati sigma, in eV
   :header: "Validazione", "MAE costante", "MAE lineare", "Massimo costante", "Massimo lineare"

   "Una molecola esclusa", 1.180573, 1.296144, 3.812733, 3.712131
   "Una famiglia esclusa", 1.457158, 1.985375, 3.827020, 4.179668

Il criterio dichiarato richiede miglioramento della MAE in entrambe le
validazioni e nessun aumento dello scarto massimo fra famiglie. Il candidato
fallisce. I coefficienti del fit completo (solo descrittivi) sono
a = 7.468603 eV e b = 0.315595.
La costante rifittata su tutti i dati con pesi molecolari e 6.786032 eV;
non e un parametro predefinito nuovo e non costituisce una verifica indipendente.
Il cambiamento del centro del gap conserva le energie entro 1.78e-15 eV.
Il codice della prova resta nel driver di qualifica; nessuna pendenza e stata
aggiunta all'API operativa.

3. Pesi n/sigma da orbitali localizzati
-------------------------------------

Il nuovo helper diagnostico analyze_tda_source_character riusa la localizzazione
Pipek-Mezey residente. Un candidato n ha almeno 0.80 della popolazione Lowdin
su un atomo; si esaminano anche 0.75 e 0.85 senza scegliere la soglia sugli
errori energetici. Le proiezioni canoniche e i pesi condizionati sono poi
confrontati con le assegnazioni dei bersagli prima di ogni uso automatico.

Su 27 bersagli n/sigma, uno (pirazina) raggiunge il budget di 60 sweep e
viene escluso conservativamente dal confronto di classe. Sui 26 rimanenti,
17 assegnazioni concordano (65.38%) per tutte e tre le soglie. I casi discordi
sono i due bersagli della diazirina, HSiF e i sei nuovi carbèni/sililèni.
Il disaccordo dei carbèni riflette anche la differenza tra una coppia
localizzata non legante e la denominazione sigma dello stato di partenza.

Il confronto energetico con lo stesso profilo fisso e gli stessi 26 stati da:

* assegnazioni dichiarate: MAE 1.043695 eV;
* pesi localizzati: MAE 0.873370 eV.

Questi numeri non risolvono la definizione chimica dei canali e non autorizzano
un classificatore n/sigma universale. I pesi espliciti o un sottospazio n
identificato scientificamente restano il contratto operativo. Il nuovo helper
restituisce diagnostiche, non modifica automaticamente le correzioni.

La densita e preservata entro 2.34e-15. I cambi di segno canonici non cambiano
i pesi nei tre controlli. Dopo rotazione/traslazione le differenze massime
nei pesi sono 5.02e-6 (formammide), zero (ciclopropene) e 3.79e-6 (CF2),
compatibili con la tolleranza iterativa della localizzazione, non con una
asserzione di invarianza esatta del procedimento iterativo.

4. Dati, riproduzione e limiti
-----------------------------

analysis.json contiene tutte le features, i 38 stati, ogni fold molecolare e
di famiglia, la sensibilita della classificazione e gli hash delle sorgenti.
Le geometrie e i nuovi riferimenti QUEST sono copiati nelle sottocartelle.
Attribuzione dati: https://github.com/pfloos/QUESTDB, CC-BY-SA-4.0.

::

    python tools/qualification/analyze_tda_posthoc_models.py \
        --quest-root /path/to/QUESTDB --output /tmp/new-model-analysis

La valutazione per famiglie contiene tre famiglie, una delle quali ha una
sola molecola: non e una stima ad alta precisione statistica. Il database
ampliato copre tutti i record singoletti spi e i sei nspi confermati nella
fonte; ulteriori molecole sigma richiedono nuovi riferimenti indipendenti.
Non sono stati introdotti dipendenze da motori esterni, geometrie ottimizzate,
gradienti, Hessiani o shift specifici per molecola.
