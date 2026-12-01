Correzione a posteriori con tre canali n/sigma/pi
================================================

Parametri espliciti
-------------------

* Delta_n = 6.545663990650025 eV (stima iniziale, congelata).
* Delta_pi = 5.386182130919213 eV (stima iniziale, congelata).
* Delta_sigma = 7.584062209065242 eV (fit ai sei sigma-pi* di quattro molecole).

I pesi n/sigma sono assegnazioni scientifiche dichiarate dei bersagli QUEST,
non un risultato del solo angolo. La nuova API accetta anche pesi frazionari
per configurazione o proiezioni su sottospazi n localizzati identificati dal
chiamante. La diagnostica degli accettori pi* resta automatica.

Disegno di calibrazione e verifica
---------------------------------

Le quattro molecole di calibrazione sigma sono borolo, ciclopropene, diazirina
e piridinio. Tutte le loro transizioni, comprese n-pi* e pi-pi*, vengono escluse
dalle metriche strettamente indipendenti. Restano 15 molecole e 20 stati del
campione precedente; HSiF e un sedicesimo sistema indipendente, scelto per
il suo bersaglio QUEST puro sigma-pi*. Non entra nel fit ne nei fold.

Il campione indipendente di 21 stati ha MAE 0.656294 eV (prima 6.275195 eV).
Il sottoinsieme di 20 stati n/pi ha MAE 0.538180 eV; HSiF ha scarto
+3.018568 eV. Le sei sigma usate per il fit non sono dichiarate indipendenti.
La validazione sigma esclude una molecola intera alla volta: MAE 1.549000 eV,
RMSE 1.774370 eV. Il massimo scarto assoluto in questo controllo e 3.201709 eV.

.. csv-table:: Tutti i risultati; energie e scarti in eV
   :header: "Sistema", "Tipo", "Radice", "QUEST", "Corretto", "Scarto", "Molecola fit sigma", "Accettore automatico"

   "formamide", "npi", 1, 5.644000, 5.336456, -0.307544, "False", "True"
   "glyoxal", "npi", 1, 2.877000, 2.773769, -0.103231, "False", "True"
   "methanimine", "npi", 1, 5.193000, 4.218790, -0.974210, "False", "True"
   "nitrosomethane_1", "npi", 1, 1.952000, 1.314958, -0.637042, "False", "True"
   "pyridine", "npi", 1, 4.959000, 4.537387, -0.421613, "False", "True"
   "pyridine", "ppi", 3, 5.133000, 4.897515, -0.235485, "False", "True"
   "pyrazine", "npi", 1, 4.144000, 3.537684, -0.606316, "False", "True"
   "pyrazine", "ppi", 4, 4.988000, 4.684002, -0.303998, "False", "True"
   "pyrimidine", "npi", 1, 4.451000, 4.028887, -0.422113, "False", "True"
   "pyrimidine", "ppi", 5, 5.365000, 4.889887, -0.475113, "False", "True"
   "furan", "ppi", 2, 6.346000, 6.363042, +0.017042, "False", "True"
   "thiophene", "ppi", 1, 5.622000, 5.116771, -0.505229, "False", "True"
   "cyclopentadiene", "ppi", 1, 5.540000, 5.338484, -0.201516, "False", "True"
   "carbonyl_fluoride", "npi", 1, 7.290000, 6.180981, -1.109019, "False", "True"
   "formylfluoride", "npi", 1, 5.972000, 5.042200, -0.929800, "False", "True"
   "thioformaldehyde_1", "npi", 1, 2.207000, 2.913519, +0.706519, "False", "True"
   "thioformaldehyde_1", "ppi", 4, 6.355000, 5.895928, -0.459072, "False", "True"
   "thioacetone", "npi", 1, 2.530000, 3.476858, +0.946858, "False", "True"
   "thioacetone", "ppi", 3, 5.876000, 5.448483, -0.427517, "False", "True"
   "thioacrolein", "npi", 1, 2.104000, 3.078364, +0.974364, "False", "True"
   "cyclopropene", "spi", 1, 6.671000, 8.012766, +1.341766, "True", "True"
   "cyclopropene", "ppi", 2, 6.729000, 6.071648, -0.657352, "True", "True"
   "borole", "ppi", 1, 2.773000, 2.403574, -0.369426, "True", "False"
   "borole", "spi", 2, 4.545000, 5.751786, +1.206786, "True", "False"
   "borole", "spi", 3, 4.863000, 5.813433, +0.950433, "True", "False"
   "diazirine", "npi", 1, 4.093000, 3.341852, -0.751148, "True", "True"
   "diazirine", "spi", 2, 7.271000, 4.602909, -2.668091, "True", "True"
   "pyridinium", "ppi", 3, 5.170000, 5.063226, -0.106774, "True", "True"
   "pyridinium", "spi", 1, 7.530000, 7.146817, -0.383183, "True", "True"
   "pyridinium", "spi", 2, 7.686000, 7.238289, -0.447711, "True", "True"
   "HSiF", "spi", 1, 3.059000, 6.077568, +3.018568, "False", "True"

Limiti e controlli
------------------

La separazione n/sigma non risolve la dispersione chimica delle vere sigma-pi*.
HSiF, sebbene idoneo secondo la diagnostica pi*, mostra che tale criterio
non costituisce una garanzia di accuratezza. Non si aggiungono ulteriori
shift dipendenti dalla molecola per eliminare gli scarti.

I test sintetici coprono i tre limiti puri, uno stato misto, normalizzazione,
ordine delle radici, input non validi, rotazione/traslazione, proiezione sul
sottospazio n e collasso esatto al modello precedente quando Delta_n=Delta_sigma.
L'API automatica restituisce le stesse energie dell'API con selezione esplicita
per le radici qualificate. I tre bersagli del borolo restano irrisolti dal
filtro automatico, ma sono presenti nei risultati con assegnazione manuale.

La correzione e solo a posteriori per energie verticali: calculator, kernel,
autovettori, ottimizzazioni, gradienti e Hessiani non sono modificati.

Riproduzione
------------

::

    python tools/qualification/qualify_tda_three_channel_correction.py \
        --quest-root /path/to/QUESTDB --output /tmp/new-three-channel

Il file three_channel.json contiene tutti i dati, i fold per molecola e gli hash.
I dati QUEST aggiuntivi sono attribuiti a https://github.com/pfloos/QUESTDB,
licenza CC-BY-SA-4.0. I parametri restano espliciti e richiedono una qualifica
chimica piu ampia prima di un uso predittivo generale.
