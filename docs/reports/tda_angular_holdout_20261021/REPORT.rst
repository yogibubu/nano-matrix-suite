Correzione TDA a posteriori: campione indipendente e accettori pi*
================================================================

Disegno del confronto
---------------------

* 19 molecole nuove, senza sovrapposizione alle otto molecole del campione iniziale.
* 30 transizioni singoletto QUEST: 13 n-pi*, 11 pi-pi*, 6 sigma-pi*.
* I due Delta restano 6.545663990650025 e 5.386182130919213 eV.
* Nessun fit sui nuovi risultati; soglie della diagnostica esplicite, senza fit agli scarti energetici.
* Stati assegnati per carattere di riflessione e parita predefinite, mai per vicinanza energetica.
* Orbitali GFN2 residenti, temperatura elettronica zero, finestra TDA 12 eV.
* La correzione e esclusivamente a posteriori sulle energie verticali.

Risultati
---------

.. csv-table:: Metriche in eV; tutti i bersagli e sottocampione automatico distinti
   :header: "Campione", "N", "MAE originale", "MAE corretta", "RMSE corretta"

   "n -> pi*", 13, 6.825225, 0.683829, 0.743561
   "pi -> pi*", 11, 5.738185, 0.345291, 0.391655
   "sigma -> pi*", 6, 7.584062, 1.195650, 1.736644
   "Tutti i bersagli", 30, 6.578411, 0.662063, 0.948163
   "Qualificati automaticamente", 27, 6.614140, 0.712378, 0.996223

Il criterio automatico qualifica 27/30 bersagli. I tre bersagli del borolo sono
irrisolti: il peso degli accettori con evidenza pi-antilegante a due centri e
insufficiente. Non si eliminano questi casi dalle metriche a selezione manuale.
Il riconoscimento di pi* non misura l'accuratezza energetica: il sottocampione
automatico ha MAE maggiore del campione completo.

.. csv-table:: Risultati completi; parita e ampiezze in holdout.json
   :header: "Sistema", "Tipo", "Radice", "QUEST", "Corretto", "Scarto", "Peso pi-pi", "Peso accettore pi*", "Automatico"

   "formamide", "npi", 1, 5.644000, 5.336456, -0.307544, 0.000000, 1.000000, "True"
   "glyoxal", "npi", 1, 2.877000, 2.773769, -0.103231, 0.000000, 1.000000, "True"
   "methanimine", "npi", 1, 5.193000, 4.218790, -0.974210, 0.000000, 1.000000, "True"
   "nitrosomethane_1", "npi", 1, 1.952000, 1.314958, -0.637042, 0.000000, 0.999853, "True"
   "pyridine", "npi", 1, 4.959000, 4.537387, -0.421613, 0.000000, 1.000000, "True"
   "pyridine", "ppi", 3, 5.133000, 4.896696, -0.236304, 0.999211, 0.998705, "True"
   "pyrazine", "npi", 1, 4.144000, 3.537684, -0.606316, 0.000000, 1.000000, "True"
   "pyrazine", "ppi", 4, 4.988000, 4.680769, -0.307231, 0.996886, 0.995769, "True"
   "pyrimidine", "npi", 1, 4.451000, 4.028887, -0.422113, 0.000000, 1.000000, "True"
   "pyrimidine", "ppi", 5, 5.365000, 4.889230, -0.475770, 0.999368, 0.998849, "True"
   "furan", "ppi", 2, 6.346000, 6.348013, +0.002013, 0.985527, 0.975558, "True"
   "thiophene", "ppi", 1, 5.622000, 5.111479, -0.510521, 0.994904, 0.942796, "True"
   "cyclopentadiene", "ppi", 1, 5.540000, 5.323184, -0.216816, 0.985266, 0.975288, "True"
   "carbonyl_fluoride", "npi", 1, 7.290000, 6.180981, -1.109019, 0.000000, 1.000000, "True"
   "formylfluoride", "npi", 1, 5.972000, 5.042200, -0.929800, 0.000000, 1.000000, "True"
   "thioformaldehyde_1", "npi", 1, 2.207000, 2.913519, +0.706519, 0.000000, 1.000000, "True"
   "thioformaldehyde_1", "ppi", 4, 6.355000, 5.895928, -0.459072, 1.000000, 0.882648, "True"
   "thioacetone", "npi", 1, 2.530000, 3.476858, +0.946858, 0.000000, 0.999790, "True"
   "thioacetone", "ppi", 3, 5.876000, 5.440561, -0.435439, 0.992371, 0.909861, "True"
   "thioacrolein", "npi", 1, 2.104000, 3.078364, +0.974364, 0.000000, 0.999999, "True"
   "cyclopropene", "spi", 1, 6.671000, 6.974368, +0.303368, 0.000000, 0.999999, "True"
   "cyclopropene", "ppi", 2, 6.729000, 6.056288, -0.672712, 0.985208, 0.966677, "True"
   "borole", "ppi", 1, 2.773000, 2.401669, -0.371331, 0.998166, 0.012788, "False"
   "borole", "spi", 2, 4.545000, 4.713388, +0.168388, 0.000000, 0.003698, "False"
   "borole", "spi", 3, 4.863000, 4.775034, -0.087966, 0.000000, 0.003712, "False"
   "diazirine", "npi", 1, 4.093000, 3.341852, -0.751148, 0.000000, 1.000000, "True"
   "diazirine", "spi", 2, 7.271000, 3.564511, -3.706489, 0.000000, 1.000000, "True"
   "pyridinium", "ppi", 3, 5.170000, 5.059012, -0.110988, 0.995941, 0.993955, "True"
   "pyridinium", "spi", 1, 7.530000, 6.108419, -1.421581, 0.000000, 1.000000, "True"
   "pyridinium", "spi", 2, 7.686000, 6.199890, -1.486110, 0.000000, 1.000000, "True"

Verifica del limite sigma
-------------------------

Le sei vere sigma-pi* appartengono a quattro molecole: ciclopropene (una),
borolo (due), diazirina (una), piridinio (due). Il Delta necessario ha media
7.584062 eV e deviazione standard 1.392000 eV, contro il limite 6.545664 eV
stimato inizialmente dai soli n-pi*. Le medie necessarie per i nuovi n-pi*
e pi-pi* sono 6.825225 e 5.738185 eV (descrittive, non nuovi parametri).
La dispersione e lo scarto massimo di -3.706489 eV della diazirina mostrano
che il limite iniziale sigma non e trasferibile uniformemente a questa classe.
Non e stato aggiunto un terzo Delta, ne sostituito tacitamente un parametro.

Il controllo incrociato di assegnazione della diazirina usa xtb4stda soltanto
come oracolo di verifica: APOC associa la radice residente 2 alla radice 2 del
riferimento ottico, overlap 0.980722, continuo e non ambiguo. Il valore ottico
e 6.221351 eV (valore esatto nel file assignment.json). Questo controllo
non trasforma il programma esterno in una dipendenza della correzione.

Diagnostica automatica
----------------------

Il grafo locale usa distanze entro 1.25 volte la somma dei raggi covalenti
residenti. L'autospazio geometrico con autovalori <=0.15 del massimo definisce
il proiettore pi locale. Un orbitale candidato deve avere peso p >=0.05,
frazione p nel proiettore pi >=0.65, frazione antilegante del contributo
interatomico pi >=0.55, intensita antilegante normalizzata al peso p >=0.01.
Uno stato e qualificato quando almeno 0.80 del peso |X|^2 termina in questi
accettori. Le soglie sono dichiarate nel contratto e non ottimizzate sugli
errori delle energie. La geometria e locale; non si richiede un piano molecolare.
Il modello e euristico: orbitali vuoti localizzati e casi multi-centro possono
restare irrisolti anche quando un'assegnazione chimica pi* e appropriata.

Controlli
---------

* Esempi sintetici: pi legante e sigma antilegante rifiutati; pi antilegante
  qualificato; stati misti, ordine delle radici, assenza di stati idonei e
  immutabilita degli array verificati.
* Nessuna radice qualificata per acqua (8 radici), ammoniaca (12) e H2S (23);
  i conti esatti sono nel JSON.
* Tutti i dieci bersagli originali sono qualificati, senza variazione delle energie corrette.
* Rotazioni, traslazioni e cambi di segno degli orbitali verificati; incluso il DMAB non planare.
* Non vengono prodotti gradienti o Hessiani della correzione; nessun collegamento alle ottimizzazioni.

Riproduzione
------------

::

    python tools/qualification/qualify_tda_angular_holdout.py \
        --quest-root /path/to/QUESTDB --output /tmp/new-holdout-directory

``holdout.json`` include parametri, soglie, hash, assegnazioni e tutti i risultati.
``holdout_errors.pdf/png`` mostra tutti e 30 i bersagli, inclusi quelli non qualificati.
Le copie dei dati QUEST sono attribuite a https://github.com/pfloos/QUESTDB,
commit 460482bcc6231dab41fe32188dc43959a7c2bdaa, licenza CC-BY-SA-4.0.
