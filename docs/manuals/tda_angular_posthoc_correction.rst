Correzione angolare a posteriori delle energie TDA
================================================

``matrix_gfn2.correct_tda_vertical_energies`` applica una correzione opzionale
alle energie verticali closed-shell, dopo il normale calcolo residente TDA.
Il modello e identificato come ``TDA-LOCAL-P-ANGULAR-POSTHOC.v1``.
I due parametri energetici devono essere forniti esplicitamente:
``sigma_to_pi_star_ev`` e ``pi_to_pi_star_ev``. Non sono valori Grimme
incorporati nel codice e non e prevista una calibrazione automatica.

Formula
-------

Per ogni configurazione occupato-virtuale ``i -> a`` si costruisce un indice
angolare ``c_ia`` compreso fra zero e uno. La correzione dello stato k e::

    c_k = sum_ia |X_ia(k)|^2 c_ia
    delta_k = (1 - c_k) delta_sigma_pi_star + c_k delta_pi_pi_star
    omega_corrected(k) = omega_original(k) + delta_k

I Delta sono espressi in eV; le energie originali e corrette restituite sono
in hartree. Si usano le ampiezze e la base canonica delle configurazioni del
calcolo TDA originale. Gli eventuali pesi esclusi per insufficiente supporto
angolare sono trattati come descritto sotto.

Descrittore locale
-----------------

Il descrittore usa le componenti px, py e pz dei coefficienti molecolari,
identificate dai metadati della base. Il settore p e ortogonalizzato
simmetricamente con la propria matrice di overlap. Per ogni orbitale i,
atomo A e shell radiale p si ottiene un vettore tridimensionale v.
Si costruisce quindi il tensore positivo::

    P_i(A) = sum_radial_shells v_i(A) v_i(A).T
    q_i(A) = trace(P_i(A))

La traccia e un peso del descrittore p, non una carica atomica ne una
probabilita dell'intero orbitale. Questo evita di interpretare come
popolazioni complete le componenti p separate dai settori s e d.
La base deve contenere triplette radiali px/py/pz complete e la mappa
sferica-cartesiana deve preservare le singole funzioni p a meno di segni
e permutazioni, come nei formati residenti supportati.

Con ``pairing="same_atom"``, il comportamento predefinito e::

    c_ia = sum_A trace(P_i(A) P_a(A)) / sum_A q_i(A) q_a(A)

Per tensori di rango uno il termine locale e il quadrato del prodotto
scalare delle direzioni normalizzate. Direzioni parallele danno il limite
pi -> pi*, direzioni ortogonali il limite sigma -> pi*. Se piu centri o
shell contribuiscono, si ottiene la media pesata dei prodotti scalari
quadrati locali, senza scegliere un asse principale mediante una soglia.

La costruzione non richiede un piano molecolare. I tensori ruotano insieme
ai coefficienti p; tracce e contrazioni sono invarianti rispetto a una
rotazione rigida del sistema. Il prodotto esterno elimina l'ambiguita del
segno degli orbitali e non usa un dipolo permanente dipendente dall'origine.
L'indice e un descrittore empirico di orientazione, non una probabilita
osservabile universale di carattere sigma o pi.

Con ``pairing="all_atoms"`` si confrontano invece tutte le coppie di centri::

    c_ia = trace((sum_A P_i(A)) (sum_B P_a(B)))
           / ((sum_A q_i(A)) (sum_B q_a(B)))

Questa scelta esplicita permette il confronto di regioni spazialmente
separate. Su strutture non planari puo dare pesi diversi da ``same_atom``:
e una diversa convenzione del descrittore, non un fallback automatico.

Uso
---

Il seguente esempio prende i due parametri dal chiamante e corregge la
prima radice del risultato originale::

    from matrix_gfn2 import (
        TDAAngularCorrectionParameters,
        correct_tda_vertical_energies,
        grimme_xtb_stda,
    )

    def corrected_first_vertical_state(orbital_state, delta_sigma_ev, delta_pi_ev):
        raw = grimme_xtb_stda(orbital_state, roots=5)
        parameters = TDAAngularCorrectionParameters(
            sigma_to_pi_star_ev=delta_sigma_ev,
            pi_to_pi_star_ev=delta_pi_ev,
            pairing="same_atom",
        )
        return correct_tda_vertical_energies(
            orbital_state, raw, parameters=parameters, state_indices=(0,),
        )

``state_indices`` usa indici da zero e conserva l'ordine richiesto. Se
omesso, vengono considerate tutte le radici restituite dal calcolo TDA.
La funzione non riordina gli stati secondo le energie corrette.

``TDAAngularEnergyCorrection`` conserva copie immutabili di energie originali,
energie corrette, correzioni in eV, indici degli stati, pesi pi-pi per stato
e configurazione, maschera di risoluzione dei descrittori, relativi
denominatori e frazioni di ampiezza irrisolte. Conserva inoltre i parametri
e l'identita del modello ground-state. Il chiamante deve fornire stato
orbitale e risultato TDA appartenenti allo stesso calcolo e alla stessa
geometria: il confronto dei soli identificatori di modello non certifica
questa corrispondenza.

``local_p_orbital_orientations`` espone separatamente i tensori per
ispezionare l'origine della correzione.

Configurazioni senza orientazione risolta
----------------------------------------

Un orbitale puramente s non fornisce una direzione p. Anche orbitali con
supporti atomici separati possono non avere un denominatore utilizzabile
nella convenzione ``same_atom``. Una configurazione e risolta solo quando
il denominatore supera ``minimum_p_pair_weight`` (default 1e-12).

La probabilita totale delle configurazioni irrisolte viene misurata per
ogni radice richiesta. Se supera ``maximum_unresolved_state_weight``
(default 1e-8), la funzione solleva un errore. Non viene attribuita
automaticamente una correzione sigma alle configurazioni prive di
descrittore. Entro quella tolleranza, le code escluse sono riportate e
i pesi risolti sono rinormalizzati; una radice interamente irrisolta
e sempre rifiutata.

Nell'array ``configuration_pi_pi_weights`` gli elementi con maschera
``configuration_resolved=False`` contengono placeholder zero, che vanno
interpretati insieme alla maschera. Le ampiezze TDA devono avere norma uno;
vengono assorbiti solo piccoli errori numerici di normalizzazione.

Ambito scientifico
-----------------

La correzione riguarda due limiti con particella pi*. La funzione misura
l'orientazione p, ma non identifica automaticamente il carattere antilegante
pi* dell'orbitale di arrivo: la scelta degli stati applicabili resta parte
del protocollo scientifico. Stati spin-flip o risultati RPA richiedono
contratti diversi e non vengono trattati da questa API closed-shell.

I pesi dipendono dai singoli orbitali della base canonica e dalle ampiezze
al quadrato. Non si rivendica invarianza rispetto a rotazioni arbitrarie
tra orbitali degeneri o a rotazioni di una sottobase di stati degeneri.
Le associazioni delle radici tra geometrie restano di competenza di APOC.

Il risultato e separato dal normale risultato TDA: calculator ground-state,
orbitali, kernel, selezione, autovettori e proprieta del calcolo originale
conservano il proprio significato. La nuova API restituisce soltanto energie
verticali e diagnostiche. Gradiente e Hessiano originali non sono presentati
come derivate delle energie corrette quando il peso cambia con la geometria.

L'implementazione non aggiunge dipendenze esterne e non sostituisce il
riferimento xtb4stda con un modello equivalente. I due Delta e la convenzione
angolare richiedono una qualifica chimica indipendente. Il ricalcolo delle
otto molecole e dieci transizioni del confronto precedente, con i Delta
stimati su quel campione, e documentato in
``docs/reports/tda_angular_validation_20261021/REPORT.rst``. I controlli
numerici sono superati; le verifiche indipendenti successive sono descritte sotto.

Selezione automatica degli accettori pi*
---------------------------------------

``correct_pi_star_vertical_energies`` aggiunge un filtro opzionale alla
stessa correzione a posteriori. Non cambia il kernel, gli autovettori o il
calcolo delle derivate. Restituisce ``TDAPiStarVerticalCorrection`` con:

* ``diagnostics``: descrittori degli orbitali virtuali e pesi degli accettori
  pi* per tutte le radici richieste;
* ``correction``: il normale risultato angolare per le sole radici idonee,
  oppure ``None`` se nessuna radice supera il criterio.

Esempio::

    from matrix_gfn2 import (
        TDAPiStarPolicy,
        correct_pi_star_vertical_energies,
    )

    selected = correct_pi_star_vertical_energies(
        orbital_state, raw, parameters=parameters,
        policy=TDAPiStarPolicy(minimum_state_acceptor_weight=0.80),
    )
    if selected.correction is not None:
        energies = selected.correction.corrected_excitation_energies_hartree
        roots = selected.correction.state_indices

``assess_tda_pi_star_acceptors`` espone la sola diagnostica. La normale
validazione del supporto p della correzione angolare continua ad applicarsi.
La funzione originaria ``correct_tda_vertical_energies`` rimane disponibile
per stati selezionati esplicitamente dal chiamante; non applica questo filtro.

Il grafo geometrico usa i raggi covalenti gia residenti, senza dipendenze
esterne. Per ogni atomo A si costruisce la matrice di Gram G_A delle direzioni
dei legami. Il proiettore Q_A comprende gli autovettori con autovalori minori
o uguali a 0.15 del massimo. Un sito terminale o lineare puo quindi avere
un sottospazio pi bidimensionale; un sito tetraedrico regolare non ha un
sottospazio pi. Si usa la geometria locale, anche su molecole non planari.

Oltre alla frazione del descrittore p proiettata in Q_A, si misura la
popolazione di overlap pi interatomica con segno, usando i coefficienti
cartesiani non ortogonalizzati, proiettati nelle direzioni pi, e il blocco
S_AB della metrica originale. I contributi negativi sono evidenza di
carattere antilegante. Segni globali degli orbitali e rotazioni rigide non
cambiano queste contrazioni.

``TDAPiStarPolicy`` espone tutte le soglie, fissate senza adattamento agli
scarti energetici del nuovo campione:

* distanza di legame <=1.25 volte la somma dei raggi covalenti;
* rapporto geometrico degli autovalori <=0.15;
* peso del descrittore p >=0.05;
* frazione pi >=0.65;
* quota antilegante della somma dei valori assoluti di overlap pi >=0.55;
* intensita antilegante normalizzata al peso p >=0.01;
* peso di stato |X|^2 su accettori qualificati >=0.80.

I pesi del descrittore non sono popolazioni complete degli orbitali. Il
criterio e euristico e conservativo: uno stato escluso e non risolto dal
protocollo, non dimostrato privo di carattere pi*. In particolare, gli orbitali
vuoti localizzati possono mancare dell'evidenza antilegante a due centri.
Il filtro non e una stima dell'errore energetico della correzione.

Campione indipendente e limite sigma
-----------------------------------

``docs/reports/tda_angular_holdout_20261021/REPORT.rst`` documenta 19 nuove
molecole e 30 transizioni QUEST, senza sovrapposizione al campione iniziale.
Con i due Delta congelati, la MAE e 0.662063 eV (0.345291 per pi-pi*,
0.683829 per n-pi*, 1.195650 per sei vere sigma-pi*). La MAE originale era
6.578411 eV. La diagnostica qualifica 27/30 stati; la MAE su questo
sottocampione e 0.712378 eV, contro 6.614140 eV prima della correzione.
I tre stati del borolo rimangono irrisolti e sono comunque riportati nelle
metriche del campione completo.

Le vere sigma-pi* richiederebbero uno shift medio di 7.584062 eV con
deviazione standard di 1.392000 eV. Il parametro iniziale derivato dagli
n-pi* non e quindi trasferibile uniformemente alle transizioni sigma-pi*.
La diazirina presenta uno scarto di -3.706489 eV; il controllo APOC incrociato
con xtb4stda conferma una corrispondenza di radice non ambigua (overlap 0.980722).
Questi risultati non sono stati usati per cambiare i Delta o aggiungere classi.
La correzione rimane esclusivamente verticale e a posteriori.

Tre canali distinti: n, sigma e pi
--------------------------------

Il modello aggiornato ``TDA-LOCAL-P-THREE-CHANNEL-POSTHOC.v1`` distingue
esplicitamente n -> pi*, sigma -> pi* e pi -> pi*. La precedente API a due
canali resta disponibile per riprodurre il confronto iniziale.

Per configurazione, c_ia e il peso angolare pi-pi, mentre r_ia e la quota n
condizionata alla parte non-pi. Si definiscono::

    w_n(ia)     = (1 - c_ia) r_ia
    w_sigma(ia) = (1 - c_ia) (1 - r_ia)
    w_pi(ia)    = c_ia
    delta_k = sum_ia |X_ia(k)|^2 [w_n Delta_n + w_sigma Delta_sigma + w_pi Delta_pi]

I tre pesi sono normalizzati. Le code angolari irrisolte sono trattate come
nella correzione originaria. I tre Delta sono parametri obbligatori, non
costanti nascoste nel calculator.

``correct_tda_three_channel_vertical_energies`` richiede
``TDAThreeChannelCorrectionParameters`` e ``non_pi_n_weights``. Quest'ultimo
puo essere uno scalare, un vettore per configurazione, oppure una matrice con
la stessa forma delle ampiezze TDA complete. I valori sono in [0,1]. Una
configurazione non-pi con r=1 riceve Delta_n; con r=0 riceve Delta_sigma.
Il risultato separato contiene i tre pesi di stato, i parametri, le energie
e le diagnostiche angolari originali.

La distinzione n/sigma NON viene dedotta dal solo prodotto angolare. Deve
essere fornita come assegnazione scientifica o ottenuta da un sottospazio n
localizzato identificato separatamente. ``nonbonding_source_weights`` calcola
la proiezione eta_i = sum_l |L_l.T S C_i|^2 su colonne L_l occupate e
S-ortonormali dichiarate non leganti. Non identifica automaticamente tali
colonne. Senza argomenti di configurazione restituisce eta per ogni MO;
fornendo ``occupied_orbitals`` e ``configuration_pi_pi_weights`` restituisce
r_ia = clip(eta_i/(1-c_ia),0,1), con zero per configurazioni interamente pi.
Anche questa partizione resta empirica. Il filtro pi* automatico e disponibile
nella funzione ``correct_pi_star_three_channel_vertical_energies``.

Esempio con assegnazione n del bersaglio dichiarata::

    from matrix_gfn2 import (
        TDAThreeChannelCorrectionParameters,
        correct_pi_star_three_channel_vertical_energies,
    )

    parameters = TDAThreeChannelCorrectionParameters(
        n_to_pi_star_ev=6.545663990650025,
        sigma_to_pi_star_ev=7.584062209065242,
        pi_to_pi_star_ev=5.386182130919213,
    )
    selected = correct_pi_star_three_channel_vertical_energies(
        orbital_state, raw, parameters=parameters,
        non_pi_n_weights=1.0, state_indices=(0,),
    )

Lo scalare 1.0 e corretto solo quando la parte non-pi del bersaglio e stata
assegnata a n. Non costituisce un default per uno spettro intero. Per stati
misti si devono fornire i pesi delle configurazioni appropriati.

La verifica a tre canali e in
``docs/reports/tda_three_channel_20261021/three_channel.json``. Delta_n e
Delta_pi restano congelati alle stime iniziali. Delta_sigma e stimato dalle
sei vere sigma-pi* di quattro molecole; queste molecole non vengono contate
nel campione indipendente. Il campione strettamente indipendente ha 16
molecole e 21 stati, MAE 0.656294 eV contro 6.275195 eV non corretti.
La verifica sigma che esclude una molecola intera alla volta ha MAE
1.549000 eV. L'ulteriore bersaglio sigma HSiF, mai usato nel fit, ha scarto
+3.018568 eV. Il nuovo parametro separa i canali, ma non rende universale la
correzione sigma. Il riconoscimento degli accettori pi* non garantisce
accuratezza energetica. Nessuna di queste API entra nelle ottimizzazioni o
restituisce derivate della correzione.

Analisi estesa del gap e della localizzazione
-------------------------------------------

Il rapporto ``docs/reports/tda_posthoc_model_analysis_20261021/REPORT.rst``
documenta i quattro controlli successivi su 26 molecole e 38 transizioni,
comprese 14 sigma-pi* di 11 molecole. Sei record nspi sono stati confermati
come sigma-pi* nella fonte primaria QUEST; non si generalizza questa
interpretazione a tutti i record nspi. Sono inoltre inclusi tutti i record
singoletto spi del campione, compreso un ulteriore stato del borolo.

Il candidato Delta_sigma(ia)=a+b[(epsilon_a-epsilon_i)-5 eV] resta nel driver
di qualifica e NON e aggiunto all'API operativa: la MAE peggiora da 1.180573
a 1.296144 eV escludendo una molecola e da 1.457158 a 1.985375 eV escludendo
una famiglia chimica. Entrambi i fit usano pesi uguali per molecola e
parametri stimati soltanto sui fold di training. La correlazione descrittiva
tra gap e shift necessario e 0.300, insufficiente a giustificare la pendenza.

``analyze_tda_source_character`` e un helper diagnostico opzionale che riusa
la localizzazione Pipek-Mezey residente con popolazioni Lowdin. Richiede una
base MO completa, occupazioni intere e un riferimento closed-shell. Restituisce
pesi canonici, orbitali occupati localizzati, popolazioni atomiche, candidati
non leganti, errore della densita e stato del budget iterativo. Gli array sono
copie non modificabili; il calculator non cambia.

La soglia predefinita identifica candidati n con popolazione monoatomica
>=0.80; i controlli usano anche 0.75 e 0.85. Il criterio concorda con 17/26
assegnazioni n/sigma valutabili (65.38%) a tutte le soglie; la pirazina raggiunge
il budget di 60 sweep ed e esclusa conservativamente. Il confronto include
sigma non leganti di carbèni/sililèni: simmetria sigma e carattere non legante
non sono categorie opposte. Per questo la diagnostica non viene usata come
assegnazione automatica delle correzioni. Il contratto resta un peso esplicito
o un sottospazio n identificato scientificamente.

Il modello a tre Delta resta invariato. Le prove non giustificano nuovi
parametri predefiniti o una correzione per ciascuna molecola. Tutti i risultati
rimangono a posteriori sulle sole energie verticali.
