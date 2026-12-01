# LOCK: procedura generale di costruzione e qualifica

## Obiettivo e arresto

La qualifica riguarda una configurazione dell'Hamiltoniano, un insieme di
osservabili e un intervallo di impiego dichiarati. Prima di iniziare si fissano
accuratezza richiesta, quota ammessa per l'errore numerico, numero massimo di
valutazioni e costo massimo QM. L'esplorazione e il fit accurato hanno obiettivi
distinti. Non si cerca una precisione sub-MHz quando il modello mira a una
previsione esplorativa con un'incertezza fisica molto maggiore.

## Procedura

1. **Congelare gli input.** ORACLE fornisce simmetria e azioni fisiche; SMITH
   costruisce coordinate e metrica; TRINITY/GF forniscono superfici e contrazioni.
   Conservare unità, masse isotopiche, convenzioni, identità dei parametri,
   assegnazioni e hash. Le correzioni ZPE e la stessa informazione QM entrano una
   sola volta. I checkpoint restano legati alla loro configurazione fisica.

2. **Scegliere una rappresentazione stabile prima del fit.** Per torsioni
   periodiche usare Fourier; per coordinate non periodiche usare potenziali
   campionati su un supporto fisico esplicito e DVR. Una rappresentazione
   polinomiale su una base oscillatoria illimitata deve superare il controllo
   preventivo di confinamento. `build_nmode_lam_surface` verifica ora il
   polinomio completo nei modi contratti, comprese le interazioni e il termine
   armonico, a ogni immagine e punto attivo. Un asse con potenza dominante
   dispari o coefficiente dominante negativo viene bloccato. Le direzioni miste
   richiedono un certificato sufficiente mediante disuguaglianza di Young
   normalizzata. Un certificato non ottenuto significa **non certificato**,
   non necessariamente instabile. La soluzione è una rappresentazione fisica
   a supporto finito con dati adeguati, non un termine stabilizzante inventato.
   Il certificato sui punti forniti non certifica automaticamente l'interpolante.

3. **Qualificare sulle osservabili.** Verificare separatamente griglia, dominio,
   base/modali, stati conservati e successivamente il loro ampliamento congiunto,
   mantenendo l'identità degli autostati. Usare `qualify_lam_accuracy` e
   `evaluate_nmode_accuracy`. Le variazioni indipendenti si sommano in valore
   assoluto; non si permette che errori opposti si cancellino. Il confronto
   riguarda splitting, righe, costanti e proprietà richieste. Un errore su
   un'energia elettronica assoluta va propagato alle osservabili prima di
   giudicarne l'importanza; non implica automaticamente nuovi calcoli QM.

4. **Aggiungere la fisica per blocchi coerenti.** `select_nmode_couplings`
   mantiene prerequisiti e termini legati dalla simmetria. Confronta con un
   riferimento completo **stabile** e usa l'effetto sulle frequenze per unità di
   costo. Non sceglie i termini dalla vicinanza all'esperimento. Un riferimento
   instabile impedisce quella qualifica: non autorizza a eliminare il blocco
   problematico e dichiarare convergente la gerarchia restante. Conservare
   l'ultimo modello valido, indicando separatamente l'estensione esclusa.

5. **Raffinare senza perdere la qualifica.** Usare il fit generale con whitening,
   predicates QM e covarianze dichiarate, tracking degli stati e controllo di
   rango, correlazioni e parametri ai limiti. Verificare la base prima e dopo il
   fit. Le perturbazioni per la propagazione d'incertezza devono restare nel
   dominio stabile: a un confine il tool usa ora differenze unilaterali del
   secondo ordine, confrontate a due passi e registrate. Questo è un risultato
   locale, non la validazione di una distribuzione gaussiana attraverso il
   confine né una calibrazione dell'errore QM.

6. **Chiudere con una decisione.** Registrare configurazione adottata, osservabili,
   variazioni numeriche, confronto con i dati e limiti. Distinguere riproduzione
   del dataset fittato da validazione su righe escluse. Se l'obiettivo è raggiunto,
   fermarsi. Se manca una verifica materiale, il risultato resta condizionato
   a quel controllo; non si sostituisce con una precisione globale dichiarata.
   Se il budget è esaurito o una rappresentazione è instabile, fermare quella
   estensione e conservare il modello precedente. Non estendere automaticamente
   l'acquisizione a migliaia di geometrie.

## Budget direttamente utilizzabili dal solver

```python
from matrix_rovib import observable_qualification_policy, qualify_lam_accuracy

# Esempio: splitting dell'ordine di 300 MHz, obiettivo esplorativo dichiarato
# del 25%, un quinto del target riservato alla rappresentazione numerica.
policy = observable_qualification_policy(
    [300.0], purpose="explore", relative_accuracy=0.25,
    numerical_fraction=0.2,
)
# observable_budget_MHz = [15.0]; non è una precisione QM dimostrata.
result = qualify_lam_accuracy(surface, request, policy)

# Per il fit il budget torna alle incertezze sperimentali.
policy = observable_qualification_policy(
    [300.0], purpose="refine", experimental_sigma_MHz=[0.003],
    numerical_fraction=0.2,
)
```

Le scale e le incertezze devono corrispondere alle osservabili della richiesta;
uno splitting vicino a zero richiede anche un obiettivo assoluto. I numeri
dell'esempio sono input, non costanti legate a una molecola. La modalità
esplorativa non viene trasferita implicitamente al fit accurato.

## Costi e componenti già disponibili

`plan_tabulated_refinement` e il driver di acquisizione conservano i dati
esistenti, selezionano piccoli lotti, deduplicano le geometrie e applicano il
budget cumulativo anche ai tentativi falliti. Il driver controlla metodo/base e
limita la durata dei tentativi; non invia job dalla procedura di qualifica.
`fit_lam_model_hierarchy` e i progetti `explore → refine → validate` gestiscono
confronto dei modelli, identità dei dati e promozione delle fasi. Un nuovo nome
di molecola non richiede modifiche agli operatori o ai criteri di stabilità.

Le verifiche locali più severe restano disponibili come diagnostica. Sono
separate dall'adeguatezza scientifica all'uso dichiarato e non devono generare
campagne QM senza una previsione del beneficio sulle osservabili.
