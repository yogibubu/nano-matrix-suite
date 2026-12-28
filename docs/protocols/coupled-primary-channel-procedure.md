# Procedura condivisa per nuclei SCTST e primari accoppiati

## Obiettivo e stato

Una stessa procedura decide tra un nucleo SCTST certificato e la propagazione
accoppiata dei primari. Non contiene condizioni sul nome della molecola. Nuovi
sistemi richiedono dati molecolari e asintoti qualificati, non nuovi algoritmi
oppure modifiche delle tolleranze per ottenere il risultato desiderato.

Sono implementati selezione, fit matriciale asintotico, propagazione coerente,
trasporto della base, controlli numerici e interfaccia statistica. Sono verificati
operatori di riferimento e la selezione sui campi molecolari H2CO/H+CH4. **Questo
non equivale alla qualifica delle costanti complete H+CH4:** il corrispondente
operatore molecolare accoppiato e il completamento statistico restano da produrre.

## Scelte comuni, fissate prima del calcolo

1. SMITH costruisce ESALC-I nel gruppo di simmetria comune al canale reattivo.
   Le stesse funzioni vengono trasportate lungo il cammino.
2. Il piano di acquisizione elettronica ha un budget finito e congelato.
   Il protocollo `dvr-sparse-analytic-fit.v1` rimane invariato. Tutte le griglie
   intermedie e di convergenza valutano soltanto le funzioni già fittate.
3. La classificazione **Primary / Auxiliary / Spectator** rimane di proprietà
   di `matrix_gf.tiered_anharmonic.classify_anharmonic_modes`: confronta gli
   osservabili lungo il cammino e conserva le riduzioni entro le tolleranze
   dichiarate. Il controllo energetico di riferimento è 10 cm⁻¹; la stabilità
   delle costanti è un controllo distinto. Non si impone che ogni nuova
   molecola abbia necessariamente uno o due primari.

## Diagnosi e scelta automatica del nucleo

`matrix_kinetics.plan_primary_channels` costruisce le matrici del campo locale

    H(I) = A + I B + I² C

sull'intero insieme di stati fornito, incluse le risonanze conservate nel campo.
Esamina lo spettro di B a I=0 e di B+2IC agli estremi dell'intervallo richiesto.

- **B positivo:** esiste un nucleo comune certificato. Se la monotonia si perde
  soltanto lontano dal centro, viene restituito un intervallo interno positivo
  e si conserva la continuazione delle code SCT.
- **B non positivo:** nessun raccordo delle code può certificare quel nucleo.
  Il proiettore sul sottospazio non positivo identifica i modi da promuovere
  al trattamento primario accoppiato. Le quasi degenerazioni vengono mantenute
  come gruppi; nessuno stato viene eliminato e nessuna pendenza cambia segno.

La selezione iniziale è una proposta per costruire il modello accoppiato,
non una prova che quel numero di primari sia già sufficiente. L'ampliamento
successivo si qualifica sugli osservabili con il classificatore P/A/S residente.

## Funzione matriciale con asintoti fisici

`matrix_dvr.fit_asymptotic_channels` estende la famiglia esponenziale residente:

    H(s) = HL + (HR-HL)t²(3-2t) + t(1-t) Σ Ck Tk(2t-1)
    t = expit(z + b log(cosh z)), z = a(s-s0), a > 0, |b| < 1.

HL e HR sono operatori asintotici indipendenti, forniti dagli strumenti
vibrazionali e rovibrazionali. I coefficienti Ck sono Hermitiani. Si fittano
tutti gli elementi della matrice nella stessa base, anche quelli fuori
diagonale; non basta fittare autovalori ordinati punto per punto.

La verifica esclude intere geometrie, compresi tutti i loro elementi matriciali.
L'errore è misurato con la norma spettrale dell'operatore, che limita l'errore
su ciascun autovalore. Il rifit finale riparte anche dal modello che ha superato
la verifica. Un fit insufficiente fallisce senza acquisire altri punti.

La famiglia `asymptotic_channel_matrix` passa attraverso l'azione KeyMaker
esistente `dvr.fit_analytic_surface`. La richiesta dichiara identità dello stato,
base trasversa fissa, coordinate in Bohr sqrt(amu), cinetica trasversa inclusa
una volta, asintoti, budget e geometrie escluse. L'artefatto conserva gli hash.

## Trasmissione dei primari

`matrix_kinetics.coupled_block_transmission` propaga un Hamiltoniano Hermitiano
a blocchi con contatti asintotici espliciti. Mantiene anche i canali chiusi
virtuali. Non richiede l'inversione del polinomio locale E(I).

- `coupled_channel_transmission` è l'adattatore per massa costante e base fissa.
- `CovariantChannelSurface` costruisce i blocchi con metrica positiva e
  connessione della base. Le matrici di trasferimento tra punti conservano
  le rotazioni dei modi e gli accoppiamenti cinetici.
- Il termine scalare/pseudopotenziale della trasformazione di misura deve
  provenire dallo stesso Hamiltoniano nativo GF/TRINITY. Non viene ricostruito
  da una formula diversa in KINETICS.

La forma quadratica dei legami cinetici è positiva. La metrica ai contatti deve
concordare con quella dei canali asintotici. Una metrica non positiva viene
rifiutata, non corretta con valori assoluti.

Il flusso riflesso e trasmesso viene verificato come identità matriciale
sull'intero spazio incidente aperto, comprese le coerenze tra canali.

## Convergenza e statistica: controlli separati

`qualify_coupled_surface` confronta, sulla stessa funzione congelata:

- passo spaziale;
- estensione del dominio;
- quadratura energetica;
- basi primarie annidate, quando fornite;
- copertura della soglia aperta e limite superiore della coda energetica
  derivato dall'unitarietà del modello finito.

`convolve_coupled_sectors` delega la convoluzione positiva al proprietario
`matrix_rovib.statistical_convolution`. Accetta misure congelate Wang–Landau,
spettri DVR LAM e rotazioni, con registro dei modi e degli zeri energetici.
Vieta il doppio conteggio. Richiede una separabilità qualificata: i settori
non separabili devono entrare nell'operatore accoppiato.

HDCPT2, regolarizzazione ad alti numeri quantici, Wang–Landau, continuazioni
armoniche dell'ultima spaziatura e ZPE perturbativa indipendente rimangono nei
proprietari TRINITY/DVR/SENTINEL esistenti. Non vengono sostituiti da formule
nuove nel propagatore.

`run_coupled_operator_request` riunisce questi passaggi in una richiesta dati,
verifica gli hash e rifiuta di emettere una costante se i controlli numerici
falliscono. La completezza molecolare rimane distinta dalla convergenza
numerica di un operatore finito.

## Collegamento al percorso Miller esistente

La richiesta nativa `matrix.kinetics.advanced_tunneling_request.v1`, metodo
`miller`, può contenere `coupled_operator_request`. Se il nucleo perde validità
al TS, il proprietario seleziona i primari e passa alla richiesta accoppiata.
Il file deve dichiarare `parent_basis_id` coerente e includere tutti i primari
promossi. Il risultato è etichettato `coupled_primary_scattering`, non SCTST
locale. La statistica e l'integrazione appartengono alla richiesta accoppiata.
Senza questa opzione i percorsi precedenti mantengono il loro comportamento.

## Verifiche molecolari della selezione

Con gli stessi criteri, senza condizioni specifiche per molecola:

| Sistema | Stati diagnostici | Minimo di B al TS / cm⁻¹ | Esito |
|---|---:|---:|---|
| H2CO | 462 | +1830.569 | nucleo SCTST certificato |
| H + CH4 | 78 | −811.424 | primari accoppiati: reazione 0 e stretching 8 |

Gli indici sono da zero. Questi sono controlli della selezione, non nuove
costanti molecolari. Rapporti e regressione:
`docs/reports/primary_channel_procedure_20261024/`.
