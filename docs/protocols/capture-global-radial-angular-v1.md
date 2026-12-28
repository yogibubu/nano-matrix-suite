# Protocollo proposto per le PES di cattura: campo radiale e residuo globale

**ID:** `capture-global-radial-angular.v1`  
**Data:** 14 dicembre 2026  
**Stato:** protocollo globale proposto. Il nucleo g^4/g^6/g^8 con repulsione
esponenziale è stato successivamente autorizzato e testato; il residuo globale
e la sua selezione non sono stati implementati o eseguiti.

La configurazione numerica è riportata anche in `capture-global-radial-angular-v1.json`.
Le formule e le convenzioni di questo documento fanno parte della specifica.

## 1. Decisioni e limiti

Il modello usa cariche gaussiane **fisse**, un termine attrattivo efficace di
ordine 4 per la polarizzazione e termini di ordine 6 e 8 per la dispersione.
Non usa Exp-PE, risposta di carica o dipoli indotti espliciti. La polarizzazione
non viene quindi contata due volte. I siti di carica possono essere fuori atomo.

Si propone un unico fit globale dei coefficienti fisici e del residuo
energia–gradienti. Non si stimano Hessiane locali; non si completano le scansioni
con patch aggiunte dopo il fit. La partizione dei domini cinetici ORACLE/SMITH
resta distinta dalla rappresentazione della PES.

La forma principale proposta per regolarizzare l'attrazione è la **somma di
potenze del Coulomb gaussiano** (§3). È stata approvata dall'utente il 14 dicembre 2026 per
il nucleo radiale con repulsione esponenziale. La forma razionale suggerita dall'utente è specificata
in appendice come alternativa non inclusa nella selezione v1.

Il termine C4 è una polarizzazione efficace del modello di cattura. Non viene
presentato come termine di dispersione London di D3/D4 o come deduzione
universale dell'asintoto di due molecole neutre. Il suo impiego deve essere
validato nell'intervallo dichiarato. Le soglie elettroniche conservate non
certificano automaticamente la coda a distanze prive di dati.

## 2. Dati immutabili e riferimenti

| Caso | Costruzione | Controlli esclusi | SHA-256 delle osservazioni |
|---|---:|---:|---|
| CH3OH + OH | 273 | 43 | `6c11cbd7080fdd74a6dc8d3ae8f30a8c7fc2a4e84896fc1925aa2985c0c19b54` |
| H2S + OH | 415 | 9 | `552abb36de5c07a4e0a42b773140ad307d27a65ec62a21ebf7bf36666ea9ce1c` |
| syn-vinilalcol + CN | 392 | 32 | `3fe726315063ad9bd0c54ec422322c61508eb364715e0b366e31caa91b51c995` |

I percorsi assoluti sono nel JSON. Si conservano ID, geometrie, stati elettronici,
zero energetico, frame, numero di derivate e ruolo di ogni osservazione.
Per i due casi `endpoints.npz` si usa soltanto la colonna MC-PDFT 0 già adottata;
non si mescolano energie MC-PDFT e gradienti CASSCF. Per CH3OH si usano le
osservazioni calibrate archiviate, senza aggiungere una seconda calibrazione.

Si conservano anche i punti delle scansioni già acquisiti, compresi quelli
scelti equispaziati in R^-4. Questa regola di campionamento non impone la
coordinata dell'interpolante. Nessun punto viene eliminato o acquisito.

Le soglie, applicate a **tutti** i punti di costruzione e **tutti** i controlli,
sono immutate:

- massimo errore assoluto di energia: **1e-4 Eh**;
- massimo errore assoluto su ciascuna derivata proiettata: **1e-4 Eh/bohr**.

Non si sostituiscono questi massimi con RMSE, percentili o errori pesati.
I controlli sono riutilizzati dopo precedenti ispezioni: non sono un nuovo test cieco.

I cinque gradienti proiettati per configurazione e gli indici esclusi sono
congelati nel JSON, insieme agli hash delle liste ordinate di ID. I gruppi
radiali già presenti sono 8 per CH3OH, 4 per H2S e 14 per CN: rispettivamente
32, 16 e 56 coefficienti fisici, senza nuovi centri.

Il modello CH3OH di riferimento, ID
`4114f737f595a61ec747784cc796dbd3a488895d7e8e4599cd1a22f5963026c6`,
resta intatto. Prima di un futuro fit se ne verifica il replay con il runtime
canonico. Il replay non richiede una nuova stima di coefficienti.

## 3. Funzioni fisiche

### 3.1 Elettrostatica gaussiana fissa

Per siti i,j appartenenti a frammenti diversi:

    G_ij(r) = a0 erf(beta_ij r) / r
    beta_ij = [2 (sigma_i^2 + sigma_j^2)]^(-1/2)
    V_G = sum_(i in A,j in B) q_i q_j G_ij(r_ij).

Distanze e sigma sono in Å; a0 = 0.529177210903 Å; G è in Eh/e^2.
Si riusano `matrix_engines.exppe_gaussian.gaussian_coulomb` e il suo ramo
analitico a piccole distanze. Non si usa exp(-beta*r*r)/r, che ha altro asintoto.

q, sigma, ricette dei siti e geometrie rigide si estraggono dai file congelati
elencati nel JSON. I vecchi coefficienti radiali e le hardness non vengono
valutati. I parametri elettrostatici non sono rifittati in questa v1 e le cariche
non rispondono alla configurazione. Il modello è pertanto condizionato alla
qualità di queste cariche fisse, che non viene implicitamente certificata.

Si conservano la carica di ogni frammento e le simmetrie già definite. La
mappatura dei siti virtuali e il suo Jacobiano sono quelli di
`matrix_engines.virtual_sites`. Non si aggiungono siti, non si spostano i siti
quando vengono successivamente ottimizzati i pivot VRC e non si usa una
partizione cinetica come fattore di molteplicità nell'energia.

### 3.2 Attrazione regolarizzata: scelta proposta

Si fissano, uguali nei tre sistemi:

    R0_t = r_vdW,i + r_vdW,j, per gruppo di coppie
    K_rep = 0.85, soltanto nella repulsione
    beta_attr = 0.5 Å^-1
    g(r) = erf(beta_attr*r)/r
    u_n(r) = [R0_t*g(r)]^n, n = 4,6,8.

`g` si ottiene dal kernel gaussiano nativo con sigma_left = sigma_right = 1 Å,
dividendo il risultato per a0. Non si rifitta beta_attr e non la si sostituisce
con le larghezze dei siti elettrostatici.

Per ogni coppia radiale i,j già presente nel modello congelato:

    V_attr,ij = -c4_t u_4(r_ij) - c6_t u_6(r_ij) - c8_t u_8(r_ij),
    c4_t,c6_t,c8_t >= 0.

L'indice t è il gruppo di coppie già serializzato nel riferimento: non si
inventano nuovi raggruppamenti per migliorare un singolo sistema. I centri
radiali, atomici o virtuali, sono quelli del riferimento. La somma percorre
ogni coppia interframmento una volta. I coefficienti c_n sono in Eh; i
coefficienti dimensionali della coda sono C_n = c_n*R0_t^n.

La scala non è un valore universale di 3 Å: proviene da
`capture_pair_seed.scaled_vdw_pair_references`, la stessa regola del seed
radiale e dallo stesso provider ORACLE usato dal pianificatore dei limiti.
Il fattore 0.85 è `CAPTURE_VDW_REFERENCE_SCALE`, già presente nel seed;
si applica soltanto al riferimento repulsivo K_rep*R0_t, non alle potenze di g.
Si registrano per ogni coppia raggi, fonti, fattore e R0. Se un gruppo mescola
R0 differenti o un sito ha un raggio non dichiarato, ci si arresta. Gli intervalli
pubblicati e già acquisiti restano quelli archiviati: non si ricalcolano punti
o limiti QM a partire dal nuovo riferimento del potenziale.

Per beta_attr fissata, le colonne di fit e le derivate sono esatte:

    g(0) = 2*beta_attr/sqrt(pi)
    g'(r) = [2*beta_attr*r*exp(-(beta_attr*r)^2)/sqrt(pi)
             - erf(beta_attr*r)]/r^2
    u_n'(r) = n*R0_t*[R0_t*g(r)]^(n-1)*g'(r).

Per il limite r=0 si usa il ramo in serie del kernel nativo. Ogni u_n è finita
all'origine, liscia e monotona decrescente. Questa proprietà non dimostra
l'assenza di estremi nella PES molecolare completa.

### 3.3 Repulsione: confronto finito

L'utente ha scelto la repulsione esponenziale. La futura selezione globale
confronterà solo queste tre pendenze; a_t >= 1e-12 Eh:

| ID | Funzione positiva p(r) |
|---|---|
| `exp2` | exp[-2 Å^-1 (r-K_rep*R0_t)] |
| `exp3` | exp[-3 Å^-1 (r-K_rep*R0_t)] |
| `exp4` | exp[-4 Å^-1 (r-K_rep*R0_t)] |

Il test del nucleo già eseguito usa una sola pendenza, 3 Å^-1. R0_t è vettoriale,
legato ai raggi van der Waals; nel backend alpha_t=b*R0_t e K_rep è separato.
Non si ottimizzano R0 o K_rep: con A libero, K_rep cambia soltanto la
parametrizzazione di A, senza aggiungere una diversa forma della parete.

    V_rad = sum_(ij) [a_t p(r_ij) - sum_n c_n,t u_n(r_ij)].

Gli esponenti sono fissati per candidato, comuni a tutti i gruppi e ai tre
sistemi. Non vi sono ottimizzazioni non lineari degli esponenti. La repulsione esponenziale e l'attrazione sono finite all'origine, ma
l'esponenziale non dà una garanzia di core coercivo. Il gradiente cartesiano
di un esponenziale radiale non è definito a centri coincidenti: il backend
rifiuta quella geometria, senza introdurre una falsa direzione della forza.
Nessun candidato viene usato fuori dal dominio geometrico qualificato.

Il limite inferiore sulle ampiezze repulsive è un vincolo sui parametri;
non modifica alcuna soglia di errore elettronico.

## 4. Coordinate e residuo globale

Si usano direttamente coordinate cartesiane, energie e derivate direzionali
archiviate. Si costruiscono descrittori invarianti senza ricostruire gradienti
completi o Hessiane locali da cinque proiezioni.

Siano c_A,c_B i centroidi geometrici dei frammenti, R=|c_B-c_A| e n=(c_B-c_A)/R.
Con a_i,b_j vettori interni centrati e normalizzati alla norma di Frobenius di
ciascun frammento, si definisce

    eta = (n dot a_i, n dot b_j, a_i dot b_j).

R è in Å e non è R^-4. Le tre famiglie di invarianti di eta sono adimensionali.
Si riusano `FragmentAngularGramChart.jets` e `gram_orientation_points` per
rimuovere esattamente l'attenuazione radiale dalle componenti angolari. Per
ottenere R dal descrittore RMS si usa R^2=q0^(-1/2)-radial_extent.

La distanza angolare è

    d_Omega^2 = (||Delta eta_A||^2 + ||Delta eta_B||^2
                 + ||Delta eta_AB||_F^2)/3.

La normalizzazione per frammento evita di far crescere artificialmente questa
metrica con il numero di atomi. Il Jacobiano completo include derivazione di
centroidi, normalizzazioni, R e siti virtuali. Le derivate sono rispetto alle
coordinate in bohr, come nei moduli nativi.

### 4.1 Finestra e kernel

Solo dalle geometrie di costruzione si fissano R_min, R_max e

    Delta_R = max(1.0 Å, (R_max-R_min)/4)
    R_off = R_max + Delta_R.

La finestra del **solo residuo** è

    w(R)=1                                      R <= R_max
    w(R)=1-10t^3+15t^4-6t^5, t=(R-R_max)/Delta_R  R_max < R < R_off
    w(R)=0                                      R >= R_off.

Valore e prime due derivate si raccordano esattamente. C4, C6 e C8 non vengono
spenti da questa finestra. Non si allarga la finestra dopo aver visto i controlli.

Il kernel energetico è una sola funzione globale:

    k(x,x') = (1 Eh)^2 w(R)w(R') exp[-(R-R')^2/(2 ell_R^2)]
              * mean_(g in G) exp[-d_Omega(eta,g eta')^2/(2 ell_Omega^2)].

G è il gruppo molecolare chiuso già fornito dai moduli geometrici. Non si
aggiungono immagini come osservazioni indipendenti. La metrica commuta con G.
La dipendenza da prodotti scalari conserva rotazioni comuni e parità.

Il residuo h e le sue derivate si ottengono dalla stessa funzione k. Non si
dividono i target per w e non si smorza una funzione dopo averla fittata.

    V_tot = V_G + V_rad + h.

## 5. Asintoti dichiarati

Per ogni coppia, g(r) -> 1/r; dunque u_n -> (R0_t/r)^n con correzioni
esponenzialmente piccole. Il contributo aggiuntivo ha le potenze 4,6,8; le
repulsioni decadono più rapidamente. Non si sopprime C4 e non si aggiunge
un secondo termine di polarizzazione.

Per R >= R_off si ha esattamente h=0, grad(h)=0, Hess(h)=0. L'asintoto è quindi
interamente quello del campo gaussiano fisso e della somma di coppie radiali.
L'espansione in R del potenziale di una molecola include anche i termini
multipolari e geometrici generati dai siti: non è una sola funzione isotropa
-C4/R^4-C6/R^6-C8/R^8.

La parte additiva a coefficienti di coppia scalari ha un'anisotropia asintotica
limitata: non equivale a una dispersione tensoriale completa D3/D4, né il fit
rende esatti i multipoli delle cariche congelate. Si distinguono nel rapporto:

1. correttezza **algebrica** della forma asintotica;
2. accuratezza E/G nei punti realmente disponibili;
3. eventuale evidenza esterna sui coefficienti asintotici, se già archiviata.

In assenza della terza evidenza non si dichiara verificata la coda fisica a
qualsiasi distanza. Questo limite non viene nascosto diminuendo la soglia
assoluta o chiamando ciechi i controlli riutilizzati.

## 6. Un unico problema convesso per candidato

Le righe osservate sono energia e tutte le derivate proiettate originali.
Le derivate sono dV/dx, non forze con segno invertito. Si sottrae soltanto V_G.
Si usa W=diag(1/tau_a), tau_E=1e-4 Eh, tau_G=1e-4 Eh/bohr.

Siano y i residui fisici, B la matrice delle funzioni di §3 e delle loro
derivate, K_ab=L_a L'_b k(x_i,x_j). Tutti i termini di derivazione del kernel,
delle distanze e della finestra sono inclusi. Ponendo

    b=W y; T=W B; t=trace(W K W)/M; Kbar=W K W/t,

si stima il campo minimo dell'obiettivo

    ||b - T p - W L h||^2 + lambda*t*||h||_H(k)^2
      + mu*||S(p-p_min)||^2,
    p >= p_min; mu=1e-8.

p_min è 1e-12 Eh per le ampiezze repulsive, zero per quelle attrattive.
S_jj=||T_colonna_j||_2, ricalcolata sul solo subset di costruzione usato nel
solve. Una colonna esattamente nulla invalida il candidato: non viene
silenziosamente cancellata. t e S sono normalizzazioni, non nuove pesature
fisiche di energie contro gradienti.

Per un candidato il problema è strettamente regolarizzato e convesso; ciò
non garantisce che una rappresentazione finita soddisfi i controlli.

### 6.1 Algoritmo determinato

1. Costruire A=Kbar+lambda I e la fattorizzazione Cholesky A=L L^T.
2. Eliminare analiticamente h. Con z=S(p-p_min) >= 0 risolvere una sola NNLS:

       design = [sqrt(lambda) L^-1 T S^-1 ; sqrt(mu) I]
       rhs    = [sqrt(lambda) L^-1 (b-T p_min) ; 0].

3. Usare `scipy.optimize.nnls`, già impiegato in nano-MATRIX, con al massimo
   **50 P iterazioni**, P=numero dei coefficienti fisici. Nessun cambio di
   solver, aumento di budget, SLSQP, HiGHS o troncamento di coefficienti piccoli.
4. Ricostruire p=p_min+S^-1 z e alpha=A^-1(b-T p). La previsione del residuo è

       h(x) = k_L(x) W alpha/t.

5. Definire l'errore all'indietro come
   ||A alpha-(b-Tp)||_inf /
   (||A||_inf ||alpha||_inf + ||b-Tp||_inf), con 0/0=0.
   Registrare errore all'indietro del solve <=1e-12 e residuo KKT proiettato
   <=1e-8, entrambi relativi e adimensionali. Per KKT usare
   ||z-max(0,z-grad(J)/s)||_inf/max(1,||z||_inf),
   s=max(1,||design^T design||_inf). Un superamento invalida il solve.

Non si calcola una pseudoinversa troncata. Si registrano condizionamento,
coefficienti attivi e rango osservabile senza interpretare il ridge come
informazione elettronica. Il solve si arresta al suo esito, non al trascorrere
di un tempo deciso durante il calcolo.

## 7. Griglia finita, selezione e arresti

La stessa griglia è fissata prima dei calcoli per tutti i casi:

- repulsione: `exp2`, `exp3`, `exp4`;
- ell_R: **0.5, 1.5 Å**;
- ell_Omega: **0.35, 0.70**;
- lambda: **1e-8, 1e-5**.

Sono **24 candidati per sistema**. Questi valori sono scelte prospettiche
verificabili, non ottimi già dimostrati. Non si aggiungono punti alla griglia
quando un minimo è sul bordo. Le scale e le famiglie non sono scelte usando
i controlli.

### 7.1 Validazione interna a cinque fold

Si formano gruppi usando esclusivamente geometrie e ID di costruzione:

- tutte le immagini di simmetria di una configurazione appartengono allo
  stesso gruppo;
- tutti i punti della stessa scansione radiale acquisita appartengono allo
  stesso gruppo, incluse le loro immagini;
- si prende la chiusura transitiva di queste relazioni.

Equivalenza geometrica: differenza R <=1e-10 Å e massima differenza angolare,
dopo una permutazione ammessa, <=1e-10. Per le scansioni si riusano i membri
archiviati dai moduli `complete_pair_scans`/`ScanChart`, senza nuovi raggi.

I gruppi si ordinano per dimensione decrescente, poi per SHA-256 della lista
ordinata di ID. Ogni gruppo va al fold con meno configurazioni; in parità,
all'indice minore. Servono cinque fold non vuoti; altrimenti si arresta la
preparazione, senza inventare uno split diverso.

Per ogni candidato numericamente valido che passa tutte le soglie sul training
completo, si rifittano p e h su quattro fold, predicendo il quinto. Il riferimento
V_G resta congelato: la CV è **condizionata** a quei parametri elettrostatici,
che in precedenza possono aver usato osservazioni poi eliminate nel fold.
Non viene presentata come validazione indipendente del campo completo.

Il punteggio è la media sui gruppi del Huber dello RMS delle righe normalizzate:

    s_g = sqrt(mean_(righe nel gruppo) [(pred-y)/tau]^2)
    rho(s)=s^2/2 per s<=1; rho(s)=s-1/2 per s>1.

Un solve di fold fallito rende non selezionabile il candidato. Nessuna sua
previsione viene sostituita con quella del modello completo.

### 7.2 Selezione

Si considerano soltanto candidati con solve validi, training entro entrambe
le soglie e controlli di forma del §8 superati. Si sceglie il minimo punteggio
CV. In parità entro 1e-12*max(1,|score|), si preferiscono nell'ordine:
lambda maggiore, ell_R maggiore, ell_Omega maggiore, quindi l'ordine fisso
`exp2,exp3,exp4`.

Se nessun candidato supera questi passaggi, si termina senza valutare i target
dei controlli per effettuare una nuova scelta. Non si rilanciano modelli.

Solo dopo aver congelato il modello selezionato si esegue **una qualificazione
esterna** con tutti i controlli originali. Se fallisce, lo stato è
`CONTROL_FAIL`; non si prova il secondo candidato usando gli stessi controlli.

Il massimo teorico è 144 solve con coefficienti per caso (24 completi +
24*5 fold), con al massimo 48 fattorizzazioni kernel distinte condivisibili tra
le tre pendenze repulsive. Non è un budget da esaurire: i candidati non ammissibili
si arrestano prima. Per i tre casi il tetto è 432 solve / 144 fattorizzazioni.
Non vi è acquisizione automatica di QM.

## 8. Forma, raccordi e identità delle forze

Tutte le verifiche riguardano V_tot, non le sole funzioni di base.
Si conservano per H2S e CN gli intervalli, i raggi, i segni e i margini dei
`shape_priors` già archiviati in
`bane-shape-constrained-prepared-20261211-v2/<case>/proposal.json` e le geometrie
in `bane-hermite-covered-20261211/<case>/junction_audit/ray*.npz`.
Le vecchie matrici dipendenti dalla base non vengono riusate.

- Si rivalutano le stesse disuguaglianze sulla derivata completa. La tolleranza
  numerica sullo slack resta 1e-12 Eh/Å.
- Si riusa la scansione a 2049 punti, inclusi i nodi acquisiti, e il raffinamento
  Brent delle radici con xtol=1e-11 Å. Si riusano inoltre il controllo ai punti
  medi e la ricerca bounded dei minimi dello slack del driver precedente.
- I limiti già adottati sono due cambi di segno su ciascun raggio H2S, uno/zero
  sui due raggi CN. Pozzi e barriere sostenuti dai riferimenti non vengono eliminati.
- Per CH3OH si congelano prima dei fit i conteggi della PES canonica sugli
  stessi raggi del suo completamento, usando lo stesso audit. Non si impostano
  limiti dopo aver visto i risultati del nuovo fit.
- Si registrano i minimi di |dV/dR| senza cambio di segno: una possibile radice
  tangente irrisolta dà `SHAPE_UNRESOLVED`, non un certificato di assenza di estremi.

La scansione finita è evidenza sui raggi controllati, non una dimostrazione
globale su tutto lo spazio a cinque/sei dimensioni. La positività dei coefficienti
e la regolarità C2 della finestra non sostituiscono questo controllo.

Si riusa il validatore originale per differenze cartesiane con passi 2e-5 e
1e-5 bohr e per traslazione, torque, rotazione e inversione. Ogni errore numerico
richiesto dal validatore resta <1e-7. L'energia e il gradiente devono derivare
dallo stesso modello serializzato. Un test numerico fallito non autorizza una
correzione delle tolleranze o una diversa versione dell'energia per MD.

## 9. Riuso effettivo e lavoro mancante

| Componente | Riuso nano-MATRIX | Estensione necessaria prima di eseguire |
|---|---|---|
| Gaussiane fisse | `matrix_engines.exppe_gaussian.gaussian_coulomb` | adattatore della sola parte permanente; nessuna valutazione Exp-PE o risposta di carica |
| Siti virtuali | `matrix_engines.virtual_sites.mapped_sites`, `mapped_site_jacobian` | collegamento ai parametri congelati |
| Progetti radiali E/G | `matrix_kinetics.capture_radial_linear.pair_radial_design` | colonne g^4,g^6,g^8 e delle tre pendenze repulsive, con derivate; le attuali colonne exp/4/6 non sono già quelle richieste |
| Coordinate | `capture_pes.FragmentAngularGramChart`, `capture_local_orientation.gram_orientation_points` | adattatore (R,eta) e relativo Jacobiano |
| Covarianza con forze | `matrix_architect.partitioned_residual.ResidualJets`, `residual_covariance`; `capture_pes._covariance` | assemblaggio globale della finestra e delle normalizzazioni; il kernel scelto è gaussiano |
| Solve nonnegativo | NNLS già usata in `matrix_architect.capture_native_fit` | eliminazione kernel e sistema aumentato del §6; non usare un ottimizzatore non lineare |
| Curve e audit | `ScanChart`, `ScanCurve`, `audit_capture_scan_junctions`, validatore originale | adattatore per la nuova somma globale, senza applicare patch alla PES |
| Provenienza | `matrix_core.atomic_json_write`, `sha256_file` | manifest dei candidati, coefficienti, split e fonti |
| Qualificazione VRC | controlli di `qualified_capture` e `matrix_architect.capture_protocol` | schema del nuovo modello/evidenze; i vecchi caricatori non lo supportano automaticamente |

L'attuale finestra `QuinticC2RadialWindow` raccorda una curva, non è già la
finestra moltiplicativa qui definita: si riusa la costruzione BPoly C2, evitando
di attribuirle un'interfaccia inesistente. Non si introduce alcun tool esterno.

Per l'assemblaggio globale l'implementazione dovrà superare test analitici di
unità, derivate, simmetrie, limiti r->0 e R->infinito, coerenza matrice/evaluatore,
KKT e esclusione dei target dei controlli. **Il protocollo globale non è stato eseguito.** I test del nucleo fisico
separatamente autorizzati sono descritti in
`../reports/bane_gaussian_powers_20261214/README.md`; non eseguono il residuo kernel.

## 10. Esiti e criteri di arresto

Ogni esecuzione futura avrà directory nuova e checkpoint per candidato/fold,
legati a hash di dati, ruoli, parametri geometrici, protocollo e codice.
Si riprende soltanto un checkpoint compatibile; non si sovrascrivono i riferimenti.

Gli esiti sono: `INPUT_MISMATCH`, `REFERENCE_REPLAY_FAIL`, `NUMERICAL_FAIL`,
`NO_TRAIN_ADMISSIBLE`, `NO_SHAPE_ADMISSIBLE`, `SHAPE_UNRESOLVED`, `CONTROL_FAIL`,
oppure `SAMPLED_PES_PASS`. Nessun errore avvia un ampliamento di dati, griglia,
numero di parametri o budget. Gli esiti sono definitivi per questa versione.

`SAMPLED_PES_PASS` significa passaggio dei controlli dichiarati nel dominio
campionato, con i limiti asintotici descritti sopra. Non è di per sé un'autorizzazione
alla produzione VRC o MD fuori dal dominio qualificato. Una successiva
integrazione usa i caricatori qualificati e le loro evidenze specifiche.

L'ordine futuro è: replay canonico; implementazione/test sintetici; confronto
sul solo CH3OH; se il nuovo protocollo passa sul riferimento positivo, applicazione
immutata a H2S e CN. Un fallimento su CH3OH arresta la cascata. Tutte le operazioni
numeriche sostanziali richiedono identità verificata del Mac Studio; Oracle non
viene usato. L'autorizzazione successiva al solo nucleo fisico non autorizza
questa cascata globale, nuovi QM o dinamiche.

## Appendice: forma razionale proposta dall'utente

    F(r)=erf(beta*r)/(r+a*r^4+b*r^6+c*r^8), beta>0, a,b,c>=0.

Interpretiamo l'ultimo termine come c*r^8. Per r->0, F->2*beta/sqrt(pi).
Il denominatore è positivo per r>0 e non produce poli. Occorre un ramo in serie
per evitare lo 0/0 numerico. Le unità di a,b,c sono Å^-3, Å^-5, Å^-7.

Se c>0 la coda è r^-8; se c=0,b>0 è r^-6; se b=c=0,a>0 è r^-4; altrimenti è
r^-1. La forma è un'attrazione efficace monotona per questi segni. La regolarità
dell'attrazione non implica quella del termine repulsivo o del campo totale.
La forma realizza quindi un'interpolazione fra regimi, non la somma di tre
coefficienti C4,C6,C8 indipendenti. Il fitting di a,b,c è non lineare e non è
il problema convesso definito in v1. Non è inclusa nei 24 candidati e non viene
provata automaticamente. La sua adozione richiede una specifica distinta.

## Riferimenti

- Ho e Rabitz, JCP 104, 2584 (1996), [DOI](https://doi.org/10.1063/1.470984):
  rappresentazioni RKHS con simmetrie e condizioni asintotiche.
- Uteva et al., JCP 147, 161706 (2017), [DOI](https://doi.org/10.1063/1.4986489):
  GP per superfici intermolecolari e covarianze simmetriche.
- Krondorfer, Binder e Hauser, JCP 159, 014115 (2023),
  [DOI](https://doi.org/10.1063/5.0154989): simmetrie e gradienti in GP.
  Il deposito arXiv è del 2025, ma l'articolo è del 2023.
- Grimme et al., JCP 132, 154104 (2010),
  [DOI](https://doi.org/10.1063/1.3382344); Caldeweyher et al., JCP 150, 154122
  (2019), [DOI](https://doi.org/10.1063/1.5090222): D3/D4 come riferimento per
  dispersione e coefficienti; la funzione di damping qui proposta non è D3/D4.

I valori della griglia, del damping e dei prior sono scelte prospettiche di
questa proposta; non si attribuiscono ai lavori citati né a una validazione già fatta.
