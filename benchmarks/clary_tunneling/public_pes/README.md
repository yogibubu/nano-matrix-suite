# PES pubbliche recuperate il 24 ottobre 2026

Sono stati scaricati i sorgenti originali da POTLIB, con parametri incorporati,
metadati e utility richieste. Le tre librerie si compilano sul portatile locale
senza modificare i sorgenti. La compilazione verifica la disponibilità delle
dipendenze, non l'accuratezza scientifica delle superfici.

| Reazione | File | Riferimento |
|---|---|---|
| H + CH₄ | `ch52008.f` | Corchado, Bravo, Espinosa-Garcia, JCP 130, 184314 (2009), [DOI](https://doi.org/10.1063/1.3132223) |
| H + C₂H₆ | `C2H6H-rev2019.f` | Fit rivisto, Espinosa-Garcia et al., PCCP 22, 13790 (2020), [DOI](https://doi.org/10.1039/D0CP02238A) |
| H + C₂H₆ | `c2h7.f` | CVBMM, Chakraborty et al., JCP 124, 044315 (2006), [DOI](https://doi.org/10.1063/1.2132276) |

## Scelta per proseguire

Per H + CH₄ la prima scelta è `ch52008.f` (CBE): esistono costanti termiche
quantistiche multidimensionali sulla stessa PES, pubblicate da Schiffel,
Manthe e Nyman, JPCA 114, 9617–9622 (2010),
[DOI](https://doi.org/10.1021/jp911880u), nell'intervallo 250–500 K.
I valori numerici dell'articolo devono ancora essere acquisiti e controllati.

Per H + C₂H₆ la prima scelta è `C2H6H-rev2019.f`: il lavoro del 2020 fornisce
confronti VTST/MT e RPMD sulla superficie rivista. RPMD è un riferimento
approssimato; non equivale a scattering quantistico esatto. La CVBMM del 2006
è conservata come alternativa e confronto indipendente.

**Queste PES non sono le superfici ridotte originali di Clary.** La ricerca
negli archivi Oxford, nelle fonti bibliografiche e negli archivi pubblici non
ha recuperato un pacchetto completo dei relativi coefficienti per i due casi.
Le nuove superfici permettono nuove applicazioni sulle stesse reazioni;
i dati quantistici di Clary non possono essere usati come riferimento sulla
nuova PES senza un ulteriore controllo dell'identità del modello.

## Provenienza, diritti e compilazione

`manifest.json` contiene URL diretti, DOI, dimensioni e SHA-256 dei file.
I sorgenti sono copie inalterate degli originali POTLIB; non sono quelli
adattati da ChemPotPy. Le pagine di metadati e la politica di distribuzione sono
conservate in HTML. POTLIB consente download e uso delle routine e richiede di
citare il riferimento originale e la biblioteca nelle pubblicazioni:
[politica](https://comp.chem.umn.edu/potlib/).
Non viene attribuita una licenza software aggiuntiva a questi file.

Compilazione verificata con GNU Fortran:

```sh
gfortran -dynamiclib -O2 -std=legacy -fallow-argument-mismatch \
  -fno-align-commons -ffixed-line-length-72 ch52008.f utility.f -o ch52008.dylib
gfortran -dynamiclib -O2 -std=legacy -fallow-argument-mismatch \
  -fno-align-commons -ffixed-line-length-72 C2H6H-rev2019.f utility.f -o C2H6H-rev2019.dylib
gfortran -dynamiclib -O2 -std=legacy -fallow-argument-mismatch \
  -fno-align-commons -ffixed-line-length-72 c2h7.f -o c2h7.dylib
```

Il limite a 72 colonne è necessario per ignorare le etichette storiche nelle
colonne successive di `utility.f`. I binari sono conservati solo nella cartella
temporanea locale. Esiti e comandi sono in
`docs/reports/clary_applications_20261024/pes_acquisition_checks.json`.
Non sono stati eseguiti nuovi calcoli di cinetica durante l'acquisizione.

Prima dei calcoli vanno verificati ordine atomico, unità, zero energetico,
derivate effettivamente disponibili e riproduzione dei punti stazionari.
L'interfaccia e i metadati non vanno interpretati come certificazione di queste
proprietà. Le derivate terze e quarte necessarie ai confronti SCTST richiedono
una specifica verifica numerica.

## Macchine

Secondo l'ultima indicazione dell'utente, tutti i calcoli useranno solo questo
portatile finché l'utente non comunicherà nuovamente la disponibilità delle
macchine remote. Download, compilazione e verifiche dei punti stazionari sono
stati eseguiti sul portatile.
