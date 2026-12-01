# Saccarina: GFN2-XTB + ZAFF sulle primitive SMITH, modo morbido a +18 cm⁻¹

## Dati e scelta del riferimento

- Geometria: `smith.xyzin` prodotto dal percorso KeyMaker della saccarina, SHA-256 `8dbdedaa699821f8c14420cb2c32ab031f19d205ac59caf8b891b2d849a8a723`.
- Hessiano: `/example/local-workspace/Desktop/saccharin/quantum_chemistry/saccharin_mp2_def2tzvp_opt_freq.log`, SHA-256 `01d749a416f2897dd97422a9a241ce86a07f470fac66c54ee9cfd09fbac9f843`.
- Protocollo immutabile `zaff-gfn2-residual-fit.v2`, SHA-256 `0ab993ed93b15419a74f440148c24f95e9f740b06158ec3c685993ca36792ed8`.
- Il primo modo del riferimento, −18,04249354 cm⁻¹ dopo l'allineamento, è stato sostituito con una curvatura positiva corrispondente a **+18,00000000 cm⁻¹**. L'operazione è una sostituzione di rango uno nell'Hessiano pesato per le masse; il log QM sorgente non è modificato. Gli altri modi del riferimento rimangono quelli dell'Hessiano sorgente.

## Fit e verifica

Il fit sottrae solo il campo completo del `GFN2Calculator` residente dal riferimento. La correzione ZAFF ha energia esattamente zero alla geometria fornita, cariche ZAFF nulle e nessun termine vdW ZAFF. È valutata sulle primitive SMITH congelate nel modello, con gli stretch Morse e i fattori radiali già presenti in nano-MATRIX.

| Quantità | Risultato |
| --- | ---: |
| Stato fit | `ACCEPTED` |
| Errore massimo del gradiente al riferimento | 3,8218 × 10⁻⁹ Ha/bohr |
| Errore relativo di Frobenius dell'Hessiano | 0,0026242 |
| Primo modo del GF composto al riferimento | +17,9568 cm⁻¹ |
| Modi immaginari del GF composto al riferimento | 0 |
| Spostamento atomico massimo dopo ottimizzazione da perturbazione di 0,005 Å | 0,0005126 Å |
| Gradiente massimo alla geometria ottimizzata | 9,5010 × 10⁻⁶ Ha/bohr |
| Primo modo del GF analitico composto alla geometria ottimizzata | +17,8144 cm⁻¹ |
| RMS delle 45 frequenze analitiche alla geometria ottimizzata rispetto al riferimento modificato | 0,0735 cm⁻¹ |

L'ottimizzazione perturbata iniziale ha richiesto 15 iterazioni. Il GF definitivo usa a entrambe le geometrie l'Hessiano analitico del `GFN2Calculator.ground_state_hessian` sommato all'Hessiano analitico della correzione sulle primitive. La precedente differenza numerica del gradiente GFN2 alla geometria ottimizzata aveva dato circa +20,25 cm⁻¹; era sensibile al passo e non è il risultato del metodo composito. Una nuova sessione del calcolatore residente ha valutato l'Hessiano analitico anche alla geometria ottimizzata.

Il backend `gfn2_zaff_composite` di LINK somma energia e gradiente a ogni punto e, se richiesto, anche gli Hessiani analitici. KeyMaker lo seleziona con il protocollo immutabile `link-gfn2-zaff-composite.v1`. Il campo registra carica e molteplicità del fit, che il backend controlla prima di eseguire. Un'esecuzione dalla CLI KeyMaker sulla geometria di riferimento è convergente e ha prodotto `/tmp/keymaker-gfn2-zaff-sac-final-v2/gfn2-zaff-composite-result.json`.

Un secondo collaudo LINK, partito con il primo atomo spostato di +0,005 Å, ha compiuto **8 passi** e soddisfatto i criteri di convergenza dell'ottimizzatore. La geometria finale dista al massimo **0,000557 Å** dalla geometria di riferimento; il massimo componente del gradiente finale è **1,299 × 10⁻⁴ Ha/bohr**. Il risultato è in `/tmp/link-gfn2-zaff-sac-perturbed/optimizer_summary.json`.

Riproduzione del fit tramite KeyMaker:

```sh
matrix-keymaker --fit-gfn2-residual-zaff \
  --zaff-smith-xyzin /tmp/keymaker-saccharin-gfn2-residual-20261004/smith.xyzin \
  --zaff-hessian /example/local-workspace/Desktop/saccharin/quantum_chemistry/saccharin_mp2_def2tzvp_opt_freq.log \
  --zaff-soft-mode-target-frequency-cm1 18 \
  --zaff-fit-output /tmp/saccharin-primitive-v2-plus18-fit.json
```

I risultati completi dell'esecuzione corrente sono in `/tmp/saccharin-primitive-v2-plus18-fit.json`, `/tmp/saccharin-primitive-v2-plus18-fit.zaff-field.json` e `/tmp/saccharin-primitive-v2-plus18-opt-gf-final.json`. Sono file temporanei; per una riproduzione futura occorre conservare i due input identificati dagli hash sopra.

Esecuzione del metodo composito da KeyMaker:

```sh
matrix-keymaker --optimize-gfn2-zaff \
  --zaff-smith-xyzin /tmp/keymaker-saccharin-gfn2-residual-20261004/smith.xyzin \
  --zaff-field /tmp/saccharin-primitive-v2-plus18-fit.zaff-field.json \
  --gfn2-zaff-run-dir /tmp/keymaker-gfn2-zaff-sac-final-v2
```
