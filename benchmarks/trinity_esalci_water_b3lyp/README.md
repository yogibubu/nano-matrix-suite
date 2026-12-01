# H₂O: confronto GVPT2 B3LYP/6-31G* cartesiano ed ESALC-I

`compare.py` ottimizza una sola geometria di H₂O con PySCF (RKS B3LYP,
6-31G*, griglia 3, convergenza SCF 10⁻¹⁰), calcola l'Hessiano analitico
cartesiano e applica lo stesso ordine perturbativo e lo stesso stencil ai
seguenti tre sistemi di coordinate:

1. **ESALC-I:** coordinate interne locali (combinazioni simmetrica e
   antisimmetrica dei due OH e angolo HOH), orientamento di Eckart, matrice
   rovibrazionale completa e termini di curvatura dell'Hessiano.
2. **Cartesiane in Eckart:** spostamenti costruiti dai modi cartesiani,
   riorientati in Eckart a ogni punto, con la stessa matrice rovibrazionale
   completa e gli stessi termini di curvatura. Questo è il confronto fisico
   con ESALC-I.
3. **Cartesiane rettilinee vincolate:** spostamenti sui modi cartesiani con
   metrica costante e senza eliminazione della rotazione a ogni punto. È un
   controllo diagnostico, non un confronto GVPT2 equivalente al caso interno.

Gli Hessiani spostati producono F₃ e F₄; il dipolo a differenze finite
produce le derivate fino al terzo ordine per le intensità fondamentali.
Le intensità armoniche usano solo la derivata prima del dipolo e la frequenza
armonica: \(I_i^{\mathrm{harm}}=C\,\omega_i\lVert D_i^{(1)}\rVert^2/2\),
con lo stesso fattore di conversione IR di TRINITY.
Le energie e le intensità sono calcolate con `resonance_policy="none"` per
isolare l'effetto della scelta delle coordinate. Tutti e tre i rami usano
la stessa geometria e la stessa superficie elettronica.
Il piccolo gradiente residuo della geometria ottimizzata viene sottratto,
come vettore cartesiano fisso, dai gradienti ai punti spostati; gli Hessiani
analitici restano invariati. In questo modo entrambi i rami usano lo stesso
riferimento stazionario e le armoniche coincidono entro 1,2×10⁻⁹ cm⁻¹.

## Risultati, passo 0,12 nei modi adimensionali

| Grandezza | ESALC-I | Cartesiane in Eckart | Cartesiane rettilinee vincolate |
|---|---:|---:|---:|
| Energia elettronica all'equilibrio / Eh | -76,4070240514 | -76,4070240514 | -76,4070240514 |
| Energia di punto zero / cm⁻¹ | 4565,655 | 4565,670 | 4576,581 |
| Bend: armonica / cm⁻¹ | 1710,795 | 1710,795 | 1710,795 |
| Bend: intensità armonica / km mol⁻¹ | 79,599 | 79,590 | 79,589 |
| Bend: fondamentale / cm⁻¹ | 1659,981 | 1660,025 | 1647,488 |
| Bend: intensità anarmonica / km mol⁻¹ | 77,663 | 77,644 | 77,453 |
| OH simmetrico: armonica / cm⁻¹ | 3721,045 | 3721,045 | 3721,045 |
| OH simmetrico: intensità armonica / km mol⁻¹ | 1,763 | 1,763 | 1,763 |
| OH simmetrico: fondamentale / cm⁻¹ | 3551,269 | 3551,279 | 3551,280 |
| OH simmetrico: intensità anarmonica / km mol⁻¹ | 0,451 | 0,452 | 0,455 |
| OH antisimmetrico: armonica / cm⁻¹ | 3844,916 | 3844,916 | 3844,917 |
| OH antisimmetrico: intensità armonica / km mol⁻¹ | 20,134 | 20,134 | 20,132 |
| OH antisimmetrico: fondamentale / cm⁻¹ | 3653,422 | 3653,435 | 3640,902 |
| OH antisimmetrico: intensità anarmonica / km mol⁻¹ | 14,670 | 14,675 | 14,587 |

La differenza massima delle fondamentali tra ESALC-I e cartesiane in Eckart
è 0,043 cm⁻¹, quella delle intensità 0,019 km mol⁻¹. Il confronto
rettilineo precedente mostrava falsi scarti di circa 12,5 cm⁻¹ per il bend
e l'OH antisimmetrico perché ometteva la dipendenza geometrica della metrica
rovibrazionale e del riferimento rotante. Le frequenze armoniche uguali non
certificano che gli Hamiltoniani anarmonici siano equivalenti.

Questo esperimento identifica l'incoerenza cinematica del confronto
precedente; non separa numericamente il contributo Coriolis da tutti gli
altri termini della trasformazione in Eckart. I dati dettagliati sono in
`comparison_step_012.json`. Il precedente file `comparison_step_008.json`
usa una convenzione di gradiente non stazionario e resta soltanto un
diagnostico storico: non è confrontabile con i valori aggiornati.
Per ripetere il calcolo:

```sh
MATRIX_WATER_STEP=0.12 python benchmarks/trinity_esalci_water_b3lyp/compare.py
```
# Independent variational and molecular-metric control

`variational_control.py` compares the saved B3LYP/6-31G* ESALC-I water
field at dimensionless step 0.16 with a direct-product harmonic-oscillator
diagonalization of **the same truncated Hamiltonian**. The stored field is
`tests/fixtures/trinity_water_esalci_field_h016.npz` (SHA-256
`23f26c1c92f6488f57dcca46511b740dc95efc6bfe94e9994c08250ef20c4c9d`).
It was acquired once using 19 PySCF SCF/analytic-Hessian evaluations at
the archived optimized geometry; its reference energy agrees with the
earlier `comparison_step_016.json` within 1.5×10⁻¹³ hartree. To repeat
the numerical comparison without any electronic calculation, run from
the monorepo root:

```sh
python3 -m benchmarks.trinity_esalci_water_b3lyp.variational_control
```

The script independently constructs the ordered kinetic operators
`p_i q_k p_j` and `p_i q_k q_l p_j` in an 11-function-per-mode HO
basis. It compares the finite-matrix Rayleigh-Schrödinger second-order
coefficient with TRINITY as well as the complete low-energy eigenvalues.
The largest 10-to-11-basis change is 0.00027 cm⁻¹.

| Mode | TRINITY VPT2 (cm⁻¹) | Variational same field (cm⁻¹) | Difference (cm⁻¹) |
|---|---:|---:|---:|
| Bend | 1660.000 | 1663.578 | −3.577 |
| Stretch 1 | 3550.956 | 3617.682 | −66.726 |
| Stretch 2 | 3653.113 | 3724.293 | −71.179 |

The direct second-order matrix calculation and TRINITY agree within
10⁻¹² cm⁻¹. On halving the perturbation strength, the differences
for stretch 2 decrease from 71.179 to 4.331 to 0.264 cm⁻¹. They are
therefore higher-order contributions of this quartic Hamiltonian at
full strength, not a disagreement in the VPT2 second-order coefficient.
**A quartic-only variational calculation is not an adequate Morse-like
reference for an OH stretch.**

`morse_completion.py` tests that interpretation without recomputing QM:

```sh
python3 -m benchmarks.trinity_esalci_water_b3lyp.morse_completion
```

It derives one local OH curvature, cubic constant, and quartic constant
along each primitive bond displacement with the other bond and angle
fixed. For each bond it adds the tail of
`D(1−e^(−αr))² + C(1−e^(−αr))⁴` to the existing three-mode field,
subtracting its Taylor polynomial through fourth order. Thus all
harmonic, cubic, and quartic coefficients, the molecular metric, and
the VPT2 result remain **exactly the same**. Here α is about 1.2407
bohr⁻¹, and C accounts for the local quartic coefficient being about
18% above the pure-Morse relation. Cross-bond terms are left at their
original quartic order.

| Mode | VPT2 | Quartic variational | Sextic variational | Full local-Morse tail |
|---|---:|---:|---:|---:|
| Bend | 1660.000 | 1663.578 | 1661.293 | 1660.964 |
| Stretch 1 | 3550.956 | 3617.682 | 3561.624 | 3549.464 |
| Stretch 2 | 3653.113 | 3724.293 | 3665.555 | 3652.744 |

All frequencies are in cm⁻¹. The sextic column adds only the fifth
and sixth Taylor terms of the local-Morse tail; the final column uses
its full exponential form. The largest change in the final column on
increasing the basis from 12 to 13 functions per mode is 0.0017
cm⁻¹. This resolves most of the apparent VPT2–variational gap as a
truncation artifact of the quartic potential. It does not establish
the physical accuracy of the completed PES against experiment.

The molecular metric is checked independently with the analytic
Wilson matrix for the two OH distances and HOH angle:
`G_v = B M⁻¹ Bᵀ`. The full inverse-metric determinant is checked with
`det G_full = det G_v / det I`, where `I` is the inertia tensor.
The tests cover equilibrium and displaced geometries, first and
second metric derivatives, rigid rotation and translation, and the
scalar geometric term. The maximum Wilson versus t-vector metric
difference is 1.5×10⁻⁶ cm⁻¹; the geometric scalar differs by
6.9×10⁻⁷ cm⁻¹. These are checks of the total metric construction;
they do not isolate one Coriolis contribution.
