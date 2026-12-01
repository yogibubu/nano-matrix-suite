# GFN2-XTB + ΔZAFF: protocollo a due Morse v4

Il protocollo eseguibile è `zaff-gfn2-residual-fit.v4`; LINK usa
`link-gfn2-zaff-composite.v3` e HDCPT2 usa
`vpt2-vci-gfn2-zaff-hdcpt2.v2`. KeyMaker risolve le tre rotte con il
manifest installato e la sua impronta SHA-256. Modifiche scientifiche
richiedono nuovi identificatori di versione e nuove impronte; non si
riscrivono i manifest approvati.

## Riferimento e campo armonico

- `G` è la migliore geometria disponibile con primitive SMITH congelate.
- `F_QM` è l'Hessiano del miglior metodo QM disponibile, allineato a `G`.
  Il gradiente QM a `G` è assunto nullo; `G` non deve essere un minimo
  rigoroso dello stesso metodo.
- Il calcolatore residente `matrix_gfn2.GFN2Calculator` produce energia,
  gradiente, ordini di legame Mayer, cariche SCC e Hessiano analitico GFN2.
- ARCHITECT proietta separatamente `F_QM` e il campo GFN2 sulle stesse
  primitive. La correzione soddisfa `G_Δ = −G_GFN2` e
  `F_Δ = F_QM − F_GFN2` al riferimento. La sua energia al riferimento
  è esattamente zero.
- Le cariche ZAFF sono tutte zero e non sono presenti termini
  elettrostatici o van der Waals ZAFF. Le funzioni locali non usano
  cariche ZAFF.

## Due Morse per ogni stretching

Per ogni primitiva di legame, con `x = r − r_ref`, si usa
`S_α(x) = [1 − exp(−αx)]/α` e
`M(c,k,α;x) = c S_α(x) + (k + αc) S_α(x)^2/2`.
La derivata prima e seconda di `M` al riferimento sono `c` e `k`.
La correzione diagonale è

`ΔV_i(x) = M(c_QM,i, k_QM,ii, α_ZAFF,i; x)
          − M(c_GFN2,i, k_GFN2,ii, α_GFN2,i; x)`.

`α_ZAFF` proviene dalla biblioteca Morse ZAFF con tipi e ordini di
legame Mayer GFN2. La biblioteca installata è protetta da impronta.
`α_GFN2` è indipendente e risolve
`F3_GFN2,iii = −3 α_GFN2 k_GFN2,ii − 2 α_GFN2² c_GFN2,i`.
Per i legami X–H, `F3_GFN2,iii` usa soltanto due energie GFN2
aggiuntive, in `+h` e `−h` lungo la tangente della primitiva SMITH,
con `h = 0,04 Å` nel protocollo corrente. Da ciascuna energia si
sottrae il campo quadratico GFN2 già noto, valutato su **tutte** le
primitive effettivamente spostate. La differenza dei due residui
fornisce la costante cubica diagonale. Non si calcolano Hessiani o
gradienti analitici nei due punti X–H. Per gli altri stretching resta
la stima della v3 da stencil di gradienti; le loro forme Morse non
cambiano.

I termini incrociati mantengono le derivate seconde fittate e sono
smorzati quando si dissocia un legame coinvolto. La stima cubica
X–H attribuisce alla primitiva interrogata il residuo lungo la sua
tangente: eventuali cubiche miste GFN2 lungo quella direzione sono
un limite esplicito della parametrizzazione diagonale.

## Esecuzione e controlli

LINK valuta `E = E_GFN2 + ΔV`, `∇E = ∇E_GFN2 + ∇ΔV` e, quando richiesto,
somma gli Hessiani analitici nello stesso sistema cartesiano. Il
runtime rifiuta un campo con protocollo o impronta errati, α mancanti,
cariche ZAFF non nulle, termini van der Waals ZAFF o energia ΔZAFF
non nulla al riferimento. HDCPT2 prende `F2` dal composto e `F3/F4`
dal GFN2 residente a temperatura elettronica `0 K`, come nel fit; la
v4 ha una rotta versionata separata dalla v3.

Collaudo locale: glicina II e saccarina hanno fit v4 accettati, con
errori relativi degli Hessiani rispettivamente `0,001707` e
`0,002624`. LINK converge già alla geometria `G` in entrambi i casi.
Gli Hessiani composti v3 e v4 al riferimento coincidono esattamente:
la modifica delle α cambia il campo fuori dal riferimento, non il
fit armonico.
