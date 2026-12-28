# Oracle matrix-jobs inventory — 2026-11-08

Host verificato: `oracle.sns.it` (`oracle.sns.it`, Linux x86_64).

## Stato sintetico

| Area | Dimensione rilevata | Classificazione | Azione |
|---|---:|---|---|
| `matrix_jobs/coronene_hot_rate_diagnosis_20261102` | ~348 GB | run, checkpoint e risultati con marker `status/progress` | conservata |
| `matrix_jobs/sumanene_completion_20261028` | ~13 GB | run e checkpoint con continuazioni Q3 | conservata |
| `matrix_jobs/thermal_experiment_20261027` | ~16 MB | run con `progress.json` | conservata |
| backup essenziale | 89 MB | codice, test, protocolli, tools, config e documentazione | conservato |

## Pulizia eseguita

- Rimossi i due `polyads.json` raw dalla run `hotbands_benzonitrile_cascade_20261024`.
- Rimossa la diagnostica `kernel_benchmark_input_20261025.npz`.
- Rimossi 738 directory ricostruibili `__pycache__`, `.pytest_cache` e `.mypy_cache`.
- I cestini dedicati Oracle sono stati svuotati.

## Materiale preservato

- Tutti i file con `progress.json`, `status.json`, checkpoint, `owner.lock` o `production.lock`.
- Run completate e run con stato attivo o riprendibile.
- Il worktree `/home/enzo/Documents/git/software/nano-MATRIX`, incluse le modifiche locali.
- Il backup essenziale `/home/enzo/Documents/nano-matrix-backups/nano-matrix-essential-20261108`.

Le run ancora grandi richiedono una decisione per singolo esperimento: non sono state cancellate in blocco perché contengono checkpoint o stati di avanzamento.

## Riduzione dei round storici

Sono stati eliminati 16 round precedenti, mantenendo il round corrente o il baseline necessario:

- formaldehyde targeted support: `round_000`–`round_005`; mantenuto `round_006`;
- anthracene compact coherent: `round_011`; mantenuti `round_012` e `round_013`;
- benzonitrile compact coherent: `round_057`–`round_058`; mantenuto `round_059`;
- naphthalene compact coherent: `round_085`–`round_086`; mantenuto `round_087`;
- coronene final support: `round_001`–`round_004`; mantenuti baseline `round_000` e `round_005`;
- coronene local audit: `round_006`; mantenuti `round_007` e `round_008`.

Spazio liberato: circa 155.193.480 KiB; la directory `coronene_hot_rate_diagnosis_20261102` è passata da circa 348 GB a circa 200 GB. Il cestino dedicato è stato svuotato definitivamente.

Successivamente sono stati rimossi anche i round `qualified_windows/round_000`–`round_005` della qualificazione formaldehyde, mantenendo `round_006`. Sono stati liberati altri 2.154.284 KiB; il cestino dedicato è stato svuotato definitivamente. Il grande `empty_restore/anthracene/round_003` è stato conservato perché è `reference-ready` e non ha un sostituto completo.
