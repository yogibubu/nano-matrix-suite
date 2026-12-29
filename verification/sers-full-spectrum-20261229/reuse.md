# Existing-owner review and authorized scope

Request: optimize and resume the saved full TDDFT Ag20 spectrum, preserve every completed operator product, and execute exclusively as a registered nano-MATRIX tool. No new SCF, Hamiltonian change, orbital cutoff, damping change, fitted pole or relaxed convergence target is authorized.

Owners inspected before implementation:

- `matrix_core.operation_registry`: TRINITY is the registered spectroscopy owner; PySCF is the electronic backend; matrix-numerics owns numerical algorithms.
- `matrix_cli.parsers.trinity` / `commands.trinity`: existing public TRINITY dispatch and lazy owner imports; no full electronic-spectrum subcommand currently exists.
- `matrix_trinity.quantum_field_response`, `sers`, and the approved `trinity-complex-raman-sers.v1` contract: retained optical/SERS responses exist; the SERS contract is not an absorption-spectrum request and will not be reinterpreted.
- `matrix_pyscf.damped_response`: existing TDA response, original-action validation, checkpoint callbacks and numerical-owner recycling. Its Hermitian TDA formulation cannot replace full X/Y TDDFT.
- `matrix_numerics.sternheimer.RecycledShiftedResponse`: existing SciPy GCROT and action reuse; current `_refresh` explicitly requires Hermitian images and its BFGS seed is positive. Full Casida response is non-Hermitian and has both signs in its diagonal.
- `matrix_numerics.sternheimer.shifted_product_initial_guess`: existing rank-revealing least-residual reuse explicitly supports non-Hermitian response. Extend/reuse this owner rather than inventing a separate solver.
- `matrix_pyscf.df_tda`: exact complete MO Coulomb and A-exchange caches; `GGAOrbitalGridResponse` owns exact MO-grid contractions. Full X/Y assembly additionally needs crossed B-exchange from the same OV factors.
- CLI engine dispatch, existing response tests and spectroscopy benchmarks were searched for a pre-existing shared full-spectrum driver; no registered equivalent was found.

Verified retained baseline: 64 original plus 126 newly saved products give rank 270. At 5.475 eV, the old completed restart residual is 0.0746986164. Existing original-action least-residual algebra yields 0.00552445194 without a new product. The old Galerkin estimate there is 0.45522758. Across the grid its worst residual is 6.24904 at 6 eV. Native product time is approximately 115 seconds.

Implementation scope: extend the existing numerical owner for non-Hermitian recycling; add exact full X/Y cached contractions in matrix-pyscf; expose the checkpointed spectrum through a TRINITY owner API and registered CLI command. Keep Hermitian defaults unchanged. Independent original-kernel residuals and the existing scientific acceptance gates remain mandatory. Historical scripts are references only and must not be used as execution entry points.

Additional existing owners reused: `matrix_pyscf.response_checkpoint.ResponseActionArchive`, `exclusive_response_run` and `atomic_npz` supply the durable action archive, single-writer exclusion and atomic publication. Archive capacity equals the total product budget, so this workflow cannot evict completed products. `matrix_trinity.spectral_metrics.spectral_window_convergence` supplies the existing fixed-window, absolute-strength and resolved-band observable test. The complex polarizability is also compared directly; no scale or energy shift is fitted.

The user subsequently explicitly approved changing the spectrum stopping policy from a uniform 1e-7 residual to a working 1e-5 spectrum and a verification at 1e-6. The request retains both spectra and requires independent native checks at each threshold. Numerical stability requires relative absolute absorption-profile and band-strength changes below 0.001, maximum relative complex-polarizability change below 0.001, and peak positions within one 0.025 eV grid interval. This is a numerical convergence comparison, not a physical-model accuracy claim. The original model, damping, 202 frequencies, all virtual orbitals, existing laser reference and 600-product total budget remain unchanged.
