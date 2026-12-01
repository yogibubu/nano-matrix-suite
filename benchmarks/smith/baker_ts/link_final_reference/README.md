# Frozen LINK/GDV Baker transition-state results

`manifest.json` is the immutable acceptance contract for the final 25-case
LINK/GDV campaign accepted on 2026-08-29. It records the three published
iteration series, the exact input identities, selected optimizer metrics,
final energies, final geometries and source-artifact provenance.

The final geometry files are repository-owned snapshots derived from the
provenance-bearing `optimizer_summary.json` files. Their SHA-256 identities are
checked whenever the contract is loaded.

The accepted optimizations used approximate optimizer Hessians with index one.
They did not compute exact final Hessians, so exact imaginary-frequency counts
are deliberately `null`; frequency and IRC calculations remain separate
qualification stages and must never be inferred from these optimization data.

Case 20 comes from the explicitly frozen symmetry-invariant replay campaign.
The other cases come from the final projected-SONIC-rank campaign split across
ORACLE and MAC-STUDIO. The per-case source host, repository commit and source
artifact hashes are recorded in the manifest.
