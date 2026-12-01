# Multi-host working-tree reconciliation

The three MATRIX checkouts share the same source contract, but ORACLE and
MAC-STUDIO may retain machine-specific QM engines and scientific results.
Before a reconciliation, run:

```bash
python tools/audit/audit_worktree_reconciliation.py --output tmp/<node>-worktree-audit.json
```

The audit classifies `data/`, `runs/`, `lcb26/`, `enriched/`, `geometries/`,
`external/`, `engines/`, and `examples/` as preserved operational or
machine-specific content. Everything else requires explicit review. A dirty
checkout is never reset or cleaned automatically; reconciliation must first
archive the audit and any user changes, then synchronize only the reviewed
common tree. This prevents accidental loss of QM executables, calculation
results, and uncommitted scientific work.
