# Final molecular closure

One bounded, checkpoint-resumed 2-methylfuran frequency qualification.
The frozen configuration and results are documented in
`docs/reports/lock_final_molecular_closure_20261020/REPORT.md`.

Run from the repository root:

```sh
python examples/lock/final_molecular_closure/run.py --out build/lock_final_molecular_replay
```

The shared native solver and optimizer are unchanged. This fixture tests
QM-seeded improvement on held-out data and exposes physical-model limitations.
It is not an experimental-intensity or BELGI-equivalence claim.
