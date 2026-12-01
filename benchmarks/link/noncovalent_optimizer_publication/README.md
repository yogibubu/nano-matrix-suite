# ARCHITECT/LINK noncovalent optimizer benchmark

This benchmark exercises the frozen fragment-SONIC exploitation contract
across four interaction classes:

- hydrogen-bonded water dimer;
- dispersion-bound methane dimer;
- ionic ammonium nitrate, including its proton-transfer rearrangement;
- parallel-displaced pi-stacked benzene dimer.

ORACLE perceives every input, `matrix-fragments` freezes the connected
components and their electronic states, and its coordinate atlas selects either
a classified pseudobond contact chart or the mutually exclusive rigid
fragment-pose chart. SMITH builds that SONIC definition without overriding the
atlas, and LINK optimizes it with analytic GFN2-xTB gradients. No case-specific
optimizer constant is used.

Water, methane and benzene start directly in exploitation with an immutable
chart. Ammonium nitrate is a proton-transfer/topology-change case: LINK first
runs the explicitly dynamic exploration role, requires a rebuilt chart followed
by a stable unchanged tail, and materializes the accepted geometry into a new
ORACLE/SMITH minimum artifact. The final exploitation then starts from that
full-rank frozen chart. Dynamic reassessment is therefore never active during
the reported minimum exploitation.

Run from the repository root:

```bash
python benchmarks/link/noncovalent_optimizer_publication/run_benchmark.py \
  --max-steps 80 --exploration-max-steps 160
```

The timing wrapper records the wall time spent inside xTB. The reported LINK
overhead is total workflow wall time minus the accumulated xTB subprocess time;
it therefore includes coordinate construction, back-transformation, process
orchestration and JSON I/O. The generated `results/summary.json` and
`results/generated_table.tex` are the manuscript records. Large trajectories
and individual xTB work directories are not publication artifacts. The summary
reports exploration and frozen-exploitation iterations separately rather than
presenting topology discovery as ordinary minimum convergence.
