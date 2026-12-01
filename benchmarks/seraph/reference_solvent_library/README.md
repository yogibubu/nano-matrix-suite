# SERAPH reference solvent baths

This directory contains deterministic, solvent-only reference baths used as
the common outer reservoir for the solution workflow.  Each bath is generated
from a rigid monomer template with a seeded molecular FCC reference lattice;
the JSON sidecar records the template, density, seed, cavity convention and
number of molecules.  A whole-molecule exclusion around the dummy solute is
left as the insertion hole, so every CYPHER family can be inserted into the
same reservoir before the family-specific shell is cut.

The checked-in baths currently cover water, ammonia and the four organic
solvents for which the resident GLOB (U_mathrm{vdW}) fits are available:
acetonitrile, chloroform, carbon tetrachloride and methanol.  They are reference reservoirs, not
equilibrated liquid or ice configurations; subsequent MC/MD or LINKER work
can replace the outer bath while preserving the recorded inner composite.

To regenerate a bath, run `benchmarks/seraph/build_reference_solvent_library.py`
with the corresponding rigid XYZ template and the desired radius/seed.  The
default radius is 30 Å and the default seed is 61453.
