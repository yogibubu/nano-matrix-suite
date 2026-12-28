# Retained runtime interfaces and owner boundaries

The GFNFFSession class is restored verbatim from revision 19040caa5, including
its existing explicit gradient-central-difference Hessian fallback and execution
metadata. The retained procedure was first replayed on Mac Studio; the common
calculator contract passes before and after restoration. No new displacement
or electronic calculation is introduced.

The ExpPEPotential and DoubleExponentialPotential NumPy batch-energy methods
are restored from the same revision. Their scalar energy and derivative owners
are unchanged. Before restoration, the retained methods pass both failing batch
controls when bound in memory to the current classes. The integrated methods
then pass the same controls (`recovered-potential-interfaces.xml`, 3/3 including
the common GFN-FF session contract).

SMITH's 20 previously cataloged coordinate-kernel aliases are registered through
the existing matrix-core alias loader. The old CLI and resource names resolve
to the single current coordinate-kernel owner. The compact resonance recorder
now sends its two early-rejection reports through the existing recording policy;
selection and operator values are unchanged. Existing tests verify identical
energies, diagonals, blocks and decision counts, plus the old CLI and resource
access (`recovered-reporting-and-cli.xml`, 2/2).

Scientific regression orchestration moves from matrix-core to the existing
KEYMAKER integration package. Its AST is identical apart from absolute imports
of the generic core records. The old core API and command remain lazy forwarding
interfaces. Generic lifecycle actions remain in core; remote lifecycle actions
resolve the existing optional integration provider lazily. The orchestration,
lifecycle and scientific-owner boundary controls pass 83/83 on Mac Studio
(`core-boundaries-final.xml`).

These records qualify specific recovered interfaces, not the complete release.
