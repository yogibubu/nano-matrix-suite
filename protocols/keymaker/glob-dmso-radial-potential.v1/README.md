# GLOB DMSO radial-potential calibration

This protocol defines the first combined DMSO confinement profile obtained
for the saccharin solution workflow.

The production seed is the published GLOB methanol radial potential. The
well-tempered metadynamics correction is reconstructed from the 100 hills of
the non-periodic rigid-body NVT run and added to that seed,

\[
 U_{\rm DMSO}^{\rm resident}(d)
 = U_{\rm methanol}(d) + \Delta U_{\rm MetaD}(d).
\]

The MetaD coordinate was the cluster-averaged radial second moment,
\(s=\langle r^2\rangle\), with a 1 Å² Gaussian width and bias factor 10. The
free-energy estimate is \(-\gamma/(\gamma-1)V_{\rm bias}(s)\). It is mapped
to an effective inward wall distance using \(d=20-\sqrt{s}\) Å and divided by
167 DMSO molecules before being added to the methanol profile.

`combined-profile.json` is therefore a tabulated, reproducible profile and is
now promoted to the frozen resident DMSO `uvdw` record. The correction is
constrained only over the sampled interval
\(\langle r^2\rangle=167.396\)--171.844 Å². A shell-resolved or longer
calibration remains a possible future refinement of the production profile.

The complete combined profile is also fitted with the conventional ninth-degree
ascending GLOB polynomial. The compactified fit has an RMSE of
0.00545 kJ/mol and a maximum absolute deviation of 0.0311 kJ/mol on the fit
grid; the JSON contains both the polynomial coefficients and the tabulated
diagnostic profile.
