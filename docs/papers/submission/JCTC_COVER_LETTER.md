# Cover letter

Dear Editor,

I submit the manuscript “Curvilinear Working Coordinates for General Molecular Rings” for consideration as an Article in the *Journal of Chemical Theory and Computation*.

Cremer–Pople coordinates are the canonical language for describing ring conformations, but their global Cartesian components and singular polar form do not necessarily provide the most local variables for optimization and force-field construction. We introduce a deterministic balanced triangular decomposition that supplies exactly N−3 signed, curvilinear flap coordinates for an arbitrary monocyclic ring. We derive analytic first and second Cartesian derivatives, use exponential increments and quaternion composition for finite rotations, and impose molecular symmetry in the physical Wilson-matrix row space. We also introduce Cyclic Height-Averaged Ring Modes (CHARM), generalizing a published cyclohexane height construction to arbitrary ring sizes.

The implementation is general across isolated, fused, spiro, bridged and cage systems and is independently realized in Python and Fortran. A frozen validation protocol covers analytic derivatives for ring sizes 4–16, topology, conditioning, matched back-transformations, Hessian locality, a complete cyclohexane inversion, an oxolane pseudorotation and four MP2/cc-pVTZ stationary points. The results establish a clear division of labor: Cremer–Pople coordinates remain the preferred global descriptors, while balanced flaps provide sparse four-atom curvilinear working coordinates.

The paper also contains a point-by-point external comparison with all 11 cyclooctane targets reported for the 2026 ring reconstruction algorithm. Our direct constrained reconstruction is indistinguishable for the six boat–boat targets and lowers the optimized ring-angle RMS for every chair target, while preserving the Cremer–Pople targets and reference bond lengths. A separate cyclohexene test retains the rigid C=C bond. The automatic workflow removes and repositions single, geminal, heterocyclic and spiro-connected components by topology-derived proper rotations. It also reproduces published puckering targets for the three chlorine-substituted dithiolanes used in the reconstruction paper while preserving their stereochemical volume signs. The production acceptance gate audits the signed orientation of every nonplanar four-coordinate atom, independently of optional input stereochemical labels. Finally, coupled reconstruction of fused azulene and decalin and bridged norbornane preserves every bond and the independently re-perceived molecular graph. Two composed tests go further: methyl-decalin and chloro-norbornane combine fused or bridged block reconstruction with rigid substituent transport while preserving every audited tetrahedral orientation. These are demonstrated extensions rather than prospective capabilities.

The same automatic input contract is additionally validated on paclitaxel, vancomycin, rifampicin and erythromycin. These 113–176-atom molecules include fused, bridged, cross-linked and macrocyclic targets through 24 ring atoms; every reconstruction preserves the complete bond graph and stereochemistry. An erythromycin Hessian diagnostic further exercises the integrated ORACLE perception, SMITH coordinate and ARCHITECT analytic-derivative path on 348 independent coordinates.

The manuscript is original, has not been published previously and is not under consideration elsewhere. I am the sole author and declare no competing financial interest. No external funding was received for this work. The primary data and numerical records are openly available in the public software repository at frozen baseline commit `e212bc2ff5493eeb330d640132debb6d0afa7ed9`; the final manuscript-and-code release snapshot will be recorded in the submission metadata, and the complete validation material is described in the Supporting Information.

Sincerely,

Vincenzo Barone
National Interuniversity Consortium for Materials Science and Technology (INSTM)  
via G. Giusti 9, 50121 Firenze, Italy  
vincebarone52@gmail.com

Before upload, add a telephone number and three conflict-checked suggested reviewers with full institutional and postal addresses and institutional email addresses.
