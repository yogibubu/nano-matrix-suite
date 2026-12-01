# Cl/S/O Venus calibration subset

This subset was extracted from `NewVenusSpecies/SI_optimized_structures.tex`.
It contains converged MP2 geometries as L1 and PCS2 geometries as L2 for 12
isomers of ClS3O, Cl2S3O, ClS2O2, and Cl2S2O2 (24 geometries, 53 mapped
covalent observations). The nonconverged ClS2O2 S1 optimization is excluded.

`pl1_model_clso.json` contains independent Gaussian amplitudes for the
Cl-S, Cl-O, S-O, and S-S bond classes. It is not yet a replacement for the
global LCB26 model; independent validation and additional Cl/S/O pairs are
required before activation.
