ExoMol line lists VIII: A variationally computed line list for hot formaldehyde
Ahmed F. Al-Refaie,  Andrey Yachmenev, Jonathan Tennyson and Sergei N. Yurchenko,
MNRAS (2015)

===============================================================================

Abstract: 
  A computed line list for formaldehyde, H$_2{}^{12}$C$^{16}$O, applicable to
  temperatures up to $T=1500$~K is presented.  An empirical potential energy
  and {\it  ab initio} dipole moment surfaces are used as the input to
  nuclear motion program TROVE. The resulting line list, referred to as
  \textit{AYTY}, contains 10.3 million rotational-vibrational states and
  around 10 billion transition frequencies. Each transition includes
  associated Einstein-$A$ coefficients and absolute transition intensities,
  for wavenumbers below 10~000 cm\(^{-1}\) and rotational excitations up to
  \(J=70\). Room-temperature spectra are compared with laboratory
  measurements and data currently available in the HITRAN database. These
  spectra show excellent agreement with experimental spectra and highlight
  the gaps and limitations of the HITRAN data.  The full line list is
  available from the CDS database as well as at via \url{www.exomol.com}.
===============================================================================

Supplementary data description:

Part 1. The main line list
This comprises two files a states and a transition file. 
These can be found in the CDS data depository and on the ExoMol website.
There is a Fortran 90 programme, spectrum_exomol.f90 which may be used
to generate synthetic spectra (see spectrum_exomol.txt for
details). Using this, it is possible to generate absorption or
emission spectra in either 'stick' form or else cross-sections
convoluted with a gaussian with the half-width at half maximum being
specified by the user, or with a the temperature-dependent doppler
half-width. Sample input files with spectrum_exomol.f90 are supplied.

Part 2. Supporting data
This data is given as supplementary data to the MNRAS article and comprises
(All files are ASCII text):

PES files

refpes_h2co.f90..........Fortran 90 routine for calculating the refined potential energy values 
                            in combination with the input files H2CO_REF_PES_2014 and h2co_sampleinp.

h2co_sampleinp...........Sample input file for refpes_h2co.f90  containing the grid points.

H2CO_REF_PES_2014........Input file for refpes_h2co.f90 containing the potential parameters the PES 
                            see Eq. 1 of Yachmenev et al, 2011, J. Chem. Phys.,

Dipole files:
H2CO_DMS_2014.f90     : a program to compute the symmetrized Cartesian dipole moment components of H2CO;
                        compilation: gfortran H2CO_DMS_2014.f90 -o H2CO_DMS_2014.x
                        execution: H2CO_DMS_2014.x <"input file" >"output file";
                        the input file must contain geometries (bond lengths in Angstrom and bond angles in degrees), line per structure,
                        in the following sequence: r_CH1, r_CH2, r_CO, a_H1CO, a_H2CO, tau;
                        on output program returns three symmetrized dipole moment components mu_A1, mu_B1, and mu_B2;
H2CO_DMS_2014.params  : parameters of H2CO dipole moment functions to be used  together with "H2CO_DMS_2014.f90" program;
H2CO_DMS_2014.inp     : a sample input file for "H2CO_DMS_2014.f90" program containing some ab initio points;
H2CO_DMS_2014.out     : an example of output from "H2CO_DMS_2014.f90" program utilizing "H2CO_DMS_2014.inp" input file.

A partition function file
H2CO__AYTY.pf is the partition function for (1H)2(12C)(160) for
temperatures between 3 K and 3000 K. The partition function is
calculated including the nuclear spin degeneracy factor (gns = 3, 1
for ortho-H2CO and para-H2CO respectively)
The four columns are:
T       temperature in K
Qint    internal partition sum 
Qint'   first moment of Qint, T(dQint/dT)
Qint"   second moment of Qint, T^2 (d^2Qint/dT^2) + 
