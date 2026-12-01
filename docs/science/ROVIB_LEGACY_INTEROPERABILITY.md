# Rovibrational legacy interoperability

MATRIX exposes rovibrational and CeDiTT interoperability through shared
contracts rather than private GUI code.

- `matrix rovib one-mode` aligns Gaussian printed modes with the projected
  FCHK Hessian modes and evaluates `dI/dQ`, `I(Q)`, inverse inertia,
  rotational constants and an optional one-dimensional variational check.
- `matrix_rovib.convert_qcent_watson_reduction` is the exact reversible
  five-constant Q-cent compatibility map. General Watson
  contact transformations, including CeDiTT sextic 7D transformations, are
  not approximated by this helper.
- `matrix_rovib.representation_axis_permutation` defines all six Q-cent axis
  representations (`Ir`, `IIr`, `IIIr`, `Il`, `IIl`, `IIIl`).
- `matrix rovib import-external` accepts CeDiTT JSON, CeDiTT field/value CSV,
  and the normalized `matrix.external.rovib.v1` JSON shape. Quartic/sextic
  constants enrich `#ROTATIONAL`; alpha rows enrich `#DELTABVIB`.
- WMS-Rot input generation consumes the imported constants instead of
  replacing them with zeros.
