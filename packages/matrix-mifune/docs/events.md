# Bond-order reaction events

`BondOrderEventDetector` is the MIFUNE analysis stage corresponding to the
connectivity classification in AutoMeKin.  It consumes Mayer (or equivalent)
bond-order matrices, applies hysteresis and persistence, and emits a
deduplicated `BondOrderEvent` containing broken and formed atom pairs.  The
event frame is the input seed for a subsequent TS optimization/IRC stage; the
detector does not claim that a TS has been found.

`detect_bots_events` implements the BXDE post-processing variant: it applies a
200 cm⁻¹ default low-pass filter and reports local bond-order peaks above a
configurable standard-deviation threshold (2.5 by default).

`detect_bbfs_events` implements the MD post-processing variant: normalized
covalent-radius distances are compared with the initial connectivity and a
change is accepted only after persistence through the configured 20 fs window.
