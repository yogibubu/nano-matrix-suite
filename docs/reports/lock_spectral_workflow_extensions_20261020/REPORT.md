# Spectral profile, alternative assignment and Studio qualification

Completed on 2026-10-20. All numerical examples are bounded noise-free
synthetic checks using the committed initial-assignment surface. No new
molecular fit or QC calculation was required.

- Raw profile: five native transitions, 255 measured channels, 246 training
  channels and nine altered validation channels. Recovers imposed shifts
  ΔA=0.02 MHz and ΔB=0.01 MHz together with amplitude, Gaussian sigma and
  baseline. Rank 5; training signal RMS 2.7459e-8. Native scalar and coupled-F
  intensity responses are exercised separately from the fixed-intensity
  recovery example. Analytic Voigt, instrumental and nuisance derivatives
  agree with finite differences in the targeted regression.
- Alternatives: two complete maps on the same 31 measured features. One map
  passes native two-stage refinement; the other violates combination
  differences. Penalized objective of the converged map: 0.0001167656.
  Additional deterministic tests cover two converged alternative objectives,
  null alternatives, finite search truncation and checkpoint replay.
- LOCK Studio: the real Qt panel loads 38 measured peaks, parameters,
  alternative objectives and the sampled profile; an assignment choice is
  saved with a reason and content-linked provenance. Tests exercise the full
  LOCK window, normal job action construction, review reload and protection
  against overwriting workflow inputs. `studio_review.png` records the panel.
- Existing numerical and GUI regression: **747 passed in 49.75 s**.
  Final targeted regression: **7 passed**; exact timing is in its log.

Limitations: isolated-line Voigt superposition only; no saturation, line mixing,
collision coherence or derivative detection. Components and instrumental
response must be supplied. Discrete assignment scores are conditional
penalized objectives, not calibrated probabilities. Null or unqualified
alternatives and exhausted budgets cannot silently become accepted choices.
For correlated frequency errors, the diagonal-weight cycle prefilter is
bypassed in favour of the complete full-covariance native fit. Review choices
remain proposals requiring the normal scientific qualification.

Reproduce with `examples/lock/spectral_profile_review/run.py`; see
`docs/LOCK_spectral_profiles_and_review.md`. Qualification provenance records
the source state before the user-requested commit.
