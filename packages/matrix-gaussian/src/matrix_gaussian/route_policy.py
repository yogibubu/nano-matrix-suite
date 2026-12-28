"""Immutable Gaussian route policy and explicit route-bound overrides."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import hashlib
from importlib.resources import files
import json
import re


GAUSSIAN_ROUTE_POLICY_SCHEMA = "matrix.gaussian.route-policy.v9"
GAUSSIAN_ROUTE_POLICY_VERSION = "9.0.0"
GAUSSIAN_ROUTE_POLICY_RULES = frozenset(("tight",))
_CANONICAL_POLICY = {'change_policy': 'new_manifest_version_and_explicit_approval',
 'default_action': 'reject',
 'forbidden_rules': {'nosymm': {'aliases': ['NoSymm', 'NoSymmetry', 'Symm=None', 'Symmetry=None'],
                                'description': 'Disabling Gaussian symmetry is always forbidden.'},
                     'tight': {'aliases': ['Tight', 'VeryTight', 'TightSCF', 'VeryTightSCF'],
                               'description': 'Tight Gaussian convergence settings are forbidden by '
                                              'default.'}},
 'frozen_restart_exceptions': [{'allowed_rules': ['nosymm'],
                                'authorized_by': 'Vincenzo Barone; explicit approval for C003 only on 27 '
                                                 'December 2026',
                                'id': 'indole-QM3-C003-checkpoint-continuation-20261227',
                                'input_path': '/local/scratch/home/enzo/qm3-centroids-20261225/indole/QM3/C003/MC/resume_03_authorized_NoSymm/gauin.gjf',
                                'input_sha256': '2b8382b4d401309a80762f6d057186ba3eae11f1e2cc1031a92716cf639fd47b',
                                'reason': 'Restart the frozen QM/MM input in its original '
                                          'molecule/external-charge frame without changing the general '
                                          'NoSymm prohibition',
                                'source_checkpoint_path': '/local/scratch/home/enzo/qm3-centroids-20261225/indole/QM3/C003/MC/state.chk',
                                'source_checkpoint_sha256': '6ef079ecc96930ff1c339cff07eb53ec7d4bc1cb0e9276714c57b81b26e35548',
                                'source_input_path': '/local/scratch/home/enzo/qm3-centroids-20261225/indole/QM3/C003/MC/mc.gjf',
                                'source_input_sha256': 'c05d1def0a73c825e0ecdfa834e3f33a6a6c7e814585c873f88c7f3c7afe2719'},
                               {'allowed_rules': ['nosymm'],
                                'authorized_by': 'Vincenzo Barone; explicit approval for this four-state '
                                                 'full-rank restart on 27 December 2026',
                                'id': 'indole-CAS1010-four-state-fullrank-20261227',
                                'input_path': '/Users/vincenzobarone/Compute/indole-cas1010-20261227/pilot_fullrank_NoSymm/MC/gauin.gjf',
                                'input_sha256': '8cdbe2051ed8f606c05f6b6df7f700b8d0f7df29aa62f481e64bcc8394371460',
                                'reason': 'Retain all 449 original basis functions without changing the '
                                          'general NoSymm prohibition',
                                'source_checkpoint_path': '/Users/vincenzobarone/Compute/indole-cas1010-20261227/pilot_fullrank_NoSymm/projection/initial.chk',
                                'source_checkpoint_sha256': '97b67b46aae6e7de5fc2f748e4103ce8e70f98d4cc1415281ca4c83964816c6a',
                                'source_input_path': '/Users/vincenzobarone/Compute/indole-cas1010-20261227/sources/reference.gjf',
                                'source_input_sha256': 'a4786023287e1fd420406923bae7cf405fe85a43a7c0db1b53d42f675cd7a81f'},
                               {'allowed_rules': ['nosymm'],
                                'authorized_by': 'Vincenzo Barone; explicit request to accelerate the '
                                                 'four-state indole while preserving its checkpoint, model '
                                                 'and thresholds, 27 December 2026',
                                'id': 'indole-CAS1010-four-state-accelerated-intermediate-restart-20261227',
                                'input_path': '/Users/vincenzobarone/Compute/indole-cas1010-20261227/correct_restart_indole/MC/gauin.gjf',
                                'input_sha256': '54df5117c1b2c433c7e8987d2bdee608830ec507429009bf832fd57207883325',
                                'reason': 'Continue the already authorized full-rank NoSymm input from '
                                          'native intermediate orbitals with the bitwise-qualified '
                                          'accelerated L510',
                                'source_checkpoint_path': '/Users/vincenzobarone/Compute/indole-cas1010-20261227/correct_restart_indole/projection/initial.chk',
                                'source_checkpoint_sha256': '1da0ebb37cb3ee29d118e3c5667b7763f12f8f5ea5c424b2d2f47c6f84b3d3a7',
                                'source_input_path': '/Users/vincenzobarone/Compute/indole-cas1010-20261227/correct_restart_indole_snapshot/gauin.gjf',
                                'source_input_sha256': '8cdbe2051ed8f606c05f6b6df7f700b8d0f7df29aa62f481e64bcc8394371460'},
                               {'id': 'indole-four-state-conver6-20261227',
                                'input_path': '/Users/vincenzobarone/Compute/indole-cas1010-20261227/conver6_indole_v2/MC/gauin.gjf',
                                'input_sha256': '69b3e8a77e5bf0a062e2c286bb02f4ea16b08ff439d00d844a3e50e71671a0a2',
                                'source_input_path': '/Users/vincenzobarone/Compute/indole-cas1010-20261227/conver6_snapshot_v2/gauin.gjf',
                                'source_input_sha256': '54df5117c1b2c433c7e8987d2bdee608830ec507429009bf832fd57207883325',
                                'source_checkpoint_path': '/Users/vincenzobarone/Compute/indole-cas1010-20261227/conver6_indole_v2/projection/initial.chk',
                                'source_checkpoint_sha256': '1a8f121319df3ca3685ad31f6e43ea855b2cd67dcae1bd7537b9fb90995ab9d4',
                                'allowed_rules': ['nosymm'],
                                'authorized_by': 'User approved Conver=6 for all remaining MC jobs, '
                                                 'retaining checkpoint, CAS, basis, state weights, full '
                                                 'rank and existing scoped NoSymm exception, 27 December '
                                                 '2026.',
                                'reason': 'Conver=6 continuation of the previously authorized full-rank '
                                          'four-state input; no new symmetry exception'},
                               {'id': 'indole-QM3-C003-conver6-20261227',
                                'input_path': '/local/scratch/home/enzo/qm3-centroids-20261225/indole/QM3/C003/MC/resume_conver6_v2/MC/gauin.gjf',
                                'input_sha256': 'ab056d8f10cfbc930559ff1acefb85952b0461fe65366a34f3be2688c108daea',
                                'source_input_path': '/local/scratch/home/enzo/qm3-centroids-20261225/indole/QM3/C003/MC/resume_conver6_v2/snapshot/gauin.gjf',
                                'source_input_sha256': '2b8382b4d401309a80762f6d057186ba3eae11f1e2cc1031a92716cf639fd47b',
                                'source_checkpoint_path': '/local/scratch/home/enzo/qm3-centroids-20261225/indole/QM3/C003/MC/resume_conver6_v2/snapshot/state.chk',
                                'source_checkpoint_sha256': '9d584c9ad1eabfff23a00241d061664b74b4a5464ffe2c092ae80f5936ede6b4',
                                'allowed_rules': ['nosymm'],
                                'authorized_by': 'User authorized Conver=6 for all remaining MC jobs, '
                                                 'retaining the original indole C003-only NoSymm '
                                                 'exception, same model and CI thresholds, 27 December '
                                                 '2026.',
                                'reason': 'Conver=6 continuation of the already authorized C003-only '
                                          'original molecule/charge frame'},
                               {'id': 'indole-four-state-direct-finalization-20261227',
                                'input_path': '/Users/vincenzobarone/Compute/indole-cas1010-20261227/finalize_direct/MC/gauin.gjf',
                                'input_sha256': '196bada1d3e61b878b271c601769ec8bb418df88b4c8baf5c9d062472b259d50',
                                'source_input_path': '/Users/vincenzobarone/Compute/indole-cas1010-20261227/finalize_direct/snapshot/gauin.gjf',
                                'source_input_sha256': '69b3e8a77e5bf0a062e2c286bb02f4ea16b08ff439d00d844a3e50e71671a0a2',
                                'source_checkpoint_path': '/Users/vincenzobarone/Compute/indole-cas1010-20261227/finalize_direct/projection/initial.chk',
                                'source_checkpoint_sha256': '740cf113214b6257d9dfa684849467ec4128c4a1c2b56f28907091df6a7b7d27',
                                'allowed_rules': ['nosymm'],
                                'authorized_by': 'User explicitly requested the native direct path for '
                                                 'remaining MC jobs and completion of four-state indole '
                                                 'without repeating completed orbital iterations, '
                                                 'preserving checkpoints and the existing full-rank NoSymm '
                                                 'exception, 27 December 2026.',
                                'reason': 'Complete the converged full-rank four-state reference with '
                                          'fixed orbitals; retain the previously approved input frame'},
                               {'id': 'indole-QM3-C003-extra20-direct-20261227',
                                'input_path': '/local/scratch/home/enzo/qm3-centroids-20261225/indole/QM3/C003/MC/resume_extra20_direct/MC/gauin.gjf',
                                'input_sha256': 'fc07fcdd082ee468a0c667115da378473fc464d3a0ef8ff3373b1781c5335ae6',
                                'source_input_path': '/local/scratch/home/enzo/qm3-centroids-20261225/indole/QM3/C003/MC/resume_extra20_direct/snapshot/gauin.gjf',
                                'source_input_sha256': 'ab056d8f10cfbc930559ff1acefb85952b0461fe65366a34f3be2688c108daea',
                                'source_checkpoint_path': '/local/scratch/home/enzo/qm3-centroids-20261225/indole/QM3/C003/MC/resume_extra20_direct/projection/initial.chk',
                                'source_checkpoint_sha256': '849766f265411ff139115123d74bcc1656218158e955faa3f9b91feab204a629',
                                'allowed_rules': ['nosymm'],
                                'authorized_by': 'Vincenzo Barone explicitly authorized 20 additional C003 '
                                                 'cycles from checkpoint; retain model, Conver=6, CI '
                                                 'thresholds, solver and previously approved C003-only '
                                                 'NoSymm frame, 27 December 2026.',
                                'reason': 'Resume the same authorized C003-only molecule/external-charge '
                                          'frame for 20 additional cycles, preserving all completed '
                                          'iterations and the native direct path'},
                               {'id': 'indole-six-fixed-CI-roots-20261227',
                                'input_path': '/Users/vincenzobarone/Compute/indole-cas1010-20261227/fixed_ci_six_roots/MC/gauin.gjf',
                                'input_sha256': 'b4559f24c78a163085325af39e3e2c6eadd45a2e1e261b02b82447ccf5798894',
                                'source_input_path': '/Users/vincenzobarone/Compute/indole-cas1010-20261227/fixed_ci_six_roots/snapshot/gauin.gjf',
                                'source_input_sha256': '196bada1d3e61b878b271c601769ec8bb418df88b4c8baf5c9d062472b259d50',
                                'source_checkpoint_path': '/Users/vincenzobarone/Compute/indole-cas1010-20261227/fixed_ci_six_roots/projection/initial.chk',
                                'source_checkpoint_sha256': '3098dfcfc88fc5436ad7bfc65b0e718ef45151c3d284740a90ac3e1d02ddb7eb',
                                'allowed_rules': ['nosymm'],
                                'authorized_by': 'User explicitly authorized six CI roots at fixed '
                                                 'converged indole CAS(10,10) orbitals, without new '
                                                 'orbital optimization, to identify La and pi-sigma, 27 '
                                                 'December 2026.',
                                'reason': 'Diagnostic six-root fixed-orbital continuation of the already '
                                          'authorized full-rank indole frame; no orbital optimization or '
                                          'new solvation model'}],
 'override_policy': {'explicit': True,
                     'non_overridable_rules': ['nosymm'],
                     'per_rule_authorization': True,
                     'reason_required': True,
                     'route_digest_required': True},
 'schema': 'matrix.gaussian.route-policy.v9',
 'version': '9.0.0'}
_NOSYMM_PATTERNS = (
    re.compile(r"(?<![A-Za-z0-9_])nosymm(?:etry)?(?![A-Za-z0-9_])", re.IGNORECASE),
    re.compile(
        r"\b(?:symm|symmetry)\s*=\s*(?:none|off|no)\b",
        re.IGNORECASE,
    ),
)
_TIGHT_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_])(?:very)?tight(?:scf)?(?![A-Za-z0-9_])",
    re.IGNORECASE,
)


class GaussianRoutePolicyError(ValueError):
    """Raised when a Gaussian route violates the frozen MATRIX policy."""


@dataclass(frozen=True)
class GaussianRouteOverride:
    """Explicit authorization for forbidden rules in one exact route."""

    route_sha256: str
    allowed_rules: frozenset[str]
    reason: str
    authorized_by: str
    schema: str = "matrix.gaussian.route-override.v1"

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[0-9a-f]{64}", self.route_sha256):
            raise ValueError("Gaussian route override requires a SHA-256 route digest")
        unknown = set(self.allowed_rules) - set(GAUSSIAN_ROUTE_POLICY_RULES)
        if unknown:
            raise ValueError(f"unknown Gaussian route override rules: {sorted(unknown)}")
        if not self.allowed_rules:
            raise ValueError("Gaussian route override must authorize at least one rule")
        if not self.reason.strip():
            raise ValueError("Gaussian route override requires a non-empty reason")
        if not self.authorized_by.strip():
            raise ValueError("Gaussian route override requires an authorizer")


def gaussian_route_policy_manifest() -> dict[str, object]:
    """Return the validated frozen Gaussian route-policy manifest."""

    return json.loads(json.dumps(_loaded_policy(), sort_keys=True))


@lru_cache(maxsize=1)
def _loaded_policy() -> dict[str, object]:
    path = files("matrix_gaussian").joinpath("data/gaussian_route_policy_v9.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload != _CANONICAL_POLICY:
        raise RuntimeError(
            "Gaussian route policy manifest differs from the immutable code contract"
        )
    return payload


def gaussian_route_digest(route: str) -> str:
    canonical = " ".join(str(route).strip().split()).casefold()
    if not canonical:
        raise GaussianRoutePolicyError("Gaussian route cannot be empty")
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def gaussian_route_violations(route: str) -> frozenset[str]:
    """Return forbidden policy rules present in a Gaussian route."""

    _loaded_policy()
    text = str(route).strip()
    if not text:
        raise GaussianRoutePolicyError("Gaussian route cannot be empty")
    rules: set[str] = set()
    if any(pattern.search(text) for pattern in _NOSYMM_PATTERNS):
        rules.add("nosymm")
    if _TIGHT_PATTERN.search(text):
        rules.add("tight")
    return frozenset(rules)


def create_gaussian_route_override(
    route: str,
    *,
    allow_nosymm: bool = False,
    allow_tight: bool = False,
    reason: str,
    authorized_by: str = "user",
) -> GaussianRouteOverride:
    """Create an explicit override bound to one exact requested route."""

    if allow_nosymm or "nosymm" in gaussian_route_violations(route):
        raise GaussianRoutePolicyError("nosymm is permanently forbidden")

    allowed = frozenset(
        rule
        for rule, enabled in (("tight", allow_tight),)
        if enabled
    )
    override = GaussianRouteOverride(
        route_sha256=gaussian_route_digest(route),
        allowed_rules=allowed,
        reason=str(reason),
        authorized_by=str(authorized_by),
    )
    violations = gaussian_route_violations(route)
    if not violations:
        raise GaussianRoutePolicyError(
            "Gaussian route override was requested for a route with no forbidden rules"
        )
    missing = violations - override.allowed_rules
    if missing:
        raise GaussianRoutePolicyError(
            f"Gaussian route override does not authorize: {', '.join(sorted(missing))}"
        )
    return override


def validate_gaussian_route_policy(
    route: str,
    *,
    override: GaussianRouteOverride | None = None,
) -> frozenset[str]:
    """Validate one requested or externally supplied Gaussian route."""

    violations = gaussian_route_violations(route)
    if "nosymm" in violations:
        raise GaussianRoutePolicyError("nosymm is permanently forbidden")
    if not violations:
        return violations
    if override is None:
        raise GaussianRoutePolicyError(_violation_message(violations))
    if override.route_sha256 != gaussian_route_digest(route):
        raise GaussianRoutePolicyError(
            "Gaussian route override does not match the exact route being validated"
        )
    missing = violations - override.allowed_rules
    if missing:
        raise GaussianRoutePolicyError(_violation_message(missing))
    return violations


def validate_gaussian_route_transformation(
    requested_route: str,
    generated_route: str,
    *,
    override: GaussianRouteOverride | None = None,
) -> None:
    """Validate a route transformation without permitting new violations."""

    approved = validate_gaussian_route_policy(requested_route, override=override)
    generated = gaussian_route_violations(generated_route)
    unexpected = generated - approved
    if unexpected:
        raise GaussianRoutePolicyError(
            "Gaussian route normalization introduced forbidden rules: "
            + ", ".join(sorted(unexpected))
        )


def _violation_message(rules: frozenset[str] | set[str]) -> str:
    labels = ", ".join(sorted(rules))
    return (
        f"Gaussian route violates frozen MATRIX policy ({labels}); NoSymm is "
        "permanently forbidden, and Tight requires exact-route authorization"
    )


def authorized_frozen_restart_rules(input_path):
    """Return a manifest-bound exception for one whole input and checkpoint.

    This is not a generic NoSymm override. An exact route alone cannot obtain
    it: path, complete input, original input, original checkpoint and OldChk
    reference must all match the explicitly approved frozen restart.
    """
    path=Path(input_path).resolve()
    for spec in _loaded_policy().get('frozen_restart_exceptions',()):
        if str(path)!=spec['input_path']:continue
        for key,digest in (('input_path','input_sha256'),('source_input_path','source_input_sha256'),
                ('source_checkpoint_path','source_checkpoint_sha256')):
            if hashlib.sha256(Path(spec[key]).read_bytes()).hexdigest()!=spec[digest]:
                raise GaussianRoutePolicyError('approved frozen restart fingerprint differs: '+key)
        text=path.read_text()
        checkpoints=re.findall(r'^%OldChk=(.+)$',text,re.MULTILINE|re.IGNORECASE)
        if len(checkpoints)!=1 or checkpoints[0].strip()!=spec['source_checkpoint_path']:
            raise GaussianRoutePolicyError('approved frozen restart must read its exact source checkpoint')
        return frozenset(spec['allowed_rules'])
    return frozenset()
