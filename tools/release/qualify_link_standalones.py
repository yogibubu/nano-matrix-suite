"""Build and qualify four extracted LINK profiles in fresh installed environments.

Writes only the explicit output tree; never modifies source exports or publishes.
Run on a physically verified compute host, with its expected hardware identifier.
Passed steps are retained by --resume; source manifests must remain unchanged.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import runpy
import shutil
import subprocess
import sys
import zipfile


PROFILES = ("link", "ts", "composite", "fast")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def environment(output):
    return {
        "PATH": "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin",
        "HOME": str(output / "home"), "TMPDIR": str(output / "tmp"),
        "LANG": "en_US.UTF-8", "PYTHONNOUSERSITE": "1",
        "PIP_CONFIG_FILE": os.devnull, "PIP_DISABLE_PIP_VERSION_CHECK": "1",
        "PIP_NO_INPUT": "1", "PIP_CACHE_DIR": str(output / "public-pip-cache"),
        "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1", "NUMBA_THREADING_LAYER": "workqueue",
        "QT_QPA_PLATFORM": "offscreen",
    }


def run_step(name, command, cwd, output, env, *, timeout=1800):
    result_path = output / "steps" / f"{name}.json"
    log = output / "logs" / f"{name}.log"
    if result_path.exists():
        previous = json.loads(result_path.read_text())
        if previous["command"] != command or previous["cwd"] != str(cwd):
            raise ValueError(f"Changed step cannot be resumed: {name}")
        if previous["returncode"] == 0:
            return
    print(name, flush=True)
    with log.open("w") as stream:
        result = subprocess.run(command, cwd=cwd, env=env, stdout=stream,
                                stderr=subprocess.STDOUT, timeout=timeout)
    row = {"command": command, "cwd": str(cwd), "returncode": result.returncode,
           "log_sha256": sha(log)}
    result_path.write_text(json.dumps(row, indent=2) + "\n")
    if result.returncode:
        raise RuntimeError(f"{name}: exit {result.returncode}; see {log}")


def verified_hardware(expected_hardware):
    if platform.system() == "Linux":
        model = f"Linux:{platform.machine()}:{platform.node()}"
    elif platform.system() == "Darwin":
        model = subprocess.check_output(["sysctl", "-n", "hw.model"], text=True).strip()
    else:
        raise ValueError(f"Unsupported compute system: {platform.system()}")
    if model != expected_hardware:
        raise ValueError(f"Wrong compute hardware: {model!r}")
    return model


def test_revision_changes(previous, current):
    """A test-only revision must not change any runtime/build/fixture byte."""
    ignored = {"files", "source_files", "test_only_revision"}
    if {k: v for k, v in previous.items() if k not in ignored} != {
        k: v for k, v in current.items() if k not in ignored
    }:
        raise ValueError("Test revision changes runtime/profile metadata")
    changed = []
    for field, prefix in (("files", "source/tests/"), ("source_files", "tests/")):
        before, after = previous[field], current[field]
        if before.keys() != after.keys():
            raise ValueError("Test revision adds/removes files")
        delta = [name for name in before if before[name] != after[name]]
        if not delta or any(not name.startswith(prefix) or not name.endswith('.py') for name in delta):
            raise ValueError("Revision is not confined to existing Python tests")
        if field == "files":
            changed = delta
        elif set(delta) != {name.removeprefix('source/') for name in changed}:
            raise ValueError("Inconsistent test revision inventories")
    for name in changed:
        source_name = name.removeprefix('source/')
        if any(row['files'][name] != row['source_files'][source_name] for row in (previous, current)):
            raise ValueError("Inconsistent test revision hashes")
    return changed


def qualify_test_revision(root, output, expected_hardware, prior, previous_manifest, profile):
    """Requalify changed tests while verifying/reusing an unchanged installed payload."""
    model = verified_hardware(expected_hardware)
    previous = json.loads(previous_manifest.read_text())
    record = runpy.run_path(str(root / profile / "install.py"))["verify"](root / profile)
    changed = test_revision_changes(previous, record)
    old_hash = sha(previous_manifest)
    if record.get("test_only_revision", {}).get("previous_manifest_sha256") != old_hash:
        raise ValueError("Previous manifest hash mismatch")
    prior_report = json.loads((prior / 'qualification.json').read_text())
    if prior_report['input_manifests'][profile] != old_hash:
        raise ValueError("Prior qualification did not use the previous manifest")
    reused = ['build', *(profile + '-' + suffix for suffix in ('venv', 'install', 'dependencies', 'api'))]
    for name in reused:
        if json.loads((prior / 'steps' / (name + '.json')).read_text())['returncode'] != 0:
            raise ValueError(f"Cannot reuse unsuccessful step: {name}")
    output.mkdir(exist_ok=False)
    for name in ('home', 'tmp', 'steps', 'logs'):
        (output / name).mkdir()
    env = environment(output)
    python = str(prior / f'venv-{profile}/bin/python')
    site = Path(subprocess.check_output([python, '-I', '-c',
        'import sys,sysconfig; assert sys.prefix != sys.base_prefix; print(sysconfig.get_path("platlib"))'],
        text=True, env=env).strip())
    if not site.resolve().is_relative_to((prior / f'venv-{profile}').resolve()):
        raise ValueError('Installed environment escapes the prior venv')
    if 'include-system-site-packages = true' in (prior / f'venv-{profile}/pyvenv.cfg').read_text().lower():
        raise ValueError('System-site environment cannot be reused')
    selected = set(record['components'])
    import tomllib
    selected.add(tomllib.loads((root / profile / 'pyproject.toml').read_text())['project']['name'])
    wheels = {}
    payloads = {}
    for filename, row in prior_report['wheels'].items():
        if filename.split('-')[0].replace('_', '-') not in selected:
            continue
        path = prior / 'wheelhouse' / filename
        if sha(path) != row['sha256']:
            raise ValueError(f'Changed wheel: {filename}')
        entries = {}
        with zipfile.ZipFile(path) as archive:
            for entry in archive.namelist():
                if entry.endswith('/') or entry.endswith('.dist-info/RECORD'):
                    continue
                target = site / entry
                if not target.resolve().is_relative_to(site.resolve()):
                    raise ValueError(f'Unsafe wheel entry: {entry}')
                expected = hashlib.sha256(archive.read(entry)).hexdigest()
                if sha(target) != expected:
                    raise ValueError(f'Installed payload changed: {entry}')
                entries[entry] = expected
        payloads[filename] = {'entries': len(entries), 'tree_sha256': hashlib.sha256(
            json.dumps(entries, sort_keys=True).encode()).hexdigest()}
        wheels[filename] = row
    if len(wheels) != len(selected):
        raise ValueError('Missing reused wheels')
    neutral = output / f'tests-{profile}'
    neutral.mkdir()
    for name in ('tests', 'config', 'data', 'docs'):
        if (root / profile / 'source' / name).exists():
            shutil.copytree(root / profile / 'source' / name, neutral / name)
    for name in record.get('test_fixtures', []):
        target = neutral / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / profile / 'source' / name, target)
    result = {'schema': 'matrix.link.standalone.qualification.v1', 'status': 'FAIL',
              'hardware': model, 'platform': platform.platform(), 'python': sys.version,
              'runner_sha256': sha(Path(__file__)), 'profiles': {}, 'requested_profiles': [profile],
              'input_manifests': {profile: sha(root / profile / 'source-manifest.json')},
              'reused_qualification_sha256': sha(prior / 'qualification.json'),
              'previous_manifest_sha256': old_hash, 'changed_test_files': changed,
              'reused_successful_steps': reused, 'installed_payloads': payloads, 'wheels': wheels}
    try:
        run_step(f'{profile}-dependencies', [python, '-I', '-m', 'pip', '--isolated', 'check'], neutral, output, env)
        run_step(f'{profile}-api', [python, '-I', str(root / profile / 'test_api.py')], neutral, output, env)
        run_step(f'{profile}-regressions', [python, '-I', '-m', 'pytest', '--noconftest',
                 '--import-mode=importlib', '-q', f'--junitxml={output / (profile + ".xml")}',
                 *record['parent_tests']], neutral, output, env)
        run_step(f'{profile}-freeze', [python, '-I', '-m', 'pip', '--isolated', 'freeze', '--all'], neutral, output, env)
        runpy.run_path(str(root / profile / 'install.py'))['verify'](root / profile)
        result['profiles'][profile] = {'status': 'PASS', 'components': len(record['components']),
                                        'parent_test_nodes': record['parent_tests']}
        result['status'] = 'PASS'
    finally:
        (output / 'qualification.json').write_text(json.dumps(result, indent=2) + '\n')


def qualify(root, output, expected_hardware, *, resume=False, profiles=PROFILES):
    model = verified_hardware(expected_hardware)
    if output.exists() and not resume:
        raise FileExistsError(output)
    output.mkdir(exist_ok=resume)
    for name in ("home", "tmp", "steps", "logs", "wheelhouse", "stage"):
        (output / name).mkdir(exist_ok=True)
    env = environment(output)
    records = {}
    for profile in PROFILES:
        exported = root / profile
        verifier = runpy.run_path(str(exported / "install.py"))["verify"]
        records[profile] = verifier(exported)
    inputs = {profile: sha(root / profile / "source-manifest.json") for profile in PROFILES}
    input_path = output / "inputs.json"
    if input_path.exists() and json.loads(input_path.read_text()) != inputs:
        raise ValueError("Cannot resume different source exports")
    input_path.write_text(json.dumps(inputs, indent=2) + "\n")
    result = {"schema": "matrix.link.standalone.qualification.v1", "status": "FAIL",
              "hardware": model, "platform": platform.platform(), "python": sys.version,
              "input_manifests": inputs, "runner_sha256": sha(Path(__file__)), "profiles": {}}
    report = output / "qualification.json"
    if resume and report.exists():
        previous = json.loads(report.read_text())
        result["profiles"] = previous.get("profiles", {})
    result["requested_profiles"] = list(profiles)
    try:
        # Shared wheels may be reused only when every component source byte matches.
        components = {}
        for profile, record in records.items():
            for name in record["components"]:
                prefix = f"packages/{name}/"
                files = {key: value for key, value in record["source_files"].items()
                         if key.startswith(prefix)}
                if name in components:
                    if components[name][1] != files:
                        raise ValueError(f"Divergent shared component: {name}")
                else:
                    components[name] = (root / profile / "source/packages" / name, files)
        stages = []
        for name, (source, _) in sorted(components.items()):
            stage = output / "stage" / name
            if not stage.exists():
                shutil.copytree(source, stage)
            stages.append(str(stage))
        for profile in PROFILES:
            stage = output / "stage" / f"profile-{profile}"
            if not stage.exists():
                stage.mkdir()
                for name in ("pyproject.toml", "LICENSE"):
                    shutil.copy2(root / profile / name, stage / name)
                shutil.copytree(root / profile / "src", stage / "src")
            stages.append(str(stage))
        run_step("build", [sys.executable, "-I", "-m", "pip", "wheel", "--no-deps",
                           "--no-build-isolation", "--no-cache-dir", "--wheel-dir",
                           str(output / "wheelhouse"), *stages], output, output, env)
        wheels = {p.name.split("-", 1)[0].replace("_", "-"): p
                  for p in (output / "wheelhouse").glob("*.whl")}
        result["wheels"] = {p.name: {"sha256": sha(p), "bytes": p.stat().st_size}
                            for p in sorted(wheels.values())}
        # Check the actual Python/resource payload against the exported sources.
        for name, (source, _) in components.items():
            with zipfile.ZipFile(wheels[name]) as archive:
                for entry in archive.namelist():
                    original = source / "src" / entry
                    if original.is_file() and hashlib.sha256(archive.read(entry)).hexdigest() != sha(original):
                        raise ValueError(f"Wheel payload mismatch: {name}/{entry}")
                for path in (source / "src").rglob("*.py"):
                    if str(path.relative_to(source / "src")) not in archive.namelist():
                        raise ValueError(f"Python source missing from wheel: {path}")
        for profile in profiles:
            record = records[profile]
            venv = output / f"venv-{profile}"
            python = str(venv / "bin/python")
            run_step(f"{profile}-venv", [sys.executable, "-I", "-m", "venv", str(venv)],
                     output, output, env)
            import tomllib

            meta = tomllib.loads((root / profile / "pyproject.toml").read_text())["project"]
            selected = [str(wheels[name]) for name in record["components"]]
            selected.append(str(wheels[meta["name"]]) + "[qualification]")
            run_step(f"{profile}-install", [python, "-I", "-m", "pip", "install", "--isolated",
                     "--index-url", "https://pypi.org/simple", "--only-binary=:all:", *selected],
                     output, output, env)
            run_step(f"{profile}-dependencies", [python, "-I", "-m", "pip", "--isolated", "check"],
                     output, output, env, timeout=120)
            neutral = output / f"tests-{profile}"
            if not neutral.exists():
                neutral.mkdir()
                for name in ("tests", "config", "data", "docs"):
                    if (root / profile / "source" / name).exists():
                        shutil.copytree(root / profile / "source" / name, neutral / name)
                for name in record.get("test_fixtures", []):
                    destination = neutral / name
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(root / profile / "source" / name, destination)
            run_step(f"{profile}-api", [python, "-I", str(root / profile / "test_api.py")],
                     neutral, output, env, timeout=300)
            run_step(f"{profile}-regressions", [python, "-I", "-m", "pytest", "--noconftest",
                     "--import-mode=importlib", "-q", f"--junitxml={output / (profile + '.xml')}",
                     *record["parent_tests"]], neutral, output, env)
            run_step(f"{profile}-freeze", [python, "-I", "-m", "pip", "--isolated", "freeze", "--all"],
                     neutral, output, env, timeout=120)
            result["profiles"][profile] = {"status": "PASS", "components": len(record["components"]),
                                           "parent_test_nodes": record["parent_tests"]}
            report.write_text(json.dumps(result, indent=2) + "\n")
        for profile in PROFILES:
            runpy.run_path(str(root / profile / "install.py"))["verify"](root / profile)
        result["status"] = "PASS" if all(
            result["profiles"].get(profile, {}).get("status") == "PASS" for profile in PROFILES
        ) else "PARTIAL"
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        report.write_text(json.dumps(result, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Contains link/, ts/, composite/, fast/ exports")
    parser.add_argument("output", type=Path, help="New qualification output")
    parser.add_argument("--expected-hardware", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--profiles", nargs="+", choices=PROFILES, default=PROFILES)
    parser.add_argument('--test-revision-prior', type=Path, help='Reuse verified prior installed payload for a test-only revision')
    parser.add_argument('--previous-manifest', type=Path)
    args = parser.parse_args()
    if args.test_revision_prior or args.previous_manifest:
        if not (args.test_revision_prior and args.previous_manifest) or len(args.profiles) != 1 or args.resume:
            parser.error('Test revision requires prior output, previous manifest, one profile, and a new output')
        qualify_test_revision(args.root.resolve(), args.output.absolute(), args.expected_hardware,
                              args.test_revision_prior.absolute(), args.previous_manifest.resolve(), args.profiles[0])
        return
    qualify(args.root.resolve(), args.output.absolute(), args.expected_hardware,
            resume=args.resume, profiles=args.profiles)


if __name__ == "__main__":
    main()
