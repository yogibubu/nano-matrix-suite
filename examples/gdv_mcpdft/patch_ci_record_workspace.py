"""Prepare private GDV links with record-sized symbolic CI work arrays."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil

HELPER = Path(__file__).with_name("mcmnrc.F").read_text()
TARGETS = {
    "l510": {"dotdbs", "dotdgm", "refsc", "stgam"},
    "l1003": {"dotdxq", "dotdxu", "hsecd", "hsecdn"},
}
POINTER = re.compile(
    r"^([ ]{6,}\w+\s*=.*?)(?:InToWP\(10000\)|10000)(\s*)$",
    re.IGNORECASE | re.MULTILINE,
)


def patch(text, link):
    """Change symbolic record buffers; retain every unrelated workspace."""
    if re.search(r"(?im)^\*deck\s+MCMNRC\b", text):
        raise ValueError("The symbolic workspace correction is already present")
    parts = re.split(r"(?im)(?=^\*deck\s+)", text)
    changed = []
    for index, part in enumerate(parts):
        header = re.match(r"\*deck\s+(\S+)", part, re.IGNORECASE)
        name = header.group(1).lower() if header else ""
        if name not in TARGETS[link]:
            continue
        if not POINTER.search(part):
            raise ValueError("No symbolic pointer bounds in " + name)
        if not re.search(r"Common/Fi2800/", part, re.IGNORECASE):
            implicit = re.search(
                r"^      Implicit Real\*8\(A-H,O-Z\)[ \t]*$",
                part,
                re.IGNORECASE | re.MULTILINE,
            )
            if implicit is None:
                raise ValueError("Implicit declaration absent in " + name)
            common = "\n      Common/Fi2800/IF2222,IF2433,IF2800,IMyInt,IF2113"
            part = part[:implicit.end()] + common + part[implicit.end():]
        first = POINTER.search(part)
        call = (
            "C     Retain enough space for every native symbolic CI record.\n"
            "      Call MCMNRC(IF2800,NRec)\n"
        )
        part = part[:first.start()] + call + part[first.start():]

        def replace_bound(match):
            bound = "IntOWP(NRec)" if "intowp" in match[0].lower() else "NRec"
            return match[1] + bound + match[2]

        part, count = POINTER.subn(replace_bound, part)
        parts[index] = part
        changed.append({"routine": name, "pointer_bounds": count})
    if {row["routine"] for row in changed} != TARGETS[link]:
        raise ValueError("The source lacks a required symbolic-buffer routine")
    return "".join(parts) + "\n" + HELPER, changed


def stage_build(source, output):
    """Copy mutable link archives and retain read-only dependencies."""
    mutable = {link + suffix for link in ("l510", "l608", "l1003")
               for suffix in (".F", ".a")}
    omitted = {"l510.exe", "l608.exe", "l1003.exe", "__pycache__"}
    for item in source.iterdir():
        target = output / item.name
        if target.exists() or target.is_symlink() or item.name in omitted:
            continue
        if item.name.startswith("changed-"):
            continue
        if item.name in mutable:
            shutil.copy2(item, target)
        else:
            target.symlink_to(item.resolve())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Existing private GDV build")
    parser.add_argument("output", type=Path, help="New private build directory")
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    if source == output or output.exists():
        raise ValueError("Use a new private build; preserve existing sources and jobs")
    prepared = {}
    for link in TARGETS:
        path = source / (link + ".F")
        patched, changes = patch(path.read_text(), link)
        prepared[link] = (path, patched, changes)
    output.mkdir(parents=True)
    records = {}
    for link, (path, patched, changes) in prepared.items():
        target = output / (link + ".F")
        target.write_text(patched)
        records[link] = {
            "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "patched_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
            "routines": changes,
        }
    stage_build(source, output)
    record = output / "ci_record_workspace_patch.json"
    record.write_text(json.dumps(records, indent=2) + "\n")
    print(record)


if __name__ == "__main__":
    main()
