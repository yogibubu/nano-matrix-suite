"""Build a private complete-vector EPT exporter from licensed GDV source.

Run only on Oracle. No vendor source is bundled or copied into the repository.
The private archive replaces only AdVcPr output statements. The installed
executable and numerical method are unchanged. Run approved inputs with the
private directory prepended to GAUSS_EXEDIR, then import the same-run checkpoint
and log through APOC. This build recipe targets the installed j32 layout.
"""

import argparse, hashlib, json, shlex, socket, subprocess
from pathlib import Path


def prepare(root, dest, compiler):
    dest.mkdir(parents=True, exist_ok=True)
    installed = (root / "l909.F").read_text()
    block = installed.split("*Deck AdVcPr\n", 1)[1].split("*Deck ", 1)[0]
    anchor = "            Pole = SProd(NROrb,V(2),V(2))"
    assert block.count(anchor) == 1
    extra = """
            Write(IOut,9100) ISym,IVec,NROrb,NO,NV
            Write(IOut,9101) V(1),Pole
            Do 9105 KExp = 1,NROrb
              MExp = Map(KExp)
              If(KExp.gt.NO) MExp = MExp + NO
              Write(IOut,9102) MExp,ISmO(KExp),
     $          Eps(KExp),V(KExp+1)
 9105       Continue
            Write(IOut,9103)
"""
    block = block.replace(anchor, anchor + extra)
    anchor = " 1000 Format("
    pos = block.index(anchor)
    formats = """ 9100 Format('SPARKS_EPT_DYSON_V1 ',5I8)
 9101 Format('SPARKS_EPT_POLE ',2ES25.16)
 9102 Format('SPARKS_EPT_COMPONENT ',2I8,2ES25.16)
 9103 Format('SPARKS_EPT_END')
"""
    block = block[:pos] + formats + block[pos:]
    assert max(map(len, extra.splitlines() + formats.splitlines())) <= 72
    (dest / "advcpr.f").write_text(block)
    run = lambda argv: subprocess.run(
        list(map(str, argv)), cwd=dest, check=True, capture_output=True, text=True
    )
    run([root / "gau-fsplit", "-e", "ml909", root / "bsd/main.F"])
    log = (root / "COMPILATION_04_11_2025").read_text().splitlines()
    cpp = next(
        shlex.split(line)
        for line in log
        if line.startswith("gau-cpp ") and line.endswith(" ml909.F ml909.f")
    )
    cpp[0] = str(root / "gau-cpp")
    cpp = [("-I" + str(root)) if token.startswith("-I/") else token for token in cpp]
    run(cpp)
    flags = next(
        shlex.split(line)[1:-3]
        for line in log
        if line.startswith("pgf77 ") and line.endswith(" -c ml909.f")
    )
    run([compiler, *flags, "-c", "ml909.f"])
    run([compiler, *flags, "-c", "advcpr.f"])
    (dest / "l909.a").write_bytes((root / "l909.a").read_bytes())
    run(["ar", "r", "l909.a", "advcpr.o"])
    link = next(
        shlex.split(line) for line in log if line.startswith("pgf77 ") and " -o l909.exe " in line
    )
    link[0] = str(compiler)
    for i, token in enumerate(link):
        if token in ["util.a", "bsd/libf77blas-haswell.a", "bsd/libatlas-haswell.a"]:
            link[i] = str(root / token)
    run(link)
    (dest / "l909.exe").chmod(0o700)  # GDV rejects world-accessible links.
    manifest = dict(
        host=socket.getfqdn(),
        source_sha256=hashlib.sha256(installed.encode()).hexdigest(),
        executable_sha256=hashlib.sha256((dest / "l909.exe").read_bytes()).hexdigest(),
        scope="Read-only output of existing converged 1h/p components; no numerical-method/input changes",
        compiler=str(compiler),
    )
    (dest / "build.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gdv", type=Path, required=True)
    p.add_argument("--destination", type=Path, required=True)
    p.add_argument("--compiler", type=Path, required=True)
    a = p.parse_args()
    if "oracle" not in socket.getfqdn().lower():
        raise SystemExit("Verify Oracle identity before build")
    prepare(a.gdv, a.destination, a.compiler)
