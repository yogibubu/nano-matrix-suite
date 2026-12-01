#!/usr/bin/env python3
"""Build the Jmol molecular gallery used by the LOCK JCP manuscript.

The script embeds deterministic illustrative conformers with RDKit, writes the
XYZ inputs retained beside the figure, renders every panel with Jmol, and uses
Matplotlib only to arrange and label the Jmol raster images.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolTransforms


HERE = Path(__file__).resolve().parent
FIGURES = HERE / "figures"
XYZ_DIR = FIGURES / "molecular_gallery_xyz"
PANEL_DIR = FIGURES / "molecular_gallery_panels"

MOLECULES = (
    ("methanethiol", r"Methanethiol, CH$_3$SH", "CS"),
    ("acetone", "Acetone", "CC(=O)C"),
    ("2_methylfuran", "2-Methylfuran", "Cc1ccco1"),
    ("2_5_dimethylthiophene", "2,5-Dimethylthiophene", "Cc1ccc(C)s1"),
    ("hydroperoxyl", r"Hydroperoxyl, HO$_2$", "[O]O"),
    ("malonaldehyde", "Malonaldehyde", "O=CC=CO"),
    ("hydroxyl", "Hydroxyl, OH", "[OH]"),
    ("ccn", "CCN radical", "[C]#C[N]"),
    ("acetyl", r"Acetyl, CH$_3$CO", "C[C]=O"),
    ("chlorine_cyanide", "Chlorine cyanide, ClCN", "ClC#N"),
    ("dimethyl_ether", "Dimethyl ether", "COC"),
    ("methoxy", r"Methoxy, CH$_3$O", "C[O]"),
    ("methoxyacetaldehyde", "trans-Methoxyacetaldehyde", "COCC=O"),
    ("vinylsulfur_pentafluoride", "Vinylsulfur pentafluoride", "C=CS(F)(F)(F)(F)F"),
    ("phenyl_acetate", "Phenyl acetate", "CC(=O)Oc1ccccc1"),
    ("1_3_propanediol", "1,3-Propanediol", "OCCCO"),
)

SPECIAL_XYZ = {
    # SF5 is outside the UFF atom typing distributed with RDKit.  Use an
    # explicit octahedral sulfur environment instead of an unoptimized embed.
    "vinylsulfur_pentafluoride": """11
vinylsulfur pentafluoride, idealized connectivity structure
S   0.000000   0.000000   0.000000
F  -1.600000   0.000000   0.000000
F   0.000000   1.600000   0.000000
F   0.000000  -1.600000   0.000000
F   0.000000   0.000000   1.600000
F   0.000000   0.000000  -1.600000
C   1.800000   0.000000   0.000000
C   3.140000   0.000000   0.000000
H   1.620000   1.020000   0.000000
H   3.680000   0.900000   0.000000
H   3.680000  -0.900000   0.000000
""",
}


def jmol_jar() -> Path:
    candidates = (
        os.environ.get("JMOL_JAR"),
        "/opt/miniconda3/share/jmol/Jmol.jar",
        "/usr/local/share/jmol/Jmol.jar",
    )
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return Path(candidate)
    raise FileNotFoundError("Jmol.jar not found; set JMOL_JAR")


def write_xyz(stem: str, smiles: str, seed: int) -> Path:
    XYZ_DIR.mkdir(parents=True, exist_ok=True)
    xyz = XYZ_DIR / f"{stem}.xyz"
    if stem in SPECIAL_XYZ:
        xyz.write_text(SPECIAL_XYZ[stem], encoding="utf-8")
        return xyz
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"invalid SMILES for {stem}: {smiles}")
    molecule = Chem.AddHs(molecule)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.useRandomCoords = True
    status = AllChem.EmbedMolecule(molecule, params)
    if status:
        raise RuntimeError(f"3D embedding failed for {stem}")
    if AllChem.UFFHasAllMoleculeParams(molecule):
        AllChem.UFFOptimizeMolecule(molecule, maxIters=1000)
    rdMolTransforms.CanonicalizeConformer(molecule.GetConformer())
    Chem.MolToXYZFile(molecule, str(xyz))
    return xyz


def render_panel(jar: Path, xyz: Path, png: Path) -> None:
    script = f'''load "{xyz}";
set background white;
set antialiasDisplay true;
set perspectiveDepth true;
set ambientPercent 42;
set diffusePercent 70;
set specularPercent 28;
set specularPower 35;
spacefill 23%;
wireframe 0.13;
color atoms CPK;
frank off;
axes off;
boundbox off;
center;
zoom 92;
{("rotate x 24; rotate y 18;" if xyz.stem == "vinylsulfur_pentafluoride" else "")}
write IMAGE 900 650 PNG "{png}";
exit;
'''
    with tempfile.NamedTemporaryFile("w", suffix=".spt", delete=False) as handle:
        handle.write(script)
        script_path = Path(handle.name)
    try:
        completed = subprocess.run(
            ["java", "-jar", str(jar), "-n", "-s", str(script_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode or not png.is_file():
            raise RuntimeError(
                f"Jmol failed for {xyz.name}:\n{completed.stdout}\n{completed.stderr}"
            )
    finally:
        script_path.unlink(missing_ok=True)


def assemble_gallery() -> None:
    fig, axes = plt.subplots(4, 4, figsize=(11.6, 8.7), constrained_layout=True)
    for index, ((_, title, _), ax) in enumerate(zip(MOLECULES, axes.flat), start=1):
        image = mpimg.imread(PANEL_DIR / f"{index:02d}.png")
        ax.imshow(image)
        ax.set_title(title, fontsize=10, pad=2.5)
        ax.axis("off")
    fig.patch.set_facecolor("white")
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "lock_molecular_gallery.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIGURES / "lock_molecular_gallery.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    jar = jmol_jar()
    PANEL_DIR.mkdir(parents=True, exist_ok=True)
    for index, (stem, _, smiles) in enumerate(MOLECULES, start=1):
        xyz = write_xyz(stem, smiles, seed=20261018 + index)
        render_panel(jar, xyz, PANEL_DIR / f"{index:02d}.png")
    assemble_gallery()
    shutil.rmtree(PANEL_DIR)


if __name__ == "__main__":
    main()
