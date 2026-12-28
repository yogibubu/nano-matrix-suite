"""Check the fixed-format naming and typing contract of the added source."""

from pathlib import Path
import re

root = Path(__file__).parent
keywords = {
    "character",
    "continue",
    "dimension",
    "endfile",
    "function",
    "implicit",
    "logical",
    "parameter",
    "program",
    "subroutine",
    "defmaxiop",
}
problems = []
for path in root.glob("*.F"):
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if not line or line[0].upper() in {"C", "*", "!"}:
            continue
        if "\t" in line or len(line) > 72:
            problems.append(f"{path.name}:{number}: fixed-format columns")
        code = re.sub(r"'[^']*'", " ", line[6:72])
        for name in re.findall(r"\b[A-Za-z][A-Za-z0-9]*\b", code):
            if len(name) > 6 and name.lower() not in keywords:
                problems.append(f"{path.name}:{number}: name exceeds six characters: {name}")
        if re.search(r"\bReal\s*\*\s*8\s+[A-Za-z]", code, re.I):
            problems.append(f"{path.name}:{number}: use the implicit numeric convention")
        if re.match(r"\s*Do\s+\d+\s+([A-Za-z]\w*)\s*=", code, re.I):
            name = re.match(r"\s*Do\s+\d+\s+([A-Za-z]\w*)\s*=", code, re.I)[1]
            if name[0].lower() not in "ijklmn":
                problems.append(f"{path.name}:{number}: loop index outside I-N")
if problems:
    raise SystemExit("\n".join(problems))
print("PASS: fixed format, six-character names, implicit typing and integer loop indices")
