"""Native ESALC resonance Raman example; no additional electronic-structure jobs."""
from pathlib import Path
import json
import sys
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(p.resolve()) for p in (ROOT/'packages').glob('*/src')]
from matrix_trinity import run_esalc_resonance_raman_workflow
configuration=json.loads(Path(__file__).with_name('request.json').read_text())
result=run_esalc_resonance_raman_workflow(configuration)
output=ROOT/'build/sati_resonance_raman/result.json';output.parent.mkdir(parents=True,exist_ok=True)
output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
print(output)
