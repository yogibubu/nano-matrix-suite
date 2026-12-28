"""Deploy one committed general LOCK correction into an immutable runtime.

Preserve the host's frozen package and compiled extension; replace only the
canonical committed kinetic function and its convention identifier on disk.
No installed package, source checkout, or live Python module is modified.
"""
from pathlib import Path
import ast,hashlib,json,os,re,shutil,sys
ROOT=Path(os.environ['FAM_CAMPAIGN_ROOT']).resolve();sys.path.insert(0,str(ROOT))
import matrix_rovib
if 'oracle' not in os.uname().nodename and os.uname().nodename!='Mac.homenet.telecomitalia.it':raise RuntimeError('Remote runtime deployment only')
COMMIT='c3cf34f2';fragment=(ROOT/f'kinetic_boundary_{COMMIT}.txt').read_text();ast.parse(fragment)
source=Path(matrix_rovib.__file__).parent;target=ROOT/f'runtime_boundary_{COMMIT}'/'matrix_rovib'
if target.exists():raise RuntimeError('Immutable runtime already exists; inspect provenance rather than overwrite')
module=(source/'lam_rotation.py').read_text();tree=ast.parse(module);node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_apply_confined_metric_kinetic');lines=module.splitlines(keepends=True);old=''.join(lines[node.lineno-1:node.end_lineno]);oldhash=hashlib.sha256(old.encode()).hexdigest()
if oldhash!='139eeaa70d87aaa59da9b3fe67c701b2af7c4a9e0fad918afd4ad5255f60b98c':raise RuntimeError('Frozen source differs from the inspected pre-correction operator')
updated=''.join(lines[:node.lineno-1])+fragment+''.join(lines[node.end_lineno:]);updated=re.sub(r'^LAM_KINETIC_CONVENTION = .+$','LAM_KINETIC_CONVENTION = "matrix.lock.primitive_kinetic_flux.v3"',updated,flags=re.MULTILINE);ast.parse(updated)
shutil.copytree(source,target,ignore=shutil.ignore_patterns('__pycache__'));(target/'lam_rotation.py').write_text(updated)
report=dict(core_commit=COMMIT,host=os.uname().nodename,frozen_source_package=str(source),runtime=str(target.parent),old_function_sha256=oldhash,new_function_sha256=hashlib.sha256(fragment.encode()).hexdigest(),new_module_sha256=hashlib.sha256(updated.encode()).hexdigest(),kinetic_convention='matrix.lock.primitive_kinetic_flux.v3',installed_packages_modified=False)
(target.parent/'deployment.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
