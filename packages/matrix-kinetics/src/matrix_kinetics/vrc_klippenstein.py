"""Frozen geometric Keck--Klippenstein contract; propagation remains MIFUNE."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.constants import physical_constants

METHOD_ID='vrc-keck-klippenstein.v1'
METHOD_SHA256='cd0cb456484251d915e2dcfeb02c87799e03dccedcd466afefe1182003b17a0c'
APPLICATION_SHA256='02ff289b886a664fa70151af8e5b97d8ab3a829cacf4ab79997f4ff8cbadc7d3'
BOHR_ANGSTROM=physical_constants['Bohr radius'][0]*1.e10


def encoded(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


@dataclass(frozen=True)
class FrozenKlippensteinDefinition:
    method_bytes: bytes
    application_bytes: bytes

    @property
    def method(self):return json.loads(self.method_bytes)

    @property
    def application(self):return json.loads(self.application_bytes)


def load_frozen_definition(directory):
    root=Path(directory)
    method=json.loads((root/'protocol.json').read_text())
    application=json.loads((root/'oh-methanol-application.json').read_text())
    lock=json.loads((root/'LOCK.json').read_text())
    wanted={'protocol.json':METHOD_SHA256,'oh-methanol-application.json':APPLICATION_SHA256}
    if (lock.get('schema')!='matrix.bane.klippenstein_definition_lock.v1'
            or lock.get('protocol_id')!=METHOD_ID or lock.get('canonical_sha256')!=wanted
            or digest(method)!=METHOD_SHA256 or digest(application)!=APPLICATION_SHA256
            or method.get('protocol_id')!=METHOD_ID or application.get('protocol_id')!=METHOD_ID
            or lock.get('execution_status')!='preflight_required_before_any_new_trajectory'
            or lock.get('change_policy')!='new_version_and_explicit_user_authorization'):
        raise ValueError('immutable Klippenstein definition changed; a new authorized version is required')
    return FrozenKlippensteinDefinition(encoded(method),encoded(application))


def write_execution_lock(path,definition,evidence):
    """Exclusively create a run lock after every actual preflight gate passes."""
    required={'PES_qualification','canonical_launch_selection','inner_union_containment',
              'independent_one_way_flux','matched_EJ_denominator','initial_states','numerical_owners'}
    if set(evidence)!=required:
        raise ValueError('complete preflight evidence required before trajectory execution')
    for name,row in evidence.items():
        if set(row)!={'file','sha256','passed'} or row['passed'] is not True:
            raise ValueError(f'failed or incomplete preflight: {name}')
        if hashlib.sha256(Path(row['file']).read_bytes()).hexdigest()!=row['sha256']:
            raise ValueError(f'changed preflight artifact: {name}')
        artifact=json.loads(Path(row['file']).read_text())
        if (artifact.get('schema')!='matrix.bane.klippenstein_preflight.v1' or artifact.get('gate')!=name
                or artifact.get('passed') is not True or artifact.get('method_sha256')!=METHOD_SHA256
                or artifact.get('application_sha256')!=APPLICATION_SHA256 or not artifact.get('input_sha256')):
            raise ValueError(f'preflight evidence does not certify the frozen definition: {name}')
        for source,expected in artifact['input_sha256'].items():
            if hashlib.sha256(Path(source).read_bytes()).hexdigest()!=expected:
                raise ValueError(f'preflight input changed: {name}')
    value=dict(schema='matrix.bane.klippenstein_execution_lock.v1',protocol_id=METHOD_ID,
        method_sha256=digest(definition.method),application_sha256=digest(definition.application),evidence=evidence,
        owner_sha256={name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ('vrc_klippenstein.py','vrc_first_passage.py')})
    raw=encoded(value)+b'\n';target=Path(path)
    if target.exists():
        if target.read_bytes()!=raw:raise ValueError('execution lock already exists with different inputs')
    else:
        with target.open('xb') as stream:stream.write(raw)
    return value


def validate_execution_lock(path,definition):
    value=json.loads(Path(path).read_text())
    if (value.get('schema')!='matrix.bane.klippenstein_execution_lock.v1'
            or value.get('protocol_id')!=METHOD_ID or value.get('method_sha256')!=digest(definition.method)
            or value.get('application_sha256')!=digest(definition.application)):
        raise ValueError('execution lock belongs to another scientific definition')
    # The same exclusive writer also validates every evidence byte on restart.
    checked=write_execution_lock(path,definition,value['evidence'])
    if checked!=value:raise ValueError('incomplete execution lock')
    return value


@dataclass(frozen=True)
class GeometricBoundary:
    name: str
    inner_angstrom: float
    outer_angstrom: float


@dataclass(frozen=True,init=False)
class KlippensteinKeckClassifier:
    """Exact geometric first crossings; the observation energy never filters fate."""
    definition: FrozenKlippensteinDefinition
    temperature_K: float
    fragments: tuple
    atom_order: np.ndarray
    contact_columns: np.ndarray
    nuclear_distance_count: int
    launch_radius: float
    cases: tuple
    case_names: tuple
    primary: str
    potential_id: str
    model_sha256: str
    protocol_id: str
    implementation_id: str
    production_ready: bool
    requires_execution_lock=True
    below_asymptote_shortcut=False

    def __init__(self,definition,temperature_K,*,execution_lock=None):
        # Bytes must still equal the installed scientific fingerprints.
        if (hashlib.sha256(definition.method_bytes).hexdigest()!=METHOD_SHA256
                or hashlib.sha256(definition.application_bytes).hexdigest()!=APPLICATION_SHA256):
            raise ValueError('unsealed Klippenstein definition')
        app=definition.application;t=float(temperature_K)
        if t not in app['temperatures_K']:raise ValueError('temperature is not in the immutable request')
        groups=tuple(tuple(v) for v in app['fragments']);order=np.array(sum(groups,()))
        pairs=app['forming_bond_pairs'];columns=np.array([groups[0].index(a)*len(groups[1])+groups[1].index(b) for a,b in pairs])
        boundaries=tuple(GeometricBoundary(f'inner_{inner:g}A_outer_{outer:g}bohr',inner,outer*BOHR_ANGSTROM)
            for inner in app['inner_distance_angstrom'] for outer in app['outer_distance_bohr'])
        radius=app['launch_radius_angstrom'][str(int(t))]
        if any(not 0<c.inner_angstrom<radius<c.outer_angstrom for c in boundaries):
            raise ValueError('geometric inner, launch and outer boundaries must be nested')
        primary=f"inner_{app['primary_inner_distance_angstrom']:g}A_outer_{app['primary_outer_distance_bohr']:g}bohr"
        ready=execution_lock is not None
        if ready:validate_execution_lock(execution_lock,definition)
        for array in (order,columns):array.flags.writeable=False
        values=dict(definition=definition,temperature_K=t,fragments=groups,atom_order=order,contact_columns=columns,
            nuclear_distance_count=len(groups[0])*len(groups[1]),launch_radius=radius,cases=boundaries,
            case_names=tuple(c.name for c in boundaries),primary=primary,potential_id=app['potential_id'],
            model_sha256=app['model_sha256'],protocol_id=digest(dict(method=METHOD_SHA256,application=APPLICATION_SHA256,temperature_K=t)),
            implementation_id=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),production_ready=ready)
        for name,value in values.items():object.__setattr__(self,name,value)

    def observations(self,geometries_angstrom,energies_hartree):
        xyz=np.asarray(geometries_angstrom,float);energy=np.atleast_1d(np.asarray(energies_hartree,float))
        if (xyz.ndim!=3 or xyz.shape[1:]!=(len(self.atom_order),3) or energy.shape!=(len(xyz),)
                or not np.isfinite(xyz).all() or not np.isfinite(energy).all()):
            raise ValueError('finite original-order Cartesian frames and conserved-energy observations required')
        a,b=map(np.asarray,self.fragments)
        distances=np.linalg.norm(xyz[:,a,None]-xyz[:,None,b],axis=-1).reshape(len(xyz),-1)
        return np.column_stack((energy,distances))

    def observation(self,xyz_angstrom,energy_hartree):
        return self.observations(np.asarray(xyz_angstrom)[None],[energy_hartree])[0]

    def candidate_masks(self,observations,*,geometries_angstrom=None):
        values=np.atleast_2d(np.asarray(observations,float))
        if (values.shape[1]!=1+self.nuclear_distance_count or not np.isfinite(values).all()
                or np.any(values[:,1:]<0)):
            raise ValueError('finite complete distance observations required')
        distance=values[:,1+self.contact_columns].min(1)
        inner=distance[:,None]<=np.array([c.inner_angstrom for c in self.cases])[None]
        forward=np.broadcast_to(distance[:,None]>=self.launch_radius,inner.shape)
        reverse=distance[:,None]>=np.array([c.outer_angstrom for c in self.cases])[None]
        if np.any(inner&(forward|reverse)):raise ValueError('inconsistent geometric boundaries')
        return inner,forward,reverse
