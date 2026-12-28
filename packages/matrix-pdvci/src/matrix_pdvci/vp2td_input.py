"""Explicit physical grades and reusable references from harmonic product operators."""
from __future__ import annotations
from pathlib import Path
from types import MappingProxyType
import json
import re
from math import prod
import numpy as np
from .algebraic import (AlgebraicVP2TDReference, BosonPolynomial, GradedBosonOperator,
                        algebraic_vp2td_reference, coordinate_terms)


def reference_from_product_operators(hamiltonian, properties=(), *, symmetry=None,
                                     resonance_window_cm=1e-8, progress=None,
                                     quadratic_grade=None, regularization_cm=0.,
                                     protected_stretch_modes=()):
    """Prepare a fixed harmonic reference, also for supplied local modes.

    Off-diagonal quadratic potential/kinetic couplings require an explicit
    grade (1 or 2). Their selected-space matrix elements are diagonalized
    variationally; the complement follows that grade. Diagonal quadratic
    changes require a revised harmonic reference and are never inferred.
    """
    if quadratic_grade is not None and (isinstance(quadratic_grade,bool) or quadratic_grade not in (1,2)):
        raise ValueError('quadratic_grade must be explicitly 1 or 2')
    modes = hamiltonian.modes
    frequencies = tuple(float(mode.metadata['frequency_cm']) for mode in modes)
    for mode, w in zip(modes, frequencies):
        if not np.allclose(mode.energies_cm, w*(np.arange(mode.dimension)+0.5), rtol=1e-12, atol=1e-9):
            raise ValueError('algebraic input requires harmonic reference spectra')
    characters = None
    if symmetry is not None:
        characters = np.asarray([c[1] for c in symmetry.modal_characters], dtype=int)
        if len(symmetry.property_characters) != len(properties):
            raise ValueError('each property needs its saved symmetry character')
    def expanded(term, expected_character):
        factors = []
        degree = 0
        character = np.ones(characters.shape[1], int) if characters is not None else None
        for i, word in term.factors:
            tokens = []
            for token in word.split('_'):
                match = re.fullmatch(r'([qp])(\d*)', token)
                if match is None:
                    raise ValueError(f'unsupported harmonic input operator {word!r}')
                tokens += [match[1]] * (int(match[2]) if match[2] else 1)
            if not tokens:
                continue
            factors.append((i, '_'.join(tokens)))
            degree += len(tokens)
            if character is not None:
                character *= characters[i] ** len(tokens)
        if character is not None and not np.array_equal(character, expected_character):
            return None
        return degree, (term.coefficient, tuple(factors))
    grades = {1: [], 2: []}
    h0 = np.zeros(len(modes), complex)
    for term in hamiltonian.terms:
        if any(word == 'h1d_cm' for _, word in term.factors):
            if len(term.factors) != 1:
                raise ValueError('harmonic reference terms must be separate one-mode operators')
            h0[term.factors[0][0]] += term.coefficient
            continue
        item = expanded(term, np.ones(characters.shape[1], int) if characters is not None else None)
        if item is None:
            continue
        degree, raw = item
        if degree == 3:
            grades[1].append(raw)
        elif degree == 2 and quadratic_grade is not None:
            if len({i for i,word in raw[1]})<2:
                raise ValueError('diagonal quadratic changes require a revised harmonic reference')
            grades[quadratic_grade].append(raw)
        elif degree in {0, 4}:
            grades[2].append(raw)
        else:
            raise ValueError(f'degree-{degree} term needs an explicit reference assignment')
    if not np.allclose(h0, 1., atol=1e-14, rtol=0):
        raise ValueError('Hamiltonian must contain each harmonic reference exactly once')
    if progress:
        progress('normal_ordering_h1', terms=len(grades[1]))
    h1 = coordinate_terms(len(modes), grades[1])
    if progress:
        progress('normal_ordering_h2', terms=len(grades[2]))
    h2 = coordinate_terms(len(modes), grades[2])
    props = {}
    for index, prop in enumerate(properties):
        if len(prop.modes) != len(modes) or any(a is not b for a,b in zip(prop.modes, modes)):
            raise ValueError('properties and Hamiltonian must use identical modal bases')
        pg = {0: [], 1: [], 2: []}
        wanted = np.asarray(symmetry.property_characters[index]) if characters is not None else None
        for term in prop.terms:
            item = expanded(term, wanted)
            if item is None:
                continue
            degree, raw = item
            if degree not in {0,1,2,3}:
                raise ValueError('property input requires explicit grades beyond cubic degree')
            pg[max(0, degree-1)].append(raw)
        props[f'mu_{index}'] = GradedBosonOperator(*(coordinate_terms(len(modes), pg[k]) for k in range(3)))
    if progress:
        progress('algebraic_reference', h1_monomials=len(h1.coefficients), h2_monomials=len(h2.coefficients))
    reference = algebraic_vp2td_reference(frequencies, h1, h2, properties=props,
                                      resonance_window_cm=resonance_window_cm, regularization_cm=regularization_cm)
    from .algebraic import protect_diagonal_stretches
    return protect_diagonal_stretches(reference, protected_stretch_modes)


def save_reference(path, reference, *, provenance=None, storage="compressed", include_native=False):
    """Atomically persist every grade, including factorized local supports."""
    from tempfile import NamedTemporaryFile
    from .archive import _array_digest
    if not isinstance(include_native,bool):raise ValueError('include_native must be boolean')
    if storage not in ('compressed','uncompressed','directory'):
        raise ValueError('storage must be compressed, uncompressed or directory')
    factorized=hasattr(reference,'local_energies_cm')
    mixed=hasattr(reference,'lam_energies_cm')
    arrays={}
    def store(name,polynomial):
        keys=tuple(polynomial.coefficients);dimension=getattr(polynomial,'sam_modes',polynomial.nmodes)
        arrays[name+'_alpha']=np.asarray([k[0] for k in keys],np.int64).reshape(len(keys),dimension)
        arrays[name+'_beta']=np.asarray([k[1] for k in keys],np.int64).reshape(len(keys),dimension)
        if factorized:
            support=np.full((len(keys),len(polynomial.finite_dimensions)),-1,np.int64)
            offsets=[0];blocks=[]
            for i,key in enumerate(keys):
                support[i,:len(key[2])]=key[2];value=polynomial.coefficients[key].ravel()
                blocks.append(value);offsets.append(offsets[-1]+value.size)
            arrays[name+'_support']=support;arrays[name+'_offsets']=np.asarray(offsets,np.int64)
            arrays[name+'_coefficient']=np.concatenate(blocks) if blocks else np.empty(0,complex)
        else:
            shape=(len(keys),reference.bare.zero.lam_dimension,reference.bare.zero.lam_dimension) if mixed else (len(keys),)
            arrays[name+'_coefficient']=np.asarray(list(polynomial.coefficients.values()),complex).reshape(shape)
    for label,operator in [('bare',reference.bare),('normal',reference.transformed)]:
        for grade,polynomial in enumerate(operator.components):store(f'{label}{grade}',polynomial)
    store('s1',reference.generator_first);store('s2',reference.generator_second)
    names=tuple(reference.bare_properties)
    for index,name in enumerate(names):
        for label,operators in [('prop',reference.properties),('rawprop',reference.bare_properties)]:
            for grade,polynomial in enumerate(operators[name].components):store(f'{label}{index}_{grade}',polynomial)
    native=None
    if include_native:
        from .native_reference import save_native
        native=save_native(reference,arrays)
    metadata=dict(format_version=3 if factorized else (2 if mixed else 1),
        frequencies_cm=reference.frequencies_cm,resonance_window_cm=reference.resonance_window_cm,
        preparation_seconds=reference.preparation_seconds,property_names=names,
        partition_signature=reference.partition_signature,provenance=provenance or {},array_sha256=_array_digest(arrays))
    if getattr(reference,"regularization_cm",0.):
        metadata["regularization_cm"]=reference.regularization_cm
    if getattr(reference, 'protected_stretch_modes', ()):
        metadata['protected_stretch_modes'] = reference.protected_stretch_modes
        metadata['diagonal_protection_version'] = reference.diagonal_protection_version
    if native is not None:metadata['native_coefficients']=native
    if factorized:
        metadata.update(reference_kind='sam-factorized-local',local_energies_cm=reference.local_energies_cm,
                        finite_dimensions=reference.bare.zero.finite_dimensions)
    elif mixed:metadata.update(reference_kind='sam-lam-matrix',lam_energies_cm=reference.lam_energies_cm,
                              variational_sam_modes=getattr(reference,'variational_sam_modes',()))
    if storage=='directory':
        # Compact exact occupations; numerical values retain their precision.
        for name,value in list(arrays.items()):
            if name.endswith(('_alpha','_beta')):
                maximum=int(np.max(value,initial=0))
                dtype=np.min_scalar_type(maximum)
                arrays[name]=value.astype(dtype)
        metadata['array_sha256']=_array_digest(arrays)
        _save_directory(path,arrays,metadata)
        return
    arrays['metadata_json']=np.asarray(json.dumps(metadata,sort_keys=True))
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temporary=None
    try:
        with NamedTemporaryFile(dir=path.parent,prefix=path.name+'.',suffix='.tmp',delete=False) as stream:
            temporary=Path(stream.name)
            (np.savez_compressed if storage=='compressed' else np.savez)(stream,**arrays)
        temporary.replace(path)
    finally:
        if temporary is not None:temporary.unlink(missing_ok=True)


def load_reference(path, *, properties=None, use_native=True, deferred=True):
    """Restore verified coefficients; directory arrays are read-only memory maps.

    properties=None restores all components. A selected subset has its own
    coefficient signature. Directory integrity checks cover loaded arrays;
    omitted properties are not read. Legacy NPZ archives are fully checked.
    """
    from .archive import _array_digest
    if not isinstance(use_native,bool) or not isinstance(deferred,bool):raise ValueError('use_native and deferred must be boolean')
    path=Path(path)
    if path.is_dir():
        meta,data,names=_load_directory(path,properties,use_native)
    else:
        with np.load(path,allow_pickle=False) as stored:
            meta=json.loads(str(stored['metadata_json']))
            data={name:np.array(stored[name]) for name in stored.files if name!='metadata_json'}
        if 'array_sha256' in meta and _array_digest(data)!=meta['array_sha256']:
            raise ValueError('reference archive checksum mismatch')
        names=_property_names(meta,properties)
    version=meta['format_version']
    if version not in (1,2,3):raise ValueError('unsupported algebraic reference archive')
    nmodes=len(meta['frequencies_cm']);mixed=version==2;factorized=version==3
    if (nmodes<1 and not factorized) or not np.all(np.isfinite(meta['frequencies_cm'])) or not np.isfinite(meta['resonance_window_cm']) or meta['resonance_window_cm']<0:
        raise ValueError('invalid saved reference levels or resonance window')
    if factorized:
        from .product_algebraic import ProductBosonPolynomial,ProductVP2TDReference
        if meta.get('reference_kind')!='sam-factorized-local':raise ValueError('unsupported factorized reference kind')
        dimensions=tuple(meta['finite_dimensions']);levels=tuple(tuple(e) for e in meta['local_energies_cm'])
        if not dimensions or any(not isinstance(d,int) or d<1 for d in dimensions) or any(not np.all(np.isfinite(e)) for e in levels):raise ValueError('invalid saved local dimensions or levels')
        if tuple(map(len,levels))!=dimensions:raise ValueError('local reference dimensions differ from saved levels')
    elif mixed:
        from .mixed_algebraic import MatrixBosonPolynomial,MixedVP2TDReference
        if meta.get('reference_kind')!='sam-lam-matrix':raise ValueError('unsupported mixed reference kind')
        if not meta['lam_energies_cm'] or not np.all(np.isfinite(meta['lam_energies_cm'])):raise ValueError('invalid saved LAM levels')
    native=meta.get('native_coefficients')
    from .native_reference import layout_signature
    lazy=(deferred and path.is_dir() and use_native and native is not None
          and native.get('producer_signature')==layout_signature()
          and set(names)==set(meta['property_names']))
    occupation_pool={}
    def occupation(row):
        key=row.dtype.str,row.tobytes()
        old=occupation_pool.get(key)
        if old is None:
            old=tuple(map(int,row));occupation_pool[key]=old
        return old
    def read(name,allow_lazy=True):
        alpha=data[name+'_alpha'];beta=data[name+'_beta'];values=data[name+'_coefficient']
        if (alpha.ndim!=2 or alpha.shape[1]!=nmodes or beta.shape!=alpha.shape
            or alpha.dtype.kind not in 'iu' or beta.dtype.kind not in 'iu'
            or np.any(alpha<0) or np.any(beta<0)):
            raise ValueError('invalid saved monomial dimensions')
        if not np.all(np.isfinite(values)):raise ValueError('coefficient values must be finite')
        coefficients={}
        def insert(key,value):
            if key in coefficients:raise ValueError('duplicate saved monomial')
            if np.any(value):coefficients[key]=value
        # Validated arrays are converted once. Shared occupation tuples avoid
        # repeated per-coordinate validation and duplicate large Python keys.
        def restored(cls,**attributes):
            polynomial=object.__new__(cls)
            for key,value in attributes.items():object.__setattr__(polynomial,key,value)
            object.__setattr__(polynomial,'coefficients',coefficients if hasattr(coefficients,'materialized') else MappingProxyType(coefficients))
            if use_native and meta.get('native_coefficients'):
                from .native_reference import restore_native
                restore_native(meta['native_coefficients'],data,name,polynomial)
            return polynomial
        if len(values)!=len(alpha) and not factorized:raise ValueError('coefficient count differs from monomials')
        if mixed and values.shape!=(len(alpha),len(meta['lam_energies_cm']),len(meta['lam_energies_cm'])):raise ValueError('invalid saved matrix coefficient dimensions')
        if not mixed and not factorized and values.ndim!=1:raise ValueError('invalid saved scalar coefficient dimensions')
        if lazy and allow_lazy:
            from .deferred_reference import DeferredCoefficients
            kind='product' if factorized else ('matrix' if mixed else 'scalar')
            extra=dict(support=data[name+'_support'],offsets=data[name+'_offsets'],dimensions=dimensions) if factorized else {}
            coefficients=DeferredCoefficients(lambda:read(name,False).coefficients,alpha,beta,values,kind=kind,**extra)
            if factorized:polynomial=restored(ProductBosonPolynomial,sam_modes=nmodes,finite_dimensions=dimensions)
            elif mixed:polynomial=restored(MatrixBosonPolynomial,sam_modes=nmodes,lam_dimension=len(meta['lam_energies_cm']))
            else:polynomial=restored(BosonPolynomial,nmodes=nmodes)
            # A readonly Mapping is required, without wrapping away its lazy methods.
            object.__setattr__(polynomial,'coefficients',coefficients)
            object.__setattr__(polynomial,'_occupation_diagonal',bool(np.array_equal(alpha,beta)))
            return polynomial
        if factorized:
            support=data[name+'_support'];offsets=data[name+'_offsets']
            if support.shape!=(len(alpha),len(dimensions)) or offsets.shape!=(len(alpha)+1,) or offsets[0]!=0 or offsets[-1]!=len(values) or np.any(np.diff(offsets)<0):raise ValueError('invalid factorized coefficient offsets')
            for i,(a,b) in enumerate(zip(alpha,beta)):
                axes=tuple(int(k) for k in support[i] if k>=0)
                if tuple(sorted(set(axes)))!=axes or any(k>=len(dimensions) for k in axes):raise ValueError('invalid saved local support')
                if not np.array_equal(support[i],np.array([*axes,*([-1]*(len(dimensions)-len(axes)))])):raise ValueError('invalid saved support padding')
                size=prod(dimensions[k] for k in axes)
                value=values[offsets[i]:offsets[i+1]].reshape(size,size);value.flags.writeable=False
                insert((occupation(a),occupation(b),axes),value)
            return restored(ProductBosonPolynomial,sam_modes=nmodes,finite_dimensions=dimensions)
        if len(values)!=len(alpha):raise ValueError('coefficient count differs from monomials')
        if mixed and values.shape!=(len(alpha),len(meta['lam_energies_cm']),len(meta['lam_energies_cm'])):raise ValueError('invalid saved matrix coefficient dimensions')
        if not mixed and values.ndim!=1:raise ValueError('invalid saved scalar coefficient dimensions')
        for a,b,c in zip(alpha,beta,values):
            value=np.asarray(c) if mixed else complex(c)
            if mixed:value.flags.writeable=False
            insert((occupation(a),occupation(b)),value)
        return restored(MatrixBosonPolynomial,sam_modes=nmodes,lam_dimension=len(meta['lam_energies_cm'])) if mixed else restored(BosonPolynomial,nmodes=nmodes)
    def graded(prefix):return GradedBosonOperator(*(read(f'{prefix}{r}') for r in range(3)))
    if factorized:constructor=ProductVP2TDReference;prefix=(tuple(meta['frequencies_cm']),levels)
    elif mixed:constructor=MixedVP2TDReference;prefix=(tuple(meta['frequencies_cm']),tuple(meta['lam_energies_cm']))
    else:constructor=AlgebraicVP2TDReference;prefix=(tuple(meta['frequencies_cm']),)
    extra={}
    if mixed:
        active=tuple(meta.get('variational_sam_modes',()))
        if tuple(sorted(set(active)))!=active or any(not isinstance(i,int) or i<0 or i>=nmodes for i in active):
            raise ValueError('Invalid saved variational SAM partition')
        extra['variational_sam_modes']=active
    reference=constructor(*prefix,graded('bare'),graded('normal'),read('s1'),read('s2'),
        MappingProxyType({name:graded(f'prop{i}_') for i,name in enumerate(meta['property_names']) if name in names}),
        meta['resonance_window_cm'],meta['preparation_seconds'],
        MappingProxyType({name:graded(f'rawprop{i}_') for i,name in enumerate(meta['property_names']) if name in names}),**extra)
    if meta.get("regularization_cm",0.):
        eta=meta["regularization_cm"]
        if mixed or factorized or not np.isfinite(eta) or eta < 0:
            raise ValueError("invalid scalar harmonic regularization metadata")
        object.__setattr__(reference,"regularization_cm",float(eta))
    if lazy:object.__setattr__(reference,'partition_signature',meta['partition_signature'])
    if meta.get('protected_stretch_modes'):
        protected = tuple(meta['protected_stretch_modes'])
        if tuple(sorted(set(protected))) != protected or any(type(i) is not int or not 0 <= i < nmodes for i in protected):
            raise ValueError('invalid saved protected stretching partition')
        object.__setattr__(reference, 'protected_stretch_modes', protected)
        version = meta.get('diagonal_protection_version', 'legacy-entire-matrix.v0')
        if version not in ('identity-split-bch.v1', 'legacy-entire-matrix.v0'):
            raise ValueError('unsupported saved diagonal stretching protection')
        object.__setattr__(reference, 'diagonal_protection_version', version)
    reference.generator_first._assert_adjoint(-1);reference.generator_second._assert_adjoint(-1)
    if set(names)==set(meta['property_names']) and reference.partition_signature!=meta['partition_signature']:raise ValueError('reference archive partition signature mismatch')
    return reference,meta['provenance']


def _property_names(meta,requested):
    names=meta['property_names']
    if len(set(names))!=len(names) or any(not isinstance(n,str) or not n for n in names):raise ValueError('invalid property names')
    if requested is None:return names
    if isinstance(requested,str):raise ValueError('properties must be a sequence of names')
    selected=tuple(requested)
    if len(set(selected))!=len(selected) or any(n not in names for n in selected):raise ValueError('unknown or duplicate property')
    return selected


def _metadata_digest(meta):
    import hashlib
    return hashlib.sha256(json.dumps(meta,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def _save_directory(path,arrays,meta):
    from tempfile import mkdtemp
    import shutil
    from .archive import _array_digest
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():raise FileExistsError('use a new directory for a mapped reference')
    temporary=Path(mkdtemp(dir=path.parent,prefix=path.name+'.'))
    try:
        meta=dict(meta,storage='pdvci-array-directory-v1',array_checksums={})
        for name,value in arrays.items():
            np.save(temporary/(name+'.npy'),value,allow_pickle=False)
            meta['array_checksums'][name]=_array_digest({name:value})
        meta['metadata_sha256']=_metadata_digest(meta)
        (temporary/'reference.json').write_text(json.dumps(meta,sort_keys=True))
        temporary.rename(path)
    finally:
        if temporary.exists():shutil.rmtree(temporary)


def _load_directory(path,properties,use_native=True):
    from .archive import _array_digest
    meta=json.loads((path/'reference.json').read_text());expected=meta.pop('metadata_sha256',None)
    if expected!=_metadata_digest(meta):raise ValueError('reference metadata checksum mismatch')
    if meta.get('storage')!='pdvci-array-directory-v1':raise ValueError('unsupported directory reference')
    names=_property_names(meta,properties)
    prefixes=['bare','normal','s1','s2']
    prefixes=[*(f'{p}{i}_' for p in ['prop','rawprop'] for i,n in enumerate(meta['property_names']) if n in names),*prefixes]
    data={};eager_remaining=8*1024**2
    for name,expected in meta['array_checksums'].items():
        if re.fullmatch(r'[A-Za-z0-9_]+',name) is None:raise ValueError('invalid reference array name')
        if not any(name.startswith(prefix) for prefix in prefixes):continue
        if not use_native and '_native_' in name:continue
        source=path/(name+'.npy');size=source.stat().st_size
        eager=size<=65536 and size<=eager_remaining
        value=np.load(source,mmap_mode=None if eager else 'r',allow_pickle=False)
        if eager:eager_remaining-=size
        value.flags.writeable=False
        if _array_digest({name:value})!=expected:raise ValueError('reference array checksum mismatch')
        data[name]=value
    return meta,data,names
