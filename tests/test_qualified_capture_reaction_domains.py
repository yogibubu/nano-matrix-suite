"""Qualified electronic capture retains the reaction-complete coordinate path."""
import hashlib
import json
import socket
from types import SimpleNamespace
import pytest


def _complete_validation(control_ids, model_sha256):
    count=1+len(control_ids)
    return dict(schema='matrix.architect.capture_validation_set.v1',
        model_sha256=model_sha256, retained_ids=['retained'], fit_configuration_ids=['retained'],
        validation_ids=control_ids, control_catalog_ids=control_ids.copy(),
        excluded_targets_used_for_fit=False, electronic_references_qualified=True,
        energy_unit='hartree', gradient_unit='hartree/bohr',
        observations=[[0.,0.] for _ in range(count)],
        predictions=[[1e-5,1e-5] for _ in range(count)])


def _request(tmp_path):
    inputs={}
    for key,content in {'model':'{}','qualification':'{}','coordinate_file':'frozen',
                        'reaction_contacts':'{"kind":"hydrogen-abstraction"}'}.items():
        file=tmp_path/key;file.write_text(content);inputs[key]=str(file)
    request=dict(schema='matrix.bane.qualified_capture_request.v1',compute_host=socket.getfqdn(),
        **inputs,input_sha256={key:hashlib.sha256(open(file,'rb').read()).hexdigest() for key,file in inputs.items()},
        output=str(tmp_path/'out'),checkpoint_directory=str(tmp_path/'cache'),
        radii_angstrom=[4.,5.],masses_amu=[1.,1.],temperatures_kelvin=[300.],
        engine=dict(batch_size=16,workers=1),support_check={},mode='canonical',quadrature={},
        energy_reference='frozen-fragment-zero')
    file=tmp_path/'request.json';file.write_text(json.dumps(request));return file,request


def test_reaction_input_digest_is_compulsory(tmp_path):
    from matrix_kinetics.qualified_capture import run_qualified_capture
    file,request=_request(tmp_path);del request['input_sha256']['reaction_contacts']
    file.write_text(json.dumps(request))
    with pytest.raises(ValueError,match='reaction contacts require a frozen digest'):
        run_qualified_capture(file)


def test_old_electronic_qualification_cannot_authorize_new_domains(tmp_path):
    from matrix_kinetics.qualified_capture import run_qualified_capture
    file,_=_request(tmp_path)
    with pytest.raises(ValueError,match='own frozen domain qualification'):
        run_qualified_capture(file)


def test_omitting_reaction_intent_cannot_bypass_complete_validation(tmp_path):
    from matrix_kinetics.qualified_capture import run_qualified_capture
    file,request=_request(tmp_path)
    del request['reaction_contacts']
    del request['input_sha256']['reaction_contacts']
    file.write_text(json.dumps(request))
    with pytest.raises(ValueError,match='complete-field E/G validation set'):
        run_qualified_capture(file)


def test_qualified_capture_compiles_and_reports_reaction_channels(tmp_path,monkeypatch):
    import matrix_architect.capture_protocol as protocol
    import matrix_architect.positive_completion as completion
    import matrix_chem
    import matrix_smith
    import matrix_oracle
    import matrix_kinetics
    from matrix_kinetics.qualified_capture import run_qualified_capture
    file,request=_request(tmp_path);seen={}
    evidence=tmp_path/'domain_evidence.json'
    evidence.write_text(json.dumps(dict(schema='matrix.vrc.acquired-reaction-domain-audit.v1',
        domain_extension_checks_pass=True,potential_id='qualified-field',coordinate_id='complete-sites',
        surface_support=dict(surface_support_pass=True,facets=[dict(surface=0,facet=0,radius_angstrom=4.)]),
        input_sha256=request['input_sha256'],electronic_coverage=dict(
            schema='matrix.architect.capture_electronic_coverage.v2',
            validation_set=_complete_validation(['control0','control1'],request['input_sha256']['model']),
            model_sha256=request['input_sha256']['model'],
            qualification_sha256=request['input_sha256']['qualification'],
            coordinate_id='complete-sites',channels={'CH':[
                dict(control_id=f'control{i}',radius_angstrom=r,excluded_from_fit=True,
                     electronic_reference_qualified=True,energy_error_hartree=-1e-5,
                     maximum_projected_gradient_error_hartree_per_bohr=1e-5)
                for i,r in enumerate((3.9,4.1))]}))))
    request['reaction_domain_qualification']=str(evidence)
    request['input_sha256']['reaction_domain_qualification']=hashlib.sha256(evidence.read_bytes()).hexdigest()
    file.write_text(json.dumps(request))
    field=SimpleNamespace(record={'shape_reference':{}},potential_id='qualified-field',implementation_id='owner')
    monkeypatch.setattr(protocol,'load_qualified_capture_field',lambda *args:(field,{}))
    monkeypatch.setattr(matrix_chem,'read_oracle_sonic_contract',lambda path:'stored-topology')
    monkeypatch.setattr(matrix_chem,'read_molecular_symmetry',
        lambda path:SimpleNamespace(operations=('stored-symmetry',)))
    monkeypatch.setattr(matrix_smith,'read_gic_definition_from_xyzin',lambda path:'stored-coordinates')
    def reaction(contract,intent):
        assert contract=='stored-topology' and intent['kind']=='hydrogen-abstraction'
        return 'all-reaction-sites'
    monkeypatch.setattr(matrix_oracle,'reaction_contacts_from_request',reaction)
    monkeypatch.setattr(completion.ForceCompatibleLowerEnvelope,'from_dict',lambda record:SimpleNamespace(floor=-.01))
    checker=SimpleNamespace(check_surface_support=lambda *args,**kw:{'surface_support_pass':True})
    channels={'CH':{'rates_cm3_molecule_s':[2.]},'OH':{'rates_cm3_molecule_s':[1.]}}
    def compile_binding(*args,**kwargs):
        seen.update(kwargs)
        return SimpleNamespace(coordinate_id='complete-sites',surfaces=[[SimpleNamespace(radius_angstrom=4.)]],provenance={'domain_partition':{'channels':['CH','OH']}},
            domain_partition=SimpleNamespace(channel_ids=['CH']),
            engine=lambda *args,**kwargs:checker,
            search=lambda *args,**kwargs:dict(pilot=[],production={},channel_statistics=channels,
                rates_cm3_molecule_s=[3.]))
    monkeypatch.setattr(matrix_kinetics,'compile_oracle_smith_surfaces',compile_binding)
    result=run_qualified_capture(file)
    assert seen['reaction_contacts']=='all-reaction-sites'
    assert seen['symmetry_operations']==('stored-symmetry',)
    assert result['channel_statistics']==channels
    assert result['domain_partition']['channels']==['CH','OH']
    assert result['new_electronic_jobs']==0
    # A completed quadrature must not bypass newly failing complete E/G evidence.
    support=json.loads(evidence.read_text())
    invalid=json.loads(evidence.read_text())
    invalid['electronic_coverage']['validation_set']['predictions'][-1][1]=.003
    evidence.write_text(json.dumps(invalid))
    request['input_sha256']['reaction_domain_qualification']=hashlib.sha256(evidence.read_bytes()).hexdigest()
    file.write_text(json.dumps(request))
    with pytest.raises(ValueError,match='thresholds'):
        run_qualified_capture(file)
    # A coordinate ID does not contain trial radii: their support evidence
    # must therefore be checked separately, even with an unchanged field.
    support['surface_support']['facets'][0]['radius_angstrom']=3.
    evidence.write_text(json.dumps(support))
    request['input_sha256']['reaction_domain_qualification']=hashlib.sha256(evidence.read_bytes()).hexdigest()
    request['output']=str(tmp_path/'wrong_radii')
    file.write_text(json.dumps(request))
    with pytest.raises(ValueError,match='exact surface radii'):
        run_qualified_capture(file)


def test_zaff_acquisition_and_domain_gate(tmp_path):
    from matrix_architect.capture_generation import (
        require_qualified_zaff_selection,
        verify_capture_electronic_domain,
    )
    with pytest.raises(ValueError, match="requires a qualified field"):
        require_qualified_zaff_selection({"field_sha256": "untested"}, tmp_path)
    require_qualified_zaff_selection({"selection_scope": "fixed reference geometry"}, tmp_path)
    records = [
        dict(control_id=f"control-{radius}", radius_angstrom=radius, excluded_from_fit=True,
             electronic_reference_qualified=True, energy_error_hartree=1e-5,
             maximum_projected_gradient_error_hartree_per_bohr=1e-5)
        for radius in (4.5, 5.0)
    ]
    evidence = dict(schema="matrix.architect.capture_electronic_coverage.v2",
                    validation_set=_complete_validation([r['control_id'] for r in records], 'model'),
                    model_sha256="model", qualification_sha256="qualification",
                    coordinate_id="coordinates", channels={"CH": records})
    identity = dict(model_sha256="model", qualification_sha256="qualification",
                    coordinate_id="coordinates")
    verify_capture_electronic_domain(evidence, required_radii={"CH": [4.7]}, **identity)
    with pytest.raises(ValueError, match="do not cover"):
        verify_capture_electronic_domain(evidence, required_radii={"CH": [3.0]}, **identity)
    records[0]["maximum_projected_gradient_error_hartree_per_bohr"] = 1.1e-4
    with pytest.raises(ValueError, match="electronic controls failed"):
        verify_capture_electronic_domain(evidence, required_radii={"CH": [4.7]}, **identity)
