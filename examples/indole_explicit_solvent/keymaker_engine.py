"""Published indole/TIP3P-FB field adapter for the existing KEYMAKER MD bridge."""
from __future__ import annotations

import inspect
import json
from pathlib import Path
import numpy as np
from fixed_indole_water import FixedIndoleWater
from prepare import sha


class QualifiedIndoleField(FixedIndoleWater):
    def configure_keymaker_simulation(self, *, request, boundary):
        from matrix_epoc.boundary import boundary_signature
        from matrix_gui.owner_engines.owner_bridge import ENGINE_ACK_SCHEMA
        np.testing.assert_allclose(boundary['semiaxes_bohr'], self.water.semiaxes_bohr, atol=1e-12, rtol=0)
        np.testing.assert_array_equal(boundary['rotation'], np.eye(3))
        assert boundary['dielectric']==78.4
        wall=boundary['wall']
        assert wall['wall_height_kcal_per_mol']==25. and wall['decay_per_angstrom']==3. and wall['layer_depth_angstrom']==1.5
        assert boundary['packing']['solute_body_indices']==[0]
        return dict(schema=ENGINE_ACK_SCHEMA,owner='MIFUNE',boundary_signature=boundary_signature(boundary),
                    mean_field_potential_factory=boundary['mean_field_potential']['factory'],
                    strictly_repulsive=True,analytic_gradient=True,
                    additional_density_confinement='native published TIP3P-FB UvdW',
                    electrostatic_backend=self.water.electrostatics.selected_backend)


def build_engine(settings):
    import matrix_mifune.rigid as rigid
    import matrix_mifune.gpu as gpu
    import matrix_mifune.zaff_water as water_owner
    import matrix_zaff.nonbonded as nonbonded_owner
    from matrix_mifune import _mifune_native
    qpath=Path(settings['qualification']);q=json.loads(qpath.read_text())
    assert q['status']=='PASS'
    assert q['parameters_sha256']==sha(settings['parameters'])
    assert q['prepared_sha256']==sha(Path(settings['prepared'])/'prepared.json')
    assert q['source_sha256']['evaluator']==sha(inspect.getsourcefile(FixedIndoleWater))
    assert q['source_sha256']['rigid']==sha(inspect.getsourcefile(rigid))
    assert q['source_sha256']['gpu']==sha(inspect.getsourcefile(gpu))
    assert q['source_sha256']['water']==sha(inspect.getsourcefile(water_owner))
    assert q['source_sha256']['nonbonded']==sha(inspect.getsourcefile(nonbonded_owner))
    assert q['source_sha256']['extension']==sha(_mifune_native.__file__)
    passed=next(r for r in q['replicas'] if r['replica']==settings['replica'])
    assert passed['status']=='PASS' and passed['bitwise_stochastic_restart']
    assert settings['electrostatic_backend']==q['backend']
    assert passed['water_count']==settings['water_count']
    return QualifiedIndoleField(json.loads(Path(settings['parameters']).read_text()),
        settings['axes_angstrom'],settings['water_count'],electrostatic_backend=settings['electrostatic_backend'])
