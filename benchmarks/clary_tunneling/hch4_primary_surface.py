"""Frozen finite CBE two-primary source: breaking CH and forming HH bonds.

The CH3 spectator geometry follows the archived C3v path via a bounded
analytic geometry function. This defines a stated reduced-dimensional
surface; it does not claim the remaining molecular degrees are completed.
"""
import ctypes,json,hashlib
from dataclasses import dataclass
import numpy as np
from qualify_pas_hch4 import ROOT,REPORT,MASSES,CM_KCAL
from qualify_public_pes import SOURCE,EH_KCAL,methane_xyz
from matrix_dvr.asymptotic_surface import AsymptoticBarrierSurface
from matrix_dvr.analytic_surface import POLICY_ID,POLICY_SHA256
DIRECTORY=REPORT/'hch4_coupled_primary'


@dataclass
class Geometry:
    chart: object
    coefficients: np.ndarray
    left: np.ndarray
    right: np.ndarray
    kernels: tuple = ()

    def parameters(self,q,derivative=False):
        if derivative:
            switch,basis=self.chart.derivative_design(q)
            value=np.asarray(switch)[...,None]*(self.right-self.left)+basis@self.coefficients
        else:
            switch,basis=self.chart.design(q)
            value=self.left+np.asarray(switch)[...,None]*(self.right-self.left)+basis@self.coefficients
        value=np.asarray(value).reshape(np.shape(q)+(2,))
        if self.kernels:
            correction=np.column_stack([kernel.evaluate(np.asarray(q).reshape(-1,1),derivative=(int(derivative),)) for kernel in self.kernels])
            value=value+correction.reshape(np.shape(q)+(2,))
        return value

    def xyz(self,q,v):
        rho,sigma=np.asarray(self.parameters(q)).reshape(2)
        u=np.sqrt(q*q+1.4**2)+v+.7
        r1=(u-q)/2;r2=(u+q)/2
        return methane_xyz([r1,r2,np.hypot(rho,sigma),np.arctan2(rho,sigma)])

    def derivatives_qv(self,q,v):
        self.parameters(q).reshape(2);dpars=self.parameters(q,True).reshape(2)
        a=q/np.sqrt(q*q+1.4**2)
        J=np.zeros((6,3,2));J[0,2]=[(a-1)/2,.5];J[5,2]=[a,1.]
        angles=np.arange(3)*2*np.pi/3
        J[2:5,0,0]=dpars[0]*np.cos(angles);J[2:5,1,0]=dpars[0]*np.sin(angles);J[2:5,2,0]=dpars[1]
        return J


def prepare_geometry(*,return_observations=False):
    plan=json.loads((REPORT/'hch4_frozen_asymptotic_fit/functional_fit_plan.json').read_text())
    rows=json.loads((REPORT/'hch4_smith_variational_path.json').read_text())['points']
    selected=[min(rows,key=lambda r:abs(r['arc_A_sqrt_amu']-s)) for s in plan['coordinates_A_sqrt_amu']]
    data=[];slope=[]
    for row in selected:
        xyz=np.array(row['xyz_A']);vel=np.array(row['tangent']).reshape(6,3)/np.sqrt(MASSES)[:,None]
        delta=xyz[0]-xyz[1];length=np.linalg.norm(delta);axis=delta/length
        relative=xyz[2:5]-xyz[1];relative_velocity=vel[2:5]-vel[1]
        dl=(vel[0]-vel[1])@axis;da=((vel[0]-vel[1])-axis*dl)/length
        sigma=relative@axis;dsigma=relative_velocity@axis+relative@da
        rho=np.sqrt(np.sum(relative**2,axis=1)-sigma*sigma)
        drho=(np.sum(relative*relative_velocity,axis=1)-sigma*dsigma)/rho
        hh=xyz[5]-xyz[0];dq=(vel[5]-vel[0])@hh/np.linalg.norm(hh)-dl
        data.append([rho.mean(),sigma.mean()]);slope.append([drho.mean()/dq,dsigma.mean()/dq])
    product=np.array(json.loads((REPORT/'hch4_cvt_sct_rates.json').read_text())['fragment_thresholds']['product_geometry_A'])
    react=np.array(json.loads((ROOT/'docs/papers/figures/sct_sctst/molecular_figure_provenance.json').read_text())['methane_minimum_xyz_A'])
    left=np.array([np.linalg.norm(product[2,:2]),product[2,2]]);right=np.array([np.linalg.norm(react[2,:2]),react[2,2]])
    model=json.loads((REPORT/'hch4_frozen_asymptotic_fit/fit_report.json').read_text())['model']
    q=np.array(plan['fit_coordinates']);data=np.array(data);slope=np.array(slope)
    chart=AsymptoticBarrierSurface(np.zeros(15),model['center'],model['inverse_length'],0.,1.,tuple(q[[0,-1]]),model['asymmetry'])
    switch,basis=chart.design(q);dswitch,dbasis=chart.derivative_design(q)
    c=np.linalg.lstsq(np.vstack([basis,.1*dbasis]),np.vstack([data-left-switch[:,None]*(right-left),.1*(slope-dswitch[:,None]*(right-left))]),rcond=1e-12)[0]
    geom=Geometry(chart,c,left,right)
    control=dict(maximum_geometry_residual_A=float(np.max(abs(geom.parameters(q)-data))),
        sampled_geometry='same thirty archived C3v IRC geometries',degree=14,
        left_parameters_A=left.tolist(),right_parameters_A=right.tolist())
    return (geom,q,control,data,slope) if return_observations else (geom,q,control)


def native_function():
    library=REPORT/'hch4_frozen_asymptotic_fit/native_gradient/cbe_native_gradient.dylib'
    lib=ctypes.CDLL(str(library));fn=lib.matrix_cbe_gradient
    array=np.ctypeslib.ndpointer(dtype=np.float64,flags='F_CONTIGUOUS')
    fn.argtypes=[ctypes.c_int,array,ctypes.POINTER(ctypes.c_double),array]
    def call(x):
        xyz=np.asfortranarray(x);g=np.zeros_like(xyz,order='F');e=ctypes.c_double()
        fn(6,xyz,ctypes.byref(e),g)
        return e.value*EH_KCAL*CM_KCAL,g*EH_KCAL*CM_KCAL
    return call


def acquire_frozen():
    DIRECTORY.mkdir(exist_ok=True);geometry,q,geometry_control=prepare_geometry()
    # Thirty frozen longitudinal nodes; 31 transverse nodes chosen once in a
    # Morse coordinate. Independent 20/25 A fragment checks are budgeted too.
    z=(1+np.cos(np.linspace(np.pi,0,31)))/2
    v=-np.log(np.exp(-5.4)+z*(1-np.exp(-5.4)))+.1
    v=np.sort(v)
    plan=dict(schema='matrix.hch4.coupled_primary_frozen_plan.v1',protocol_id=POLICY_ID,
        policy_sha256=POLICY_SHA256,source_sha256=hashlib.sha256((SOURCE/'ch52008.f').read_bytes()).hexdigest(),
        state_identity='CBE2009 electronic doublet; C3v two-primary valley',
        coordinates=dict(q_A=q.tolist(),v_A=v.tolist(),q_definition='rHH-rCH',
            v_definition='rHH+rCH-sqrt(q^2+1.4^2)-0.7'),
        primary_modes=[0,8],source_function_evaluation_budget=len(q)*len(v)+4*len(v),
        new_electronic_structure_jobs=0,adaptive_acquisition=False,
        q_validation_indices=[3,7,11,16,20,25],v_validation_indices=list(range(2,30,3)),
        geometry_control=geometry_control)
    file=DIRECTORY/'sample_plan.json'
    if file.exists():
        if json.loads(file.read_text())!=plan:raise ValueError('frozen primary source plan identity changed')
    else:file.write_text(json.dumps(plan,indent=2)+'\n')
    artifact=DIRECTORY/'frozen_source.npz'
    if artifact.exists():return artifact
    source=native_function();reference=json.loads((REPORT/'public_pes_stationary_checks.json').read_text())['models']['H_CH4']['reactant_energy_kcal']*CM_KCAL
    energy=np.zeros((len(q),len(v)));derivative=energy.copy();asym=np.zeros((2,2,len(v)))
    for i,s in enumerate(q):
        for j,t in enumerate(v):
            value,g=source(geometry.xyz(s,t));energy[i,j]=value-reference
            derivative[i,j]=np.sum(g*geometry.derivatives_qv(s,t)[:,:,0])
    for k,sep in enumerate([20.,25.]):
        for side,pars in enumerate([geometry.left,geometry.right]):
            for j,t in enumerate(v):
                r=.35+t/2
                lengths=[sep,r] if side==0 else [r,sep]
                xyz=methane_xyz([*lengths,np.hypot(*pars),np.arctan2(*pars)])
                asym[k,side,j]=source(xyz)[0]-reference
    np.savez_compressed(artifact,q_A=q,v_A=v,potential_cm=energy,q_derivative_cm_per_A=derivative,
        left_cm=asym[-1,0],right_cm=asym[-1,1],asymptote_separation_difference_cm=asym[1]-asym[0],
        geometry_coefficients=geometry.coefficients,geometry_left=geometry.left,geometry_right=geometry.right,
        source_sha256=plan['source_sha256'])
    print('frozen source',energy.shape,'calls',plan['source_function_evaluation_budget'],
        'asym separation control',np.max(abs(asym[1]-asym[0])),geometry_control,flush=True)
    return artifact


if __name__=='__main__':acquire_frozen()
