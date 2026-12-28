from pathlib import Path
import os,sys,importlib.util,json
import numpy as np
R=Path(os.environ['IA_CAMPAIGN_ROOT']);sys.path.insert(0,str(R))
import run_normal_parent_active as m
spec=importlib.util.spec_from_file_location('matrix_dvr.periodic_fields_snapshot',R/'normal_periodic_fields_owner.py');new=importlib.util.module_from_spec(spec);sys.modules[spec.name]=new;spec.loader.exec_module(new)
spec=importlib.util.spec_from_file_location('normal_reference_owner',R/'normal_reference_owner.py');geom=importlib.util.module_from_spec(spec);spec.loader.exec_module(geom)
out=R/'cartesian_normal_bath/predictive_hermite'
model=new.PeriodicQuadraticBath.from_dict(json.loads((out/'model.json').read_text()))
chart=m.RetainedBathInternalTreeChart.from_dict(json.loads((R/'global_angular_chart/retained_bath_continued_margin0p1.json').read_text()))
points=np.array([np.zeros(4),np.radians([10.,5.,-8.,-20.])]);v=model.evaluate(points,second=True);eye=np.eye(4)
rows=[]
for h in (1e-4,5e-5):
 error=0.
 for i in range(4):
  plus=model.evaluate(points+h*eye[i]);minus=model.evaluate(points-h*eye[i])
  error=max(error,float(abs((plus['response_first']-minus['response_first'])/(2*h)-v['response_second'][...,i]).max()))
 rows.append(dict(step=h,response_second_error=error))
def evaluate(q):
 j=chart.cartesian_jet(q);D=j['tangent'].reshape(9,3,21);DD=j['second'].reshape(9,3,21,21)
 f=m.cartesian_normal_frame(j['geometry_A'],D[:,:,4:],path_tangents=D[:,:,:4],transverse_first=DD[:,:,4:,:4])
 vv=model.evaluate(q[None],second=True);vv={k:x[0] for k,x in vv.items() if isinstance(x,np.ndarray)}
 first=geom.cartesian_mean_response_path(j['geometry_A'][None],D[:,:,:4][None],f['frame'][None],f['frame_first'][None],vv['response'][None],vv['response_first'][None])
 return j,D,DD,f,vv,first
j,D,DD,f,vv,first=evaluate(np.zeros(4))
ref=geom.cartesian_mean_reference_jet(j['geometry_A'],D[:,:,:4],DD[:,:,:4,:4],f['frame'],f['frame_first'],vv)
for h in (1e-4,5e-5):
 err1=err2=0.
 for i in range(4):
  p=evaluate(h*eye[i])[-1];n=evaluate(-h*eye[i])[-1]
  err1=max(err1,float(abs((p['geometry'][0]-n['geometry'][0])/(2*h)-ref['first'][:,:,i]).max()))
  err2=max(err2,float(abs((p['active_first'][0]-n['active_first'][0])/(2*h)-ref['second'][:,:,:4,i]).max()))
 rows.append(dict(step=h,mean_geometry_first_error=err1,mean_geometry_second_error=err2))
report=dict(new_QM=0,scientific_reference_derivative_audit=rows)
(out/'reference_jet_audit.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report))

