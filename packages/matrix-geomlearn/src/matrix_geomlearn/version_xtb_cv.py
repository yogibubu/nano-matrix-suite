"""Distance-independent Eq.14 fitted atomic sum, signed CV in angstrom.

Applied only to perceived covalent bonds. No Gaussian locality weight,
conjugation, hydrogen-bond correction, H-acid term or inverse iteration.
"""
import math

ALPHA_MILLIANGSTROM={'H':0.,'B':-2.14579821916234,'C':-1.568858963687482,
    'N':-1.159519468450236,'O':-.6738774591445151,'F':-.20071799163733228,
    'Al':-6.871317608814878,'Si':-4.15027961880849,'P':-3.4250957278614926,
    'S':-2.946513637153669,'Cl':-1.409888530357897}
SPECIFICATION = dict(version='cv-eq14-atomic-fitted119-w1-20261019',
    reference='A Continuous Transferable Core-Valence Geometry Correction, Eq.14 atomic sum; Table 4 operational 119-scan fit, H fixed to zero',
    doi='10.1021/acs.jctc.6c01401', model='Eq.14 fitted alpha_A + alpha_B, w=1',
    alpha_milliangstrom=ALPHA_MILLIANGSTROM,
    supporting_data_doi='10.1021/acs.jctc.6c01401.s001',
    supporting_zip_md5='05f36191385379ea08c7ad2b7cd1cc4c',
    calibration_n=119,calibration_mae_milliangstrom=.520404693650454,
    calibration_rmse_milliangstrom=.750023515224231,
    fit_uses_pcs2=False,weight=1.,distance_dependent=False,
    conjugation=False,hydrogen_bond=False,acid=False,
    target='r_PCS2 - CV_AB',prediction='r_xTB + delta_ML + CV_AB',angle_cv=0.)
ELEMENTS={'H':(1,.31,1),'B':(2,.84,3),'C':(2,.76,4),'N':(2,.71,5),
          'O':(2,.66,6),'F':(2,.57,7),'P':(3,1.07,5),'S':(3,1.05,6),'Cl':(3,1.02,7)}


def cv(a,b,r=None):
    """Signed pair constant; optional r is ignored by design for compatibility."""
    return .001*(ALPHA_MILLIANGSTROM[a]+ALPHA_MILLIANGSTROM[b])


def restore(a,b,de_cored):
    if not math.isfinite(de_cored) or de_cored<=0:raise ValueError('Invalid pre-CV distance')
    result=de_cored+cv(a,b)
    if result<=0:raise ValueError('Nonpositive CV-restored distance')
    return result


def restore_tensor(z,pairs,de_cored):
    import torch
    from geometry_refiner.chemistry import ELEMENTS as CHEM
    symbols={value[0]:key for key,value in CHEM.items()}
    offsets=torch.tensor([cv(symbols[int(z[i])],symbols[int(z[j])]) for i,j in pairs.tolist()],
                         dtype=torch.float64,device=de_cored.device)
    result=de_cored.double()+offsets
    if not torch.isfinite(result).all() or (result<=0).any():raise ValueError('Invalid CV-restored prediction')
    return result
