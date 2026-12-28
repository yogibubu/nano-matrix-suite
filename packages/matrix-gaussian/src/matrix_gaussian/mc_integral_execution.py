"""Select Gaussian's existing direct MC integral path without changing physics."""
import re


def _setting(route, option):
    values=[]
    for group in re.findall(r'\bIOp\s*\(([^()]*)\)',route,re.IGNORECASE):
        overlay=None
        for token in group.split(','):
            match=re.fullmatch(r'\s*(?:(\d+)\s*/\s*)?(\d+)\s*=\s*([+-]?\d+)\s*',token)
            if match is None:raise ValueError('unsupported explicit Gaussian IOp syntax')
            if match[1] is not None:overlay=int(match[1])
            if overlay is None:raise ValueError('Gaussian IOp requires an explicit overlay')
            if overlay==5 and int(match[2])==option:values.append(int(match[3]))
    if len(values)>1:raise ValueError(f'duplicate MC integral execution option 5/{option}')
    return values[0] if values else None


def native_direct_mc_route(route):
    """Set native 5/5=2 and 5/19=1; retain every other route option.

    L510 selects direct FoFJK contraction rather than the stored-AO-integral
    algorithm. These are execution controls, not density fitting, functional
    coefficients, integral cutoffs, CI settings or convergence tolerances.
    Explicit conflicting controls are rejected rather than overwritten.
    """
    if not re.search(r'\b(?:CAS|CASSCF)\s*(?:\(|=)',route,re.IGNORECASE):
        raise ValueError('native direct MC execution requires an explicit CAS route')
    additions=[]
    for option,value in ((5,2),(19,1)):
        found=_setting(route,option)
        if found is None:additions.append(f'5/{option}={value}')
        elif found!=value:raise ValueError(f'conflicting MC integral execution option 5/{option}')
    if not additions:return route
    controls=','.join(additions)
    if re.search(r'\bIOp\s*\(',route,re.IGNORECASE):
        return re.sub(r'\bIOp\s*\(','IOp('+controls+',',route,count=1,flags=re.IGNORECASE)
    return route+' IOp('+controls+')'


def validate_native_direct_mc_input(path):
    """Check the prepared MC route before either reuse or a new native launch.

    An embedding queue also prepares HF stages. Their execution is unaffected.
    An existing CAS input is never rewritten by this validation.
    """
    from .jobs import gaussian_input_routes
    for route in gaussian_input_routes(path):
        if re.search(r'\b(?:CAS|CASSCF)\s*(?:\(|=)',route,re.IGNORECASE):
            if _setting(route,5)!=2 or _setting(route,19)!=1:
                raise ValueError('prepared MC input does not select the native direct protocol')
