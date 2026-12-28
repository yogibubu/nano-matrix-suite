"""Lightweight arithmetic audit of the three published methyl doublets."""
import json
from math import sqrt
from pathlib import Path

root=Path(__file__).resolve().parent
calculation=json.loads((root/"comparison.json").read_text())
# Kolesnikova et al. (2018), Table 1. Units are MHz.
observed_a=(7976.421,12620.309,17211.683)
observed_e=(7975.949,12619.842,17211.179)
obs_minus_calc_a=(.003,-.012,.008)
obs_minus_calc_e=(.002,-.003,.000)
rows=[]
for i,line in enumerate(calculation["lines"]):
    measured=abs(observed_a[i]-observed_e[i])
    published_model=abs((observed_a[i]-obs_minus_calc_a[i])-(observed_e[i]-obs_minus_calc_e[i]))
    rows.append(dict(
        upper=line["upper"],lower=line["lower"],observed_A_MHz=observed_a[i],
        observed_E_MHz=observed_e[i],component_uncertainty_kHz=10.,
        measured_splitting_kHz=1000*measured,
        calculated_splitting_kHz=1000*line["splitting_MHz"],
        residual_kHz=1000*(line["splitting_MHz"]-measured),
        published_effective_model_splitting_kHz=1000*published_model,
        difference_to_published_model_kHz=1000*(line["splitting_MHz"]-published_model)))
total=sum(row["residual_kHz"]**2 for row in rows)
for row in rows:
    row["fraction_squared_error"]=row["residual_kHz"]**2/total
    row["residual_over_independent_uncertainty"]=row["residual_kHz"]/sqrt(200)
out=dict(source="Kolesnikova et al. 2018, A&A 619 A67, Table 1",
    DOI="10.1051/0004-6361/201833773",rows=rows,
    RMS_kHz=sqrt(total/3),independent_error_splitting_uncertainty_kHz=sqrt(200),
    assumption="A and E component errors independent; covariance is not supplied",
    covariance_formula="variance(delta)=u(A)^2+u(E)^2-2cov(A,E)",
    nominal_chi_squared_independent=total/200,
    mean_residual_kHz=sum(row["residual_kHz"] for row in rows)/3)
(root/"residual_audit.json").write_text(json.dumps(out,indent=2)+"\n")
print(json.dumps(out,indent=2))
