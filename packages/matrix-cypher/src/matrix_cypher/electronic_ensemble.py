"""Cluster electronic observables already evaluated in a common PMM reference.

No electronic calculation or PMM evaluation belongs to this reducer. The same
absolute per-frame values can be reused for a different KeyMaker partition.
"""
import numpy as np


def anchor_cached_electronic_values(values, labels, representatives, anchors, *, weights=None):
    """Accurate centroid + PMM(member) - PMM(centroid), with physical weights.

    Return within-cluster population standard deviations, not standard errors.
    Representatives must be actual members whose absolute PMM values are cached.
    """
    v = np.asarray(values, float); lab = np.asarray(labels); rep = np.asarray(representatives)
    a = np.asarray(anchors, float)
    if (v.ndim != 2 or not len(v) or lab.shape != (len(v),) or rep.ndim != 1
            or lab.dtype.kind not in 'iu' or rep.dtype.kind not in 'iu'
            or a.shape != (len(rep), v.shape[1]) or not np.isfinite(v).all()
            or not np.isfinite(a).all() or np.any(rep < 0) or np.any(rep >= len(v))
            or not np.array_equal(np.unique(lab), np.arange(len(rep)))
            or not np.array_equal(lab[rep], np.arange(len(rep)))):
        raise ValueError('finite cached values, cluster members and identified sampled representatives required')
    w = np.full(len(v), 1./len(v)) if weights is None else np.asarray(weights, float)
    if (w.shape != (len(v),) or not np.isfinite(w).all() or np.any(w < 0)
            or not np.isclose(w.sum(), 1, atol=1e-12, rtol=0)):
        raise ValueError('normalized physical frame probabilities required')
    center = v[rep]
    delta = v-center[lab]
    result = a[lab]+delta
    population = np.bincount(lab, weights=w, minlength=len(rep))
    if np.any(population <= 0):
        raise ValueError('each cluster needs positive physical probability')
    mean, deviation, correction = [], [], []
    for k in range(len(rep)):
        mask = lab == k; wk = w[mask]/population[k]
        mu = np.einsum('i,ij->j', wk, result[mask])
        mean.append(mu)
        deviation.append(np.sqrt(np.einsum('i,ij->j', wk, (result[mask]-mu)**2)))
        correction.append(np.einsum('i,ij->j', wk, delta[mask]))
    return dict(values=result, fluctuations=delta, centroid_pmm_values=center,
                cluster_populations=population, cluster_means=np.array(mean),
                cluster_standard_deviations=np.array(deviation),
                cluster_mean_fluctuations=np.array(correction),
                centroid_only_mean=population @ a,
                corrected_mean=np.einsum('i,ij->j', w, result))
