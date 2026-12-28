// External adapter to the public, unmodified ME2D collision implementation.
// Before symmetrization, U[target*n + source] stores the probability.
#include "mesingle.h"
#include <algorithm>

extern "C" int me2d_probability(long long n, double *E, double *active_E,
    double *J, double *rho, double kT, double ye, double yj,
    double *inverse_ae, double *inverse_aj, double *output) {
  MESolver::max_array_size = 2LL * 1024 * 1024 * 1024;
  MESingle model;
  int status = model.init_dens(n);
  if (status < 0) return status;
  model.set_sa(rho, E, kT);
  model.set_prob(active_E, J, ye, yj, inverse_ae, inverse_aj, 0);
  status = model.normalize();
  if (status < 0) return status;
  std::copy(model.U, model.U + n*n, output);
  return 0;
}
