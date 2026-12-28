#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>

#include <cmath>
#include <memory>

namespace {
constexpr int potential_flag = 1;
constexpr int gradient_flag = 2;
constexpr int hessian_flag = 4;
constexpr double two_over_sqrt_pi = 1.128379167095512574;

struct Decref {
    void operator()(PyArrayObject* value) const { Py_XDECREF(value); }
};

using Array = std::unique_ptr<PyArrayObject, Decref>;

Array points(PyObject* value) {
    Array result(reinterpret_cast<PyArrayObject*>(
        PyArray_FROM_OTF(value, NPY_DOUBLE, NPY_ARRAY_IN_ARRAY)));
    if (result && (PyArray_NDIM(result.get()) != 2 || PyArray_DIM(result.get(), 1) != 3)) {
        PyErr_SetString(PyExc_ValueError, "Cartesian points must have shape (n, 3)");
        return {};
    }
    return result;
}

double* data(const Array& array) {
    return array ? static_cast<double*>(PyArray_DATA(array.get())) : nullptr;
}

PyObject* components(PyObject*, PyObject* args) {
    PyObject *left_object, *right_object;
    double width;
    int mask;
    if (!PyArg_ParseTuple(args, "OOdi", &left_object, &right_object, &width, &mask)) {
        return nullptr;
    }
    if (!std::isfinite(width) || width <= 0 || mask < 1 || mask > 7) {
        PyErr_SetString(PyExc_ValueError, "Invalid Gaussian width or requested derivatives");
        return nullptr;
    }
    const auto left = points(left_object);
    const auto right = points(right_object);
    if (!left || !right) return nullptr;

    const npy_intp n = PyArray_DIM(left.get(), 0);
    const npy_intp m = PyArray_DIM(right.get(), 0);
    npy_intp dims[] = {n, m, 3, 3};
    Array potential((mask & potential_flag) ? reinterpret_cast<PyArrayObject*>(
        PyArray_SimpleNew(2, dims, NPY_DOUBLE)) : nullptr);
    Array gradient((mask & gradient_flag) ? reinterpret_cast<PyArrayObject*>(
        PyArray_SimpleNew(3, dims, NPY_DOUBLE)) : nullptr);
    Array hessian((mask & hessian_flag) ? reinterpret_cast<PyArrayObject*>(
        PyArray_SimpleNew(4, dims, NPY_DOUBLE)) : nullptr);
    if (((mask & potential_flag) && !potential) || ((mask & gradient_flag) && !gradient)
        || ((mask & hessian_flag) && !hessian)) return nullptr;
    const auto* x = data(left);
    const auto* y = data(right);
    auto* v = data(potential);
    auto* g = data(gradient);
    auto* h = data(hessian);
    const double inv_width = 1 / width;
    const double prefactor = two_over_sqrt_pi * inv_width;
    const double inv_width_sq = inv_width * inv_width;

    Py_BEGIN_ALLOW_THREADS
    for (npy_intp i = 0; i < n; ++i) {
        for (npy_intp j = 0; j < m; ++j) {
            const npy_intp index = i * m + j;
            const double dr[] = {x[3*i] - y[3*j], x[3*i+1] - y[3*j+1], x[3*i+2] - y[3*j+2]};
            const double r2 = dr[0]*dr[0] + dr[1]*dr[1] + dr[2]*dr[2];
            const double r = std::sqrt(r2);
            const double z = r * inv_width;
            const double z2 = z * z;
            const double coulomb = r == 0 ? prefactor : std::erf(z) / r;
            if (v) v[index] = coulomb;
            if (!g && !h) continue;
            double first, second;
            if (z < 0.02) {
                first = prefactor * inv_width_sq
                    * (-2./3 + z2*(2./5 + z2*(-1./7 + z2/27)));
                second = prefactor * inv_width_sq * inv_width_sq
                    * (4./5 + z2*(-4./7 + z2*2./9));
            } else {
                const double slope = prefactor * std::exp(-z2);
                first = (slope - coulomb) / r2;
                second = (-2*slope*inv_width_sq - 3*first) / r2;
            }
            for (int a = 0; a < 3; ++a) {
                if (g) g[3*index+a] = first * dr[a];
                if (h) {
                    for (int b = 0; b < 3; ++b) {
                        h[9*index+3*a+b] = second * dr[a] * dr[b] + (a == b ? first : 0);
                    }
                }
            }
        }
    }
    Py_END_ALLOW_THREADS

    Array* results[] = {&potential, &gradient, &hessian};
    PyObject* tuple = PyTuple_New(3);
    if (!tuple) return nullptr;
    for (int i = 0; i < 3; ++i) {
        PyObject* value = *results[i] ? reinterpret_cast<PyObject*>(results[i]->release())
                                     : Py_NewRef(Py_None);
        PyTuple_SET_ITEM(tuple, i, value);
    }
    return tuple;
}

// Coulomb blocks applied directly to interleaved real/imaginary amplitudes.
PyObject* apply_multipoles(PyObject*, PyObject* args) {
    PyObject *xyz_object, *vector_object;
    double rq, rmu, hardness;
    if (!PyArg_ParseTuple(args, "OOddd", &xyz_object, &vector_object, &rq, &rmu, &hardness))
        return nullptr;
    const auto xyz = points(xyz_object);
    const Array vector(reinterpret_cast<PyArrayObject*>(
        PyArray_FROM_OTF(vector_object, NPY_DOUBLE, NPY_ARRAY_IN_ARRAY)));
    if (!xyz || !vector) return nullptr;

    const npy_intp n = PyArray_DIM(xyz.get(), 0);
    if (PyArray_NDIM(vector.get()) != 2 || PyArray_DIM(vector.get(), 0) != 4*n
        || PyArray_DIM(vector.get(), 1) != 2 || !(rq > 0 && rmu > 0)) {
        PyErr_SetString(PyExc_ValueError, "Inconsistent optical multipole vector");
        return nullptr;
    }
    const npy_intp dims[] = {4*n, 2};
    const Array result(reinterpret_cast<PyArrayObject*>(PyArray_SimpleNew(2, dims, NPY_DOUBLE)));
    if (!result) return nullptr;
    const auto* coordinates = data(xyz);
    const auto* amplitude = data(vector);
    auto* response = data(result);
    const double iq = 1/(std::sqrt(2.)*rq);
    const double im = 1/(std::sqrt(2.)*rmu);
    const double ix = 1/std::hypot(rq, rmu);

    Py_BEGIN_ALLOW_THREADS
    for (npy_intp i = 0; i < n; ++i) {
        double charge[2] = {hardness*amplitude[2*i], hardness*amplitude[2*i+1]};
        double dipole[3][2] = {};
        for (npy_intp j = 0; j < n; ++j) {
            if (i == j) continue;
            const double r[] = {coordinates[3*i]-coordinates[3*j],
                                coordinates[3*i+1]-coordinates[3*j+1],
                                coordinates[3*i+2]-coordinates[3*j+2]};
            const double r2 = r[0]*r[0] + r[1]*r[1] + r[2]*r[2];
            const double d = std::sqrt(r2);
            const double inverse = 1/d;
            const double q = d*iq, m = d*im, x = d*ix;
            const double coulomb = q < 6 ? std::erf(q)*inverse : inverse;
            auto slopes = [&](double z, double width_inverse, double& first, double& second) {
                if (z >= 6) {
                    first = -inverse/r2;
                    second = -3*first/r2;
                    return;
                }
                const double prefactor = two_over_sqrt_pi*width_inverse;
                const double z2 = z*z;
                const double wi2 = width_inverse*width_inverse;
                if (z < .02) {
                    first = prefactor*wi2*(-2./3+z2*(2./5+z2*(-1./7+z2/27)));
                    second = prefactor*wi2*wi2*(4./5+z2*(-4./7+z2*2./9));
                    return;
                }
                const double slope = prefactor*std::exp(-z2);
                first = (slope-std::erf(z)*inverse)/r2;
                second = (-2*slope*wi2-3*first)/r2;
            };
            double mixed, unused, isotropic, anisotropic;
            slopes(x, ix, mixed, unused);
            slopes(m, im, isotropic, anisotropic);
            for (int c = 0; c < 2; ++c) {
                const double* u = amplitude + 2*(n+3*j)+c;
                const double qj = amplitude[2*j+c];
                const double radial = r[0]*u[0]+r[1]*u[2]+r[2]*u[4];
                charge[c] += coulomb*qj-mixed*radial;
                for (int k = 0; k < 3; ++k)
                    dipole[k][c] += (mixed*qj-anisotropic*radial)*r[k]-isotropic*u[2*k];
            }
        }
        for (int c = 0; c < 2; ++c) {
            response[2*i+c] = charge[c];
            for (int k = 0; k < 3; ++k) response[2*(n+3*i+k)+c] = dipole[k][c];
        }
    }
    Py_END_ALLOW_THREADS
    return reinterpret_cast<PyObject*>(result.get()
        ? Py_NewRef(reinterpret_cast<PyObject*>(result.get())) : nullptr);
}

PyObject* deformation(PyObject*, PyObject* args) {
    PyObject *target_object, *source_object;
    double ax, ay, az;
    if (!PyArg_ParseTuple(args, "OOddd", &target_object, &source_object, &ax, &ay, &az))
        return nullptr;
    const auto target = points(target_object);
    const auto source = points(source_object);
    if (!target || !source) return nullptr;
    if (!(ax > 0 && ay > 0 && az > 0)) {
        PyErr_SetString(PyExc_ValueError, "Ellipsoid axes must be positive");
        return nullptr;
    }
    const npy_intp n = PyArray_DIM(target.get(), 0);
    const npy_intp m = PyArray_DIM(source.get(), 0);
    npy_intp dims[] = {n, m};
    Array single(reinterpret_cast<PyArrayObject*>(PyArray_SimpleNew(2, dims, NPY_DOUBLE)));
    Array normal(reinterpret_cast<PyArrayObject*>(PyArray_SimpleNew(2, dims, NPY_DOUBLE)));
    if (!single || !normal) return nullptr;
    const auto* x = data(target);
    const auto* y = data(source);
    auto* s = data(single);
    auto* d = data(normal);
    const double volume = ax * ay * az;
    const double radius = std::cbrt(volume);
    bool coincident = false;

    Py_BEGIN_ALLOW_THREADS
    for (npy_intp i = 0; i < n; ++i) {
        for (npy_intp j = 0; j < m; ++j) {
            const double dx = x[3*i] - y[3*j];
            const double dy = x[3*i+1] - y[3*j+1];
            const double dz = x[3*i+2] - y[3*j+2];
            const double r2 = dx*dx + dy*dy + dz*dz;
            if (r2 == 0) {
                coincident = true;
                continue;
            }
            const double r = std::sqrt(r2);
            const double a2 = (ax*dx)*(ax*dx) + (ay*dy)*(ay*dy) + (az*dz)*(az*dz);
            const double a = std::sqrt(a2);
            s[i*m+j] = 1/a - 1/(radius*r);
            d[i*m+j] = 0.5 * (r2*volume/(a2*a) - 1/r);
        }
    }
    Py_END_ALLOW_THREADS
    if (coincident) {
        PyErr_SetString(PyExc_ValueError, "EPOC quadrature grids must not intersect");
        return nullptr;
    }
    PyObject* tuple = PyTuple_New(2);
    if (!tuple) return nullptr;
    PyTuple_SET_ITEM(tuple, 0, reinterpret_cast<PyObject*>(single.release()));
    PyTuple_SET_ITEM(tuple, 1, reinterpret_cast<PyObject*>(normal.release()));
    return tuple;
}

PyMethodDef methods[] = {
    {"gaussian_pairs", components, METH_VARARGS, "Evaluate selected Gaussian Coulomb derivatives."},
    {"apply_multipoles", apply_multipoles, METH_VARARGS, "Apply Gaussian Coulomb multipole blocks."},
    {"surface_deformation", deformation, METH_VARARGS, "Assemble deformation kernels on staggered grids."},
    {nullptr, nullptr, 0, nullptr}
};

PyModuleDef module = {PyModuleDef_HEAD_INIT, "_sers_native", nullptr, -1, methods};
}  // namespace

PyMODINIT_FUNC PyInit__sers_native() {
    import_array();
    return PyModule_Create(&module);
}
