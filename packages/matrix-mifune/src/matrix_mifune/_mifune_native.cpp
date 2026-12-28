#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#define NPY_TARGET_VERSION NPY_1_24_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>

#include <algorithm>
#include <cmath>
#include <limits>

#ifdef _OPENMP
#include <omp.h>
#endif

#define MATRIX_STRINGIFY_DETAIL(value) #value
#define MATRIX_STRINGIFY(value) MATRIX_STRINGIFY_DETAIL(value)

namespace {

struct RigidInputs {
    PyArrayObject* quaternions = nullptr;
    PyArrayObject* body_coordinates = nullptr;
    PyArrayObject* offsets = nullptr;
    npy_intp bodies = 0;
    npy_intp atoms = 0;
};

void release_rigid(RigidInputs& input) {
    Py_XDECREF(input.quaternions);
    Py_XDECREF(input.body_coordinates);
    Py_XDECREF(input.offsets);
}

bool parse_points(PyObject* object, PyArrayObject*& array, const char* label) {
    array = reinterpret_cast<PyArrayObject*>(
        PyArray_FROM_OTF(object, NPY_DOUBLE, NPY_ARRAY_IN_ARRAY));
    if (array == nullptr) {
        return false;
    }
    if (PyArray_NDIM(array) != 2 || PyArray_DIM(array, 1) != 3) {
        PyErr_Format(PyExc_ValueError, "%s must have shape (N,3)", label);
        Py_DECREF(array);
        array = nullptr;
        return false;
    }
    const double* values = static_cast<const double*>(PyArray_DATA(array));
    for (npy_intp index = 0; index < PyArray_SIZE(array); ++index) {
        if (!std::isfinite(values[index])) {
            PyErr_Format(PyExc_ValueError, "%s must be finite", label);
            Py_DECREF(array);
            array = nullptr;
            return false;
        }
    }
    return true;
}

bool parse_rigid(
    PyObject* quaternions_object,
    PyObject* body_coordinates_object,
    PyObject* offsets_object,
    RigidInputs& out) {
    out.quaternions = reinterpret_cast<PyArrayObject*>(
        PyArray_FROM_OTF(quaternions_object, NPY_DOUBLE, NPY_ARRAY_IN_ARRAY));
    out.body_coordinates = reinterpret_cast<PyArrayObject*>(
        PyArray_FROM_OTF(body_coordinates_object, NPY_DOUBLE, NPY_ARRAY_IN_ARRAY));
    out.offsets = reinterpret_cast<PyArrayObject*>(
        PyArray_FROM_OTF(offsets_object, NPY_INTP, NPY_ARRAY_IN_ARRAY));
    if (out.quaternions == nullptr || out.body_coordinates == nullptr ||
        out.offsets == nullptr) {
        release_rigid(out);
        return false;
    }
    if (PyArray_NDIM(out.quaternions) != 2 ||
        PyArray_DIM(out.quaternions, 1) != 4 ||
        PyArray_NDIM(out.body_coordinates) != 2 ||
        PyArray_DIM(out.body_coordinates, 1) != 3 ||
        PyArray_NDIM(out.offsets) != 1) {
        PyErr_SetString(
            PyExc_ValueError,
            "native rigid arrays require shapes (B,4), (N,3), and (B+1,)");
        release_rigid(out);
        return false;
    }
    out.bodies = PyArray_DIM(out.quaternions, 0);
    out.atoms = PyArray_DIM(out.body_coordinates, 0);
    if (out.bodies < 1 || PyArray_DIM(out.offsets, 0) != out.bodies + 1) {
        PyErr_SetString(PyExc_ValueError, "native rigid body counts are inconsistent");
        release_rigid(out);
        return false;
    }
    const npy_intp* offsets =
        static_cast<const npy_intp*>(PyArray_DATA(out.offsets));
    if (offsets[0] != 0 || offsets[out.bodies] != out.atoms) {
        PyErr_SetString(PyExc_ValueError, "native rigid offsets are invalid");
        release_rigid(out);
        return false;
    }
    for (npy_intp body = 0; body < out.bodies; ++body) {
        if (offsets[body] >= offsets[body + 1]) {
            PyErr_SetString(PyExc_ValueError, "native rigid bodies may not be empty");
            release_rigid(out);
            return false;
        }
    }
    const double* q =
        static_cast<const double*>(PyArray_DATA(out.quaternions));
    const double* xyz =
        static_cast<const double*>(PyArray_DATA(out.body_coordinates));
    for (npy_intp index = 0; index < 4 * out.bodies; ++index) {
        if (!std::isfinite(q[index])) {
            PyErr_SetString(PyExc_ValueError, "native rigid quaternions must be finite");
            release_rigid(out);
            return false;
        }
    }
    for (npy_intp body = 0; body < out.bodies; ++body) {
        double norm2 = 0.0;
        for (int axis = 0; axis < 4; ++axis) {
            norm2 += q[4 * body + axis] * q[4 * body + axis];
        }
        if (!(norm2 > std::numeric_limits<double>::min())) {
            PyErr_SetString(PyExc_ValueError, "native rigid quaternions must be nonzero");
            release_rigid(out);
            return false;
        }
    }
    for (npy_intp index = 0; index < 3 * out.atoms; ++index) {
        if (!std::isfinite(xyz[index])) {
            PyErr_SetString(
                PyExc_ValueError, "native rigid body coordinates must be finite");
            release_rigid(out);
            return false;
        }
    }
    return true;
}

inline void rotation_matrix(const double* quaternion, double* rotation) {
    const double norm = std::sqrt(
        quaternion[0] * quaternion[0] + quaternion[1] * quaternion[1] +
        quaternion[2] * quaternion[2] + quaternion[3] * quaternion[3]);
    const double w = quaternion[0] / norm;
    const double x = quaternion[1] / norm;
    const double y = quaternion[2] / norm;
    const double z = quaternion[3] / norm;
    rotation[0] = 1.0 - 2.0 * (y * y + z * z);
    rotation[1] = 2.0 * (x * y - z * w);
    rotation[2] = 2.0 * (x * z + y * w);
    rotation[3] = 2.0 * (x * y + z * w);
    rotation[4] = 1.0 - 2.0 * (x * x + z * z);
    rotation[5] = 2.0 * (y * z - x * w);
    rotation[6] = 2.0 * (x * z - y * w);
    rotation[7] = 2.0 * (y * z + x * w);
    rotation[8] = 1.0 - 2.0 * (x * x + y * y);
}


// This is the scalar Python midpoint map, batched over independent bodies.
// Tolerance and iteration limit are intentionally identical to rigid.py.
inline void normalize_quaternion(double* q) {
    double n = std::sqrt(q[0]*q[0]+q[1]*q[1]+q[2]*q[2]+q[3]*q[3]);
    if (q[0] < 0.0) n = -n;
    for (int j=0; j<4; ++j) q[j] /= n;
}

bool advance_orientation(const double* q, const double* momentum,
                         const double* inertia, double dt, double* output) {
    double initial[4], updated[4], inverse[3];
    std::copy(q,q+4,initial); normalize_quaternion(initial);
    std::copy(initial,initial+4,updated);
    const double threshold = std::max(1.0, std::max({std::abs(inertia[0]),
        std::abs(inertia[1]),std::abs(inertia[2])}))*1.e-12;
    for (int j=0;j<3;++j) inverse[j]=inertia[j]>threshold ? 1.0/inertia[j] : 0.0;
    for (int iter=0;iter<20;++iter) {
        double midpoint[4], r[9], dot=0.0, body[3]={}, omega[3]={};
        for (int j=0;j<4;++j) dot+=initial[j]*updated[j];
        for (int j=0;j<4;++j) midpoint[j]=initial[j]+(dot>=0 ? updated[j] : -updated[j]);
        normalize_quaternion(midpoint); rotation_matrix(midpoint,r);
        for (int j=0;j<3;++j) {
            for (int k=0;k<3;++k) body[j]+=r[3*k+j]*momentum[k];
            body[j]*=inverse[j];
        }
        for (int j=0;j<3;++j) {
            for (int k=0;k<3;++k) omega[j]+=r[3*j+k]*body[k];
            omega[j]*=dt;
        }
        const double angle=std::sqrt(omega[0]*omega[0]+omega[1]*omega[1]+omega[2]*omega[2]);
        double dq[4];
        if (angle<1.e-14) {
            dq[0]=1.0-angle*angle/8.0;
            for (int j=0;j<3;++j) dq[j+1]=(0.5-angle*angle/48.0)*omega[j];
            normalize_quaternion(dq);
        } else {
            dq[0]=std::cos(angle/2.0);
            for (int j=0;j<3;++j) dq[j+1]=std::sin(angle/2.0)*omega[j]/angle;
        }
        double candidate[4] = {
            dq[0]*initial[0]-dq[1]*initial[1]-dq[2]*initial[2]-dq[3]*initial[3],
            dq[0]*initial[1]+dq[1]*initial[0]+dq[2]*initial[3]-dq[3]*initial[2],
            dq[0]*initial[2]-dq[1]*initial[3]+dq[2]*initial[0]+dq[3]*initial[1],
            dq[0]*initial[3]+dq[1]*initial[2]-dq[2]*initial[1]+dq[3]*initial[0]};
        normalize_quaternion(candidate);
        double error=0.0;
        for (int j=0;j<4;++j) {double d=candidate[j]-updated[j];error+=d*d;}
        if (std::sqrt(error)<=1.e-13) {
            std::copy(candidate,candidate+4,output);return true;
        }
        std::copy(candidate,candidate+4,updated);
    }
    return false;
}

PyObject* rigid_advance_orientations(PyObject*, PyObject* args) {
    PyObject *qo,*mo,*io,*mobileo; double dt;
    if (!PyArg_ParseTuple(args,"OOOOd",&qo,&mo,&io,&mobileo,&dt)) return nullptr;
    auto* q=reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(qo,NPY_DOUBLE,NPY_ARRAY_IN_ARRAY));
    auto* m=reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(mo,NPY_DOUBLE,NPY_ARRAY_IN_ARRAY));
    auto* inertia=reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(io,NPY_DOUBLE,NPY_ARRAY_IN_ARRAY));
    auto* mobile=reinterpret_cast<PyArrayObject*>(PyArray_FROM_OTF(mobileo,NPY_BOOL,NPY_ARRAY_IN_ARRAY));
    auto release=[&](){Py_XDECREF(q);Py_XDECREF(m);Py_XDECREF(inertia);Py_XDECREF(mobile);};
    if (!q||!m||!inertia||!mobile) {release();return nullptr;}
    if (PyArray_NDIM(q)!=2||PyArray_DIM(q,1)!=4||PyArray_NDIM(m)!=2||PyArray_DIM(m,1)!=3
        ||PyArray_NDIM(inertia)!=2||PyArray_DIM(inertia,1)!=3||PyArray_NDIM(mobile)!=1
        ||PyArray_DIM(m,0)!=PyArray_DIM(q,0)||PyArray_DIM(inertia,0)!=PyArray_DIM(q,0)
        ||PyArray_DIM(mobile,0)!=PyArray_DIM(q,0)||!std::isfinite(dt)) {
        PyErr_SetString(PyExc_ValueError,"invalid batched rigid orientation arrays or duration");
        release();return nullptr;
    }
    const npy_intp n=PyArray_DIM(q,0);
    const double* qp=static_cast<double*>(PyArray_DATA(q));
    const double* mp=static_cast<double*>(PyArray_DATA(m));
    const double* ip=static_cast<double*>(PyArray_DATA(inertia));
    const npy_bool* enabled=static_cast<npy_bool*>(PyArray_DATA(mobile));
    for (npy_intp b=0;b<n;++b) {
        double norm=0.0;
        for(int j=0;j<4;++j) {
            if(!std::isfinite(qp[4*b+j])) {PyErr_SetString(PyExc_ValueError,"nonfinite quaternion");release();return nullptr;}
            norm+=qp[4*b+j]*qp[4*b+j];
        }
        if(!(norm>std::numeric_limits<double>::min())||!std::isfinite(norm)) {
            PyErr_SetString(PyExc_ValueError,"invalid quaternion norm");release();return nullptr;
        }
        for(int j=0;j<3;++j) if(!std::isfinite(mp[3*b+j])||!std::isfinite(ip[3*b+j])||ip[3*b+j]<0) {
            PyErr_SetString(PyExc_ValueError,"invalid rigid momentum or inertia");release();return nullptr;
        }
    }
    auto* result=reinterpret_cast<PyArrayObject*>(PyArray_NewCopy(q,NPY_CORDER));
    if(!result) {release();return nullptr;}
    double* out=static_cast<double*>(PyArray_DATA(result));int failed=0;
    Py_BEGIN_ALLOW_THREADS
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(|:failed) if(n>=128)
#endif
    for(npy_intp b=0;b<n;++b) if(enabled[b]) {
        if(!advance_orientation(qp+4*b,mp+3*b,ip+3*b,dt,out+4*b)) failed=1;
    }
    Py_END_ALLOW_THREADS
    release();
    if(failed) {Py_DECREF(result);PyErr_SetString(PyExc_RuntimeError,"implicit quaternion midpoint failed to converge");return nullptr;}
    return reinterpret_cast<PyObject*>(result);
}

PyObject* rigid_atomic_coordinates(PyObject*, PyObject* args) {
    PyObject *centers_object, *quaternions_object, *body_object, *offsets_object;
    if (!PyArg_ParseTuple(
            args, "OOOO", &centers_object, &quaternions_object, &body_object,
            &offsets_object)) {
        return nullptr;
    }
    RigidInputs input;
    if (!parse_rigid(quaternions_object, body_object, offsets_object, input)) {
        return nullptr;
    }
    PyArrayObject* centers = nullptr;
    if (!parse_points(centers_object, centers, "rigid centers") ||
        PyArray_DIM(centers, 0) != input.bodies) {
        if (centers != nullptr && PyArray_DIM(centers, 0) != input.bodies) {
            PyErr_SetString(PyExc_ValueError, "rigid center count is inconsistent");
            Py_DECREF(centers);
        }
        release_rigid(input);
        return nullptr;
    }
    npy_intp dimensions[2] = {input.atoms, 3};
    PyArrayObject* result = reinterpret_cast<PyArrayObject*>(
        PyArray_SimpleNew(2, dimensions, NPY_DOUBLE));
    if (result == nullptr) {
        Py_DECREF(centers);
        release_rigid(input);
        return nullptr;
    }
    const double* center = static_cast<const double*>(PyArray_DATA(centers));
    const double* q =
        static_cast<const double*>(PyArray_DATA(input.quaternions));
    const double* body =
        static_cast<const double*>(PyArray_DATA(input.body_coordinates));
    const npy_intp* offsets =
        static_cast<const npy_intp*>(PyArray_DATA(input.offsets));
    double* output = static_cast<double*>(PyArray_DATA(result));
    Py_BEGIN_ALLOW_THREADS
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (input.bodies >= 128)
#endif
    for (npy_intp molecule = 0; molecule < input.bodies; ++molecule) {
        double rotation[9];
        rotation_matrix(q + 4 * molecule, rotation);
        for (npy_intp atom = offsets[molecule]; atom < offsets[molecule + 1]; ++atom) {
            const double x = body[3 * atom];
            const double y = body[3 * atom + 1];
            const double z = body[3 * atom + 2];
            output[3 * atom] =
                center[3 * molecule] + rotation[0] * x + rotation[1] * y +
                rotation[2] * z;
            output[3 * atom + 1] =
                center[3 * molecule + 1] + rotation[3] * x + rotation[4] * y +
                rotation[5] * z;
            output[3 * atom + 2] =
                center[3 * molecule + 2] + rotation[6] * x + rotation[7] * y +
                rotation[8] * z;
        }
    }
    Py_END_ALLOW_THREADS
    Py_DECREF(centers);
    release_rigid(input);
    return reinterpret_cast<PyObject*>(result);
}

PyObject* rigid_forces_and_torques(PyObject*, PyObject* args) {
    PyObject *quaternions_object, *body_object, *offsets_object, *gradient_object;
    if (!PyArg_ParseTuple(
            args, "OOOO", &quaternions_object, &body_object, &offsets_object,
            &gradient_object)) {
        return nullptr;
    }
    RigidInputs input;
    if (!parse_rigid(quaternions_object, body_object, offsets_object, input)) {
        return nullptr;
    }
    PyArrayObject* gradient = nullptr;
    if (!parse_points(gradient_object, gradient, "atomic gradient") ||
        PyArray_DIM(gradient, 0) != input.atoms) {
        if (gradient != nullptr && PyArray_DIM(gradient, 0) != input.atoms) {
            PyErr_SetString(PyExc_ValueError, "atomic gradient count is inconsistent");
            Py_DECREF(gradient);
        }
        release_rigid(input);
        return nullptr;
    }
    npy_intp dimensions[2] = {input.bodies, 3};
    PyArrayObject* forces = reinterpret_cast<PyArrayObject*>(
        PyArray_ZEROS(2, dimensions, NPY_DOUBLE, 0));
    PyArrayObject* torques = reinterpret_cast<PyArrayObject*>(
        PyArray_ZEROS(2, dimensions, NPY_DOUBLE, 0));
    if (forces == nullptr || torques == nullptr) {
        Py_XDECREF(forces);
        Py_XDECREF(torques);
        Py_DECREF(gradient);
        release_rigid(input);
        return nullptr;
    }
    const double* q =
        static_cast<const double*>(PyArray_DATA(input.quaternions));
    const double* body =
        static_cast<const double*>(PyArray_DATA(input.body_coordinates));
    const npy_intp* offsets =
        static_cast<const npy_intp*>(PyArray_DATA(input.offsets));
    const double* grad = static_cast<const double*>(PyArray_DATA(gradient));
    double* force = static_cast<double*>(PyArray_DATA(forces));
    double* torque = static_cast<double*>(PyArray_DATA(torques));
    Py_BEGIN_ALLOW_THREADS
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (input.bodies >= 128)
#endif
    for (npy_intp molecule = 0; molecule < input.bodies; ++molecule) {
        double rotation[9];
        rotation_matrix(q + 4 * molecule, rotation);
        for (npy_intp atom = offsets[molecule]; atom < offsets[molecule + 1]; ++atom) {
            const double x = body[3 * atom];
            const double y = body[3 * atom + 1];
            const double z = body[3 * atom + 2];
            const double rx = rotation[0] * x + rotation[1] * y + rotation[2] * z;
            const double ry = rotation[3] * x + rotation[4] * y + rotation[5] * z;
            const double rz = rotation[6] * x + rotation[7] * y + rotation[8] * z;
            const double fx = -grad[3 * atom];
            const double fy = -grad[3 * atom + 1];
            const double fz = -grad[3 * atom + 2];
            force[3 * molecule] += fx;
            force[3 * molecule + 1] += fy;
            force[3 * molecule + 2] += fz;
            torque[3 * molecule] += ry * fz - rz * fy;
            torque[3 * molecule + 1] += rz * fx - rx * fz;
            torque[3 * molecule + 2] += rx * fy - ry * fx;
        }
    }
    Py_END_ALLOW_THREADS
    Py_DECREF(gradient);
    release_rigid(input);
    return Py_BuildValue("NN", forces, torques);
}

PyObject* minimum_site_distance(PyObject*, PyObject* args) {
    PyObject *centers_object, *sites_object;
    if (!PyArg_ParseTuple(args, "OO", &centers_object, &sites_object)) {
        return nullptr;
    }
    PyArrayObject* centers = nullptr;
    PyArrayObject* sites = nullptr;
    if (!parse_points(centers_object, centers, "solvent centers") ||
        !parse_points(sites_object, sites, "solute sites")) {
        Py_XDECREF(centers);
        Py_XDECREF(sites);
        return nullptr;
    }
    const npy_intp center_count = PyArray_DIM(centers, 0);
    const npy_intp site_count = PyArray_DIM(sites, 0);
    if (site_count < 1) {
        PyErr_SetString(PyExc_ValueError, "at least one solute site is required");
        Py_DECREF(centers);
        Py_DECREF(sites);
        return nullptr;
    }
    npy_intp dimensions[1] = {center_count};
    PyArrayObject* result = reinterpret_cast<PyArrayObject*>(
        PyArray_SimpleNew(1, dimensions, NPY_DOUBLE));
    if (result == nullptr) {
        Py_DECREF(centers);
        Py_DECREF(sites);
        return nullptr;
    }
    const double* center = static_cast<const double*>(PyArray_DATA(centers));
    const double* site = static_cast<const double*>(PyArray_DATA(sites));
    double* distance = static_cast<double*>(PyArray_DATA(result));
    Py_BEGIN_ALLOW_THREADS
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (center_count >= 128)
#endif
    for (npy_intp molecule = 0; molecule < center_count; ++molecule) {
        double minimum2 = std::numeric_limits<double>::infinity();
        for (npy_intp atom = 0; atom < site_count; ++atom) {
            const double dx = center[3 * molecule] - site[3 * atom];
            const double dy = center[3 * molecule + 1] - site[3 * atom + 1];
            const double dz = center[3 * molecule + 2] - site[3 * atom + 2];
            minimum2 = std::min(minimum2, dx * dx + dy * dy + dz * dz);
        }
        distance[molecule] = std::sqrt(minimum2);
    }
    Py_END_ALLOW_THREADS
    Py_DECREF(centers);
    Py_DECREF(sites);
    return reinterpret_cast<PyObject*>(result);
}

PyObject* build_info(PyObject*, PyObject*) {
#if defined(__aarch64__) || defined(_M_ARM64)
    const char* architecture = "arm64";
#elif defined(__x86_64__) || defined(_M_X64)
    const char* architecture = "x86_64";
#else
    const char* architecture = "generic";
#endif
#if defined(__clang__)
    const char* compiler =
        "clang-" MATRIX_STRINGIFY(__clang_major__) "." MATRIX_STRINGIFY(__clang_minor__);
#elif defined(__GNUC__)
    const char* compiler =
        "gcc-" MATRIX_STRINGIFY(__GNUC__) "." MATRIX_STRINGIFY(__GNUC_MINOR__);
#elif defined(_MSC_VER)
    const char* compiler = "msvc-" MATRIX_STRINGIFY(_MSC_VER);
#else
    const char* compiler = "unknown";
#endif
#ifdef _OPENMP
    PyObject* openmp = Py_True;
    const int maximum_threads = omp_get_max_threads();
#else
    PyObject* openmp = Py_False;
    const int maximum_threads = 1;
#endif
    return Py_BuildValue(
        "{s:s,s:s,s:s,s:O,s:i,s:s}",
        "implementation", "cpp",
        "architecture", architecture,
        "compiler", compiler,
        "openmp", openmp,
        "maximum_threads", maximum_threads,
        "precision", "float64");
}

PyMethodDef methods[] = {
    {"rigid_advance_orientations", rigid_advance_orientations, METH_VARARGS,
     "Parallel original implicit-midpoint rigid rotations."},
    {"rigid_atomic_coordinates", rigid_atomic_coordinates, METH_VARARGS,
     "Reconstruct atomic coordinates from rigid-body coordinates."},
    {"rigid_forces_and_torques", rigid_forces_and_torques, METH_VARARGS,
     "Reduce atomic gradients to rigid-body forces and torques."},
    {"minimum_site_distance", minimum_site_distance, METH_VARARGS,
     "Minimum center-to-site Euclidean distances."},
    {"build_info", build_info, METH_NOARGS, "Describe this native build."},
    {nullptr, nullptr, 0, nullptr},
};

PyModuleDef module = {
    PyModuleDef_HEAD_INIT,
    "_mifune_native",
    "Portable compiled MIFUNE numerical kernels.",
    -1,
    methods,
};

}  // namespace

PyMODINIT_FUNC PyInit__mifune_native() {
    import_array();
    return PyModule_Create(&module);
}
