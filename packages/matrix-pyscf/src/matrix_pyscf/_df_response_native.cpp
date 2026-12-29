#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <algorithm>
#include <climits>
#include <cstring>
#include <limits>
#include <new>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {
using Gemm = void (*)(char*, char*, int*, int*, int*, double*, double*, int*,
                     double*, int*, double*, double*, int*);
Gemm gemm = nullptr;

struct Buffer {
    Py_buffer value{};
    bool held = false;
    ~Buffer() { if (held) PyBuffer_Release(&value); }
    bool acquire(PyObject* object, bool writable = false) {
        if (PyObject_GetBuffer(object, &value, PyBUF_STRIDES | PyBUF_FORMAT
                              | (writable ? PyBUF_WRITABLE : 0)) < 0) return false;
        held = true;
        if (value.ndim != 3 || value.itemsize != sizeof(double)
            || !value.format || std::strcmp(value.format, "d")
            || !PyBuffer_IsContiguous(&value, 'C')) {
            PyErr_SetString(PyExc_ValueError, "Expected a contiguous real float64 rank-three buffer");
            return false;
        }
        for (int i = 0; i < 3; ++i) {
            if (value.shape[i] < 1 || value.shape[i] > INT_MAX) {
                PyErr_SetString(PyExc_ValueError, "DF exchange dimensions exceed the BLAS integer range");
                return false;
            }
        }
        return true;
    }
    double* data() const { return static_cast<double*>(value.buf); }
};

PyObject* exchange(PyObject*, PyObject* args) {
    PyObject *oo_object, *vv_object, *x_object, *out_object;
    int threads;
    if (!PyArg_ParseTuple(args, "OOOOi", &oo_object, &vv_object, &x_object,
                          &out_object, &threads)) return nullptr;
    Buffer oo, vv, x, out;
    if (!oo.acquire(oo_object) || !vv.acquire(vv_object) || !x.acquire(x_object)
        || !out.acquire(out_object, true)) return nullptr;
    const int np = static_cast<int>(oo.value.shape[0]);
    const int no = static_cast<int>(oo.value.shape[1]);
    const int nv = static_cast<int>(vv.value.shape[1]);
    const int batch = static_cast<int>(x.value.shape[0]);
    if (threads < 1 || oo.value.shape[2] != no || vv.value.shape[0] != np
        || vv.value.shape[2] != nv || x.value.shape[1] != no || x.value.shape[2] != nv
        || out.value.shape[0] != batch || out.value.shape[1] != no || out.value.shape[2] != nv) {
        PyErr_SetString(PyExc_ValueError, "Incompatible DF exchange buffers or thread budget");
        return nullptr;
    }
    threads = std::min(threads, np);
#ifndef _OPENMP
    threads = 1;
#endif
    const size_t size = static_cast<size_t>(no) * nv;
    if (size > std::numeric_limits<size_t>::max() / sizeof(double) / threads / batch) {
        PyErr_SetString(PyExc_OverflowError, "DF exchange scratch space overflow");
        return nullptr;
    }
    std::vector<double> partial, temporary;
    try {
        partial.assign(static_cast<size_t>(threads) * batch * size, 0.);
        temporary.resize(static_cast<size_t>(threads) * size);
    } catch (const std::bad_alloc&) { return PyErr_NoMemory(); }
    int used = 1;
    Py_BEGIN_ALLOW_THREADS
#ifdef _OPENMP
#pragma omp parallel num_threads(threads)
#endif
    {
        int thread = 0;
#ifdef _OPENMP
        thread = omp_get_thread_num();
#pragma omp single
        used = omp_get_num_threads();
#endif
        double* work = temporary.data() + static_cast<size_t>(thread) * size;
        double* sum = partial.data() + static_cast<size_t>(thread) * batch * size;
        char normal = 'N', transpose = 'T';
        int rows = nv, columns = no, inner_occ = no, inner_vir = nv;
        double one = 1., zero = 0.;
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (int p = 0; p < np; ++p) {
            double* occupied = oo.data() + static_cast<size_t>(p) * no * no;
            double* virtuals = vv.data() + static_cast<size_t>(p) * nv * nv;
            for (int b = 0; b < batch; ++b) {
                double* input = x.data() + static_cast<size_t>(b) * size;
                // Row-major O X, evaluated as X^T O^T by the existing BLAS.
                gemm(&normal, &normal, &rows, &columns, &inner_occ, &one,
                     input, &rows, occupied, &inner_occ, &zero, work, &rows);
                // Row-major (O X) V^T; no symmetry of V is assumed here.
                gemm(&transpose, &normal, &rows, &columns, &inner_vir, &one,
                     virtuals, &rows, work, &rows, &one,
                     sum + static_cast<size_t>(b) * size, &rows);
            }
        }
    }
    std::fill(out.data(), out.data() + static_cast<size_t>(batch) * size, 0.);
    // A fixed reduction order avoids scheduling-dependent summation.
    for (int thread = 0; thread < used; ++thread) {
        const double* sum = partial.data() + static_cast<size_t>(thread) * batch * size;
        for (size_t j = 0; j < static_cast<size_t>(batch) * size; ++j) out.data()[j] += sum[j];
    }
    Py_END_ALLOW_THREADS
    return PyLong_FromLong(used);
}

PyObject* crossed_exchange(PyObject*, PyObject* args) {
    PyObject *q_object, *x_object, *out_object;
    int threads;
    if (!PyArg_ParseTuple(args, "OOOi", &q_object, &x_object, &out_object,
                          &threads)) return nullptr;
    Buffer q, x, out;
    if (!q.acquire(q_object) || !x.acquire(x_object)
        || !out.acquire(out_object, true)) return nullptr;
    const int np = static_cast<int>(q.value.shape[0]);
    const int no = static_cast<int>(q.value.shape[1]);
    const int nv = static_cast<int>(q.value.shape[2]);
    const int batch = static_cast<int>(x.value.shape[0]);
    if (threads < 1 || x.value.shape[1] != no || x.value.shape[2] != nv
        || out.value.shape[0] != batch || out.value.shape[1] != no || out.value.shape[2] != nv) {
        PyErr_SetString(PyExc_ValueError, "Incompatible crossed exchange buffers or thread budget");
        return nullptr;
    }
    threads = std::min(threads, np);
#ifndef _OPENMP
    threads = 1;
#endif
    const size_t size = static_cast<size_t>(no) * nv;
    const size_t square = static_cast<size_t>(no) * no;
    const size_t maximum = std::numeric_limits<size_t>::max() / sizeof(double) / threads;
    if (size > maximum / batch || square > maximum) {
        PyErr_SetString(PyExc_OverflowError, "Crossed exchange scratch space overflow");
        return nullptr;
    }
    std::vector<double> partial, temporary;
    try {
        partial.assign(static_cast<size_t>(threads) * batch * size, 0.);
        temporary.resize(static_cast<size_t>(threads) * square);
    } catch (const std::bad_alloc&) { return PyErr_NoMemory(); }
    int used = 1;
    Py_BEGIN_ALLOW_THREADS
#ifdef _OPENMP
#pragma omp parallel num_threads(threads)
#endif
    {
        int thread = 0;
#ifdef _OPENMP
        thread = omp_get_thread_num();
#pragma omp single
        used = omp_get_num_threads();
#endif
        double* work = temporary.data() + static_cast<size_t>(thread) * square;
        double* sum = partial.data() + static_cast<size_t>(thread) * batch * size;
        char normal = 'N', transpose = 'T';
        int rows_occ = no, rows_vir = nv;
        double one = 1., zero = 0.;
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (int p = 0; p < np; ++p) {
            double* factor = q.data() + static_cast<size_t>(p) * size;
            for (int b = 0; b < batch; ++b) {
                double* input = x.data() + static_cast<size_t>(b) * size;
                // work=(Q X^T)^T=X Q^T in column-major storage.
                gemm(&transpose, &normal, &rows_occ, &rows_occ, &rows_vir, &one,
                     input, &rows_vir, factor, &rows_vir, &zero, work, &rows_occ);
                // (Q X^T Q)^T=Q^T work, accumulated per auxiliary worker.
                gemm(&normal, &normal, &rows_vir, &rows_occ, &rows_occ, &one,
                     factor, &rows_vir, work, &rows_occ, &one,
                     sum + static_cast<size_t>(b) * size, &rows_vir);
            }
        }
    }
    std::fill(out.data(), out.data() + static_cast<size_t>(batch) * size, 0.);
    for (int thread = 0; thread < used; ++thread) {
        const double* sum = partial.data() + static_cast<size_t>(thread) * batch * size;
        for (size_t j = 0; j < static_cast<size_t>(batch) * size; ++j) out.data()[j] += sum[j];
    }
    Py_END_ALLOW_THREADS
    return PyLong_FromLong(used);
}

PyObject* parallel_available(PyObject*, PyObject*) {
#ifdef _OPENMP
    Py_RETURN_TRUE;
#else
    Py_RETURN_FALSE;
#endif
}

PyMethodDef methods[] = {
    {"exchange", exchange, METH_VARARGS, "Apply exact fitted MO exchange using bounded thread-local buffers."},
    {"crossed_exchange", crossed_exchange, METH_VARARGS, "Apply exact crossed OV exchange using auxiliary-parallel BLAS."},
    {"parallel_available", parallel_available, METH_NOARGS, "Report OpenMP availability."},
    {nullptr, nullptr, 0, nullptr}
};
PyModuleDef module = {PyModuleDef_HEAD_INIT, "_df_response_native", nullptr, -1, methods};
}

PyMODINIT_FUNC PyInit__df_response_native() {
    PyObject* blas = PyImport_ImportModule("scipy.linalg.cython_blas");
    if (!blas) return nullptr;
    PyObject* api = PyObject_GetAttrString(blas, "__pyx_capi__");
    Py_DECREF(blas);
    if (!api) return nullptr;
    PyObject* capsule = PyDict_GetItemString(api, "dgemm");
    const char* name = capsule ? PyCapsule_GetName(capsule) : nullptr;
    constexpr const char* prefix = "void (char *, char *, int *, int *, int *,";
    if (!name || std::strncmp(name, prefix, std::strlen(prefix))) {
        Py_DECREF(api);
        PyErr_SetString(PyExc_ImportError, "The SciPy BLAS capsule does not provide the expected LP64 GEMM ABI");
        return nullptr;
    }
    gemm = reinterpret_cast<Gemm>(PyCapsule_GetPointer(capsule, name));
    if (!gemm) { Py_DECREF(api); return nullptr; }
    PyObject* result = PyModule_Create(&module);
    if (!result) { Py_DECREF(api); return nullptr; }
    if (PyModule_AddObject(result, "_blas_api", api) < 0) {
        Py_DECREF(api); Py_DECREF(result); return nullptr;
    }
    return result;
}
