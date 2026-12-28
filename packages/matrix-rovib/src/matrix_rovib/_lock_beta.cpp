// Principal Watson quartic vibration–rotation coefficients for LOCK.
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <vector>

namespace {
using Integer = std::int64_t;
using Complex = std::complex<double>;

// Packed force fields and derivative arrays retain the public API's
// column-major storage and one-based mode/axis ordering.
template<class T, std::size_t Rank>
class ArrayView {
public:
    ArrayView(T* data, std::array<Integer, Rank> sizes, std::array<Integer, Rank> lower)
        : data_(data), lower_(lower)
    {
        strides_[0] = 1;
        for (std::size_t axis = 1; axis < Rank; ++axis)
            strides_[axis] = strides_[axis - 1] * sizes[axis - 1];
    }

    template<class... Indices>
    T& operator()(Indices... indices) const
    {
        static_assert(sizeof...(indices) == Rank);
        const std::array<Integer, Rank> positions{indices...};
        Integer offset = 0;
        for (std::size_t axis = 0; axis < Rank; ++axis)
            offset += (positions[axis] - lower_[axis]) * strides_[axis];
        return data_[offset];
    }

    T* data() const { return data_; }

private:
    T* data_;
    std::array<Integer, Rank> lower_;
    std::array<Integer, Rank> strides_{};
};

template<class T> T square(T x) { return x * x; }
template<class T> T cube(T x) { return x * x * x; }
template<class T> T fourth(T x) { return square(square(x)); }
Integer remainder(Integer a, Integer b) { return a % b; }
Integer bit_and(Integer a, Integer b) { return a & b; }
bool bit_test(Integer value, Integer bit) { return (value & (Integer{1} << bit)) != 0; }

void adiabatic_beta(Integer n, Integer nt, Integer* target_data, Integer ired, double* w_data,
    double* b_data, double* f3_data, double* f4_data, double* z_data, double* b1_data,
    double* b2_data, double* b3_data, double* beta_data, Integer& ierr);
void angular_selectors(double* b_data, Integer ired, double* wt_data, Integer& ierr);
void harmonic_rotational_beta(Integer n, Integer nt, Integer* target_data, Integer ired,
    double* w_data, double* b_data, double* z_data, double* b1_data, double* beta_data, Integer& ierr);
void contract_mixed_axes(double* b_data, double* wt_data, double* m_data, double* z_data, double* v_data);
void mixed_force_coriolis_beta(Integer n, Integer nt, Integer* target_data, Integer ired,
    double* w_data, double* b_data, double* f3_data, double* z_data, double* b1_data, double* b2_data,
    double* beta_data, Integer& ierr);
void asymmetric_beta(Integer n, Integer nt, Integer* target_data, Integer ired, double* w_data,
    double* b_data, double* f3_data, double* f4_data, double* z_data, double* b1_data,
    double* b2_data, double* b3_data, double* beta_data, double* parts_data, Integer& ierr);
void normal_field_derivatives(Integer na, Integer n, Integer* axes_data, double* mass_data,
    double* crd_data, double* evec_data, double* w_data, double kin, double xscal, double* b_data,
    double* z_data, double* m1_data, double* m2_data, double* b1_data, double* b2_data,
    double* b3_data, double* v0_data, double* dv_data, Integer& ierr);
Integer levi_civita(Integer a, Integer b, Integer c);
void inertia_shift(Integer n, Integer i, double* w_data, double* b_data, double* f3_data,
    double* z_data, double* b1_data, double* b2_data, double* al_data);
void adiabatic_along_direction(Integer n, Integer nt, Integer* target_data, double* w_data,
    double* b_data, double* f3_data, double* f4_data, double* z_data, double* b1_data,
    double* b2_data, double* b3_data, double* v_data, double* val_data, double& q0);
double signed_coriolis(Integer n, double* w_data, double* u_data, Integer a, Integer b);
double signed_inertia_force(Integer n, double* w_data, double* f3_data, double* r1_data,
    double* r2_data, Integer a, Integer b);
double signed_mixed_inertia(Integer n, double* w_data, double* z_data, double* r1_data,
    double* p_data, Integer a, Integer b);
double isolated_frequency_weight(Integer n, double* w_data, Integer target, Integer l, Integer* index_data);
double cubic_force(double* f_data, Integer i, Integer j, Integer k);
double quartic_force(double* f_data, Integer i, Integer j, Integer k, Integer l);
void watson_weights(double* b_data, Integer ired, double* w_data, Integer& ierr);
void linear_beta(Integer n, double b, double* w_data, double* c_data, double* f3_data,
    double* f4_data, double* z_data, double* beta_data, Integer& ierr);
double linear_signed_coriolis(Integer n, double b, double* w_data, double* z_data, Integer a, Integer bx);
double linear_signed_force(Integer n, double b, double* w_data, double* d_data, double* f3_data,
    Integer a, Integer bx);
double linear_signed_mixed(Integer n, double b, double* w_data, double* d_data, double* z_data,
    Integer a, Integer bx);
double linear_frequency_weight(Integer nd, Integer k, Integer* index_data, Integer* mask_data,
    double* e_data, double center);
Integer monomial_index(Integer m, Integer* vm_data, Integer* a_data, Integer* off_data, Integer* nang_data);
void monomial_basis(Integer n, Integer nl, Integer* len_data, Integer* vm_data, Integer* am_data,
    Integer* off_data, Integer* nang_data, Integer& ierr);
void add_monomial(Integer n, Integer nl, Integer* off_data, Integer* nang_data, Integer m,
    Integer* mode_data, Integer* mom_data, Integer g, Integer* axis_data, double c, Complex* h_data);
void poisson_bracket(Integer n, Integer nl, Integer* len_data, Integer* vm_data, Integer* am_data,
    Integer* off_data, Integer* nang_data, Complex* s_data, Complex* h_data, Complex* t_data);
void watson_contact(Integer n, Integer nl, double* w_data, Integer m, Integer g, double tol,
    Integer* len_data, Integer* vm_data, Integer* am_data, Integer* off_data, Integer* nang_data,
    Complex* h_data, Complex* s_data, Complex* t_data, Complex* u_data, Integer& ierr);
void principal_contact(Integer n, double* w_data, double* b_data, double* f3_data, double* f4_data,
    double* z_data, double* m1_data, double* m2_data, double* b1_data, double* b2_data, double kin,
    double tol, Integer nl, Integer* len_data, Integer* vm_data, Integer* am_data, Integer* off_data,
    Integer* nang_data, Complex* h_data, Complex* s_data, Complex* t_data, Complex* u_data,
    Integer& ierr);
Integer binomial(Integer n, Integer k);
void inverse_inertia_derivative(Integer n, Integer r, Integer* mode_data, double* b_data, double kin,
    double* m1_data, double* m2_data, double* x_data, Integer& ierr);
// Direct primitive algebraic (4,4) equations. No effective
// Hamiltonian, displacement registry or oscillator contraction.
// B1,B2 are physical inverse-inertia derivatives; B3(i,k)
// is the physical derivative with mode indices i,i,k.
void adiabatic_beta(Integer n, Integer nt, Integer* target_data, Integer ired, double* w_data,
    double* b_data, double* f3_data, double* f4_data, double* z_data, double* b1_data,
    double* b2_data, double* b3_data, double* beta_data, Integer& ierr)
{
    ArrayView<Integer, 1> target{target_data, {nt}, {1}};
    ArrayView<double, 1> w{w_data, {n}, {1}};
    ArrayView<double, 1> b{b_data, {3}, {1}};
    ArrayView<double, 1> f3{f3_data, {1}, {1}};
    ArrayView<double, 1> f4{f4_data, {1}, {1}};
    ArrayView<double, 3> z{z_data, {3, n, n}, {1, 1, 1}};
    ArrayView<double, 3> b1{b1_data, {n, 3, 3}, {1, 1, 1}};
    ArrayView<double, 4> b2{b2_data, {n, n, 3, 3}, {1, 1, 1, 1}};
    ArrayView<double, 4> b3{b3_data, {n, n, 3, 3}, {1, 1, 1, 1}};
    ArrayView<double, 2> beta{beta_data, {5, nt}, {1, 1}};
    Integer i;
    Integer j;
    Integer k;
    Integer a;
    double jv_storage[(3) * 9];
    ArrayView<double, 2> jv{jv_storage, {3, 9}, {1, 1}};
    std::vector<double> val_storage(nt * 9);
    ArrayView<double, 2> val{val_storage.data(), {nt, 9}, {1, 1}};
    double q0_storage[9];
    ArrayView<double, 1> q0{q0_storage, {9}, {1}};
    double q_storage[6];
    ArrayView<double, 1> q{q_storage, {6}, {1}};
    double qe_storage[6];
    ArrayView<double, 1> qe{qe_storage, {6}, {1}};
    double wm_storage[(5) * 6];
    ArrayView<double, 2> wm{wm_storage, {5, 6}, {1, 1}};
    double al_storage[(3) * 3];
    ArrayView<double, 2> al{al_storage, {3, 3}, {1, 1}};
    double arot;
    double brot;
    double crot;
    double num;
    double rd;
    double sd;
    double fac;

    ierr = 1;
    if (n < 1 || n > 384 || nt < 1 || nt > 384) {
        return;
    }
    if (ired != 1 && ired != 2) {
        return;
    }
    for (i = 1; i <= n; ++i) {
        if (w(i) <= 0.0) {
            return;
        }
    }
    for (k = 1; k <= nt; ++k) {
        i = target(k);
        if (i < 1 || i > n) {
            return;
        }
        for (j = 1; j <= n; ++j) {
            if (i != j && std::abs(w(i) - w(j)) < 1e-09) {
                ierr = 2;
                return;
            }
        }
    }
    watson_weights(b.data(), ired, wm.data(), ierr);
    if (ierr != 0) {
        return;
    }
    for (j = 1; j <= 9; ++j) {
        for (a = 1; a <= 3; ++a) {
            jv(a, j) = 0.0;
        }
    }
    jv(1, 1) = 1.0;
    jv(2, 2) = 1.0;
    jv(3, 3) = 1.0;
    jv(1, 4) = 1.0;
    jv(2, 4) = 1.0;
    jv(1, 5) = 1.0;
    jv(2, 5) = -1.0;
    jv(1, 6) = 1.0;
    jv(3, 6) = 1.0;
    jv(1, 7) = 1.0;
    jv(3, 7) = -1.0;
    jv(2, 8) = 1.0;
    jv(3, 8) = 1.0;
    jv(2, 9) = 1.0;
    jv(3, 9) = -1.0;
    for (j = 1; j <= 9; ++j) {
        adiabatic_along_direction(n, nt, target.data(), w.data(), b.data(), f3.data(), f4.data(), z.data(), b1.data(), b2.data(), b3.data(), &jv(1, j), &val(1, j), q0(j));
    }
    qe(1) = q0(2);
    qe(2) = q0(3);
    qe(3) = q0(1);
    qe(4) = (q0(8) + q0(9)) * 0.5 - q0(2) - q0(3);
    qe(5) = (q0(4) + q0(5)) * 0.5 - q0(1) - q0(2);
    qe(6) = (q0(6) + q0(7)) * 0.5 - q0(1) - q0(3);
    arot = b(1);
    brot = b(2);
    crot = b(3);
    for (k = 1; k <= nt; ++k) {
        i = target(k);
        q(1) = val(k, 2);
        q(2) = val(k, 3);
        q(3) = val(k, 1);
        q(4) = (val(k, 8) + val(k, 9)) * 0.5 - q(1) - q(2);
        q(5) = (val(k, 4) + val(k, 5)) * 0.5 - q(3) - q(1);
        q(6) = (val(k, 6) + val(k, 7)) * 0.5 - q(3) - q(2);
        inertia_shift(n, i, w.data(), b.data(), f3.data(), z.data(), b1.data(), b2.data(), al.data());
        num = (arot - crot) * al(2, 2) + (brot - arot) * al(3, 3) - (brot - crot) * al(1, 1);
        for (a = 1; a <= 5; ++a) {
            beta(a, k) = 0.0;
            for (j = 1; j <= 6; ++j) {
                beta(a, k) = beta(a, k) + wm(a, j) * q(j);
            }
        }
        if (ired == 1) {
            rd = 2.0 * num / square(brot - crot);
            beta(5, k) = beta(5, k) - rd * (qe(1) + qe(2) - qe(4)) / 4.0;
        } else {
            sd = -2.0 * num / square(brot + crot - 2.0 * arot);
            fac = sd * (qe(2) - qe(1) - qe(6) + qe(5));
            beta(1, k) = beta(1, k) + fac / 8.0;
            beta(2, k) = beta(2, k) - 3.0 * fac / 4.0;
            beta(3, k) = beta(3, k) + 5.0 * fac / 8.0;
            beta(5, k) = beta(5, k) + fac / 16.0;
        }
    }
    ierr = 0;
}

// Elementary Kronecker selectors of the printed five equations.
void angular_selectors(double* b_data, Integer ired, double* wt_data, Integer& ierr)
{
    ArrayView<double, 1> b{b_data, {3}, {1}};
    ArrayView<double, 5> wt{wt_data, {5, 3, 3, 3, 3}, {1, 1, 1, 1, 1}};
    Integer a;
    Integer bx;
    Integer c;
    Integer d;
    Integer i;
    Integer count_storage[3];
    ArrayView<Integer, 1> count{count_storage, {3}, {1}};
    Integer sel;
    double wm_storage[(5) * 6];
    ArrayView<double, 2> wm{wm_storage, {5, 6}, {1, 1}};

    watson_weights(b.data(), ired, wm.data(), ierr);
    if (ierr != 0) {
        return;
    }
    for (a = 1; a <= 3; ++a) {
        for (bx = 1; bx <= 3; ++bx) {
            for (c = 1; c <= 3; ++c) {
                for (d = 1; d <= 3; ++d) {
                    for (i = 1; i <= 3; ++i) {
                        count(i) = 0;
                    }
                    count(a) = count(a) + 1;
                    count(bx) = count(bx) + 1;
                    count(c) = count(c) + 1;
                    count(d) = count(d) + 1;
                    sel = 0;
                    if (count(1) == 4) {
                        sel = 3;
                    }
                    if (count(2) == 4) {
                        sel = 1;
                    }
                    if (count(3) == 4) {
                        sel = 2;
                    }
                    if (count(2) == 2 && count(3) == 2) {
                        sel = 4;
                    }
                    if (count(1) == 2 && count(2) == 2) {
                        sel = 5;
                    }
                    if (count(1) == 2 && count(3) == 2) {
                        sel = 6;
                    }
                    for (i = 1; i <= 5; ++i) {
                        wt(i, a, bx, c, d) = 0.0;
                        if (sel != 0) {
                            wt(i, a, bx, c, d) = wm(i, sel);
                        }
                    }
                }
            }
        }
    }
}

// Explicit two-epsilon inertia and harmonic-Coriolis equations.
void harmonic_rotational_beta(Integer n, Integer nt, Integer* target_data, Integer ired,
    double* w_data, double* b_data, double* z_data, double* b1_data, double* beta_data, Integer& ierr)
{
    ArrayView<Integer, 1> target{target_data, {nt}, {1}};
    ArrayView<double, 1> w{w_data, {n}, {1}};
    ArrayView<double, 1> b{b_data, {3}, {1}};
    ArrayView<double, 3> z{z_data, {3, n, n}, {1, 1, 1}};
    ArrayView<double, 3> b1{b1_data, {n, 3, 3}, {1, 1, 1}};
    ArrayView<double, 2> beta{beta_data, {5, nt}, {1, 1}};
    Integer i;
    Integer j;
    Integer p;
    Integer q;
    Integer t;
    Integer h;
    Integer a;
    Integer bx;
    Integer c;
    Integer u;
    Integer v;
    Integer ax;
    Integer d;
    Integer nx;
    Integer ep_storage[] = {1,2,3,2,3,1,3,1,2,1,3,2,3,2,1,2,1,3};
    ArrayView<Integer, 2> ep{ep_storage, {3, 6}, {1, 1}};
    Integer es_storage[] = {1,1,1,-1,-1,-1};
    ArrayView<Integer, 1> es{es_storage, {6}, {1}};
    double wt_storage[(5) * (3) * (3) * (3) * 3];
    ArrayView<double, 5> wt{wt_storage, {5, 3, 3, 3, 3}, {1, 1, 1, 1, 1}};
    double fac;
    double freq;
    double x;
    double y;

    angular_selectors(b.data(), ired, wt.data(), ierr);
    if (ierr != 0) {
        return;
    }
    for (t = 1; t <= nt; ++t) {
        i = target(t);
        for (h = 1; h <= 5; ++h) {
            beta(h, t) = 0.0;
        }
        for (p = 1; p <= 6; ++p) {
            u = ep(1, p);
            v = ep(2, p);
            ax = ep(3, p);
            for (q = 1; q <= 6; ++q) {
                a = ep(1, q);
                bx = ep(2, q);
                c = ep(3, q);
                for (d = 1; d <= 3; ++d) {
                    for (nx = 1; nx <= 3; ++nx) {
                        fac = -4.0 * static_cast<double>(es(p) * es(q)) * b(bx) * b1(i, v, d) * b1(i, c, nx) / square(w(i));
                        for (h = 1; h <= 5; ++h) {
                            if (ax == a) {
                                beta(h, t) = beta(h, t) + fac * wt(h, u, d, bx, nx);
                            }
                            if (ax == bx) {
                                beta(h, t) = beta(h, t) + fac * wt(h, u, d, a, nx);
                            }
                            if (ax == nx) {
                                beta(h, t) = beta(h, t) + fac * wt(h, u, d, a, bx);
                            }
                        }
                    }
                }
            }
        }
        for (j = 1; j <= n; ++j) {
            if (j == i) {
                continue;
            }
            x = w(i);
            y = w(j);
            freq = (square(x + y) / cube(x - y) - square(x - y) / cube(x + y)) / (x * y);
            for (p = 1; p <= 6; ++p) {
                a = ep(1, p);
                bx = ep(2, p);
                c = ep(3, p);
                for (q = 1; q <= 6; ++q) {
                    u = ep(1, q);
                    v = ep(2, q);
                    ax = ep(3, q);
                    for (d = 1; d <= 3; ++d) {
                        fac = -4.0 * freq * static_cast<double>(es(p) * es(q)) * b(bx) * b(v) * b(ax) * b(d) * z(ax, i, j) * z(d, i, j);
                        for (h = 1; h <= 5; ++h) {
                            if (c == u) {
                                beta(h, t) = beta(h, t) + fac * wt(h, a, bx, v, d);
                            }
                            if (c == v) {
                                beta(h, t) = beta(h, t) + fac * wt(h, a, bx, u, d);
                            }
                        }
                    }
                }
            }
        }
    }
}

// Explicit epsilon and selector sum, not an effective operator.
void contract_mixed_axes(double* b_data, double* wt_data, double* m_data, double* z_data, double* v_data)
{
    ArrayView<double, 1> b{b_data, {3}, {1}};
    ArrayView<double, 5> wt{wt_data, {5, 3, 3, 3, 3}, {1, 1, 1, 1, 1}};
    ArrayView<double, 2> m{m_data, {3, 3}, {1, 1}};
    ArrayView<double, 1> z{z_data, {3}, {1}};
    ArrayView<double, 1> v{v_data, {5}, {1}};
    Integer p;
    Integer a;
    Integer bx;
    Integer c;
    Integer d;
    Integer f;
    Integer h;
    Integer ep_storage[] = {1,2,3,2,3,1,3,1,2,1,3,2,3,2,1,2,1,3};
    ArrayView<Integer, 2> ep{ep_storage, {3, 6}, {1, 1}};
    Integer es_storage[] = {1,1,1,-1,-1,-1};
    ArrayView<Integer, 1> es{es_storage, {6}, {1}};
    double fac;

    for (h = 1; h <= 5; ++h) {
        v(h) = 0.0;
    }
    for (p = 1; p <= 6; ++p) {
        a = ep(1, p);
        bx = ep(2, p);
        c = ep(3, p);
        for (d = 1; d <= 3; ++d) {
            for (f = 1; f <= 3; ++f) {
                fac = static_cast<double>(es(p)) * b(bx) * b(f) * m(a, d) * z(f);
                for (h = 1; h <= 5; ++h) {
                    v(h) = v(h) + fac * wt(h, c, d, bx, f);
                }
            }
        }
    }
}

// Literal primitive mixed field--Coriolis equation, ten families.
void mixed_force_coriolis_beta(Integer n, Integer nt, Integer* target_data, Integer ired,
    double* w_data, double* b_data, double* f3_data, double* z_data, double* b1_data, double* b2_data,
    double* beta_data, Integer& ierr)
{
    ArrayView<Integer, 1> target{target_data, {nt}, {1}};
    ArrayView<double, 1> w{w_data, {n}, {1}};
    ArrayView<double, 1> b{b_data, {3}, {1}};
    ArrayView<double, 1> f3{f3_data, {1}, {1}};
    ArrayView<double, 3> z{z_data, {3, n, n}, {1, 1, 1}};
    ArrayView<double, 3> b1{b1_data, {n, 3, 3}, {1, 1, 1}};
    ArrayView<double, 4> b2{b2_data, {n, n, 3, 3}, {1, 1, 1, 1}};
    ArrayView<double, 2> beta{beta_data, {5, nt}, {1, 1}};
    Integer t;
    Integer i;
    Integer j;
    Integer k;
    Integer a;
    Integer bx;
    Integer c;
    Integer d;
    Integer e;
    Integer f;
    Integer h;
    Integer p;
    Integer ep_storage[] = {1,2,3,2,3,1,3,1,2,1,3,2,3,2,1,2,1,3};
    ArrayView<Integer, 2> ep{ep_storage, {3, 6}, {1, 1}};
    Integer es_storage[] = {1,1,1,-1,-1,-1};
    ArrayView<Integer, 1> es{es_storage, {6}, {1}};
    double wt_storage[(5) * (3) * (3) * (3) * 3];
    ArrayView<double, 5> wt{wt_storage, {5, 3, 3, 3, 3}, {1, 1, 1, 1, 1}};
    double m_storage[(3) * 3];
    ArrayView<double, 2> m{m_storage, {3, 3}, {1, 1}};
    double zz_storage[3];
    ArrayView<double, 1> zz{zz_storage, {3}, {1}};
    double s1i_storage[5];
    ArrayView<double, 1> s1i{s1i_storage, {5}, {1}};
    double s1j_storage[5];
    ArrayView<double, 1> s1j{s1j_storage, {5}, {1}};
    double s2_storage[5];
    ArrayView<double, 1> s2{s2_storage, {5}, {1}};
    double sk_storage[5];
    ArrayView<double, 1> sk{sk_storage, {5}, {1}};
    double sj_storage[5];
    ArrayView<double, 1> sj{sj_storage, {5}, {1}};
    double x;
    double y;
    double v;
    double delta;
    double d2;
    double f1;
    double f2;
    double fx;
    double fac;

    angular_selectors(b.data(), ired, wt.data(), ierr);
    if (ierr != 0) {
        return;
    }
    for (t = 1; t <= nt; ++t) {
        i = target(t);
        x = w(i);
        for (h = 1; h <= 5; ++h) {
            beta(h, t) = 0.0;
        }
        for (j = 1; j <= n; ++j) {
            if (j == i) {
                continue;
            }
            y = w(j);
            delta = x * x - y * y;
            f1 = -16.0 * std::sqrt(y / x) / delta;
            f2 = 4.0 / (std::sqrt(x) * std::pow(y, 1.5));
            fx = -8.0 / (std::sqrt(x) * std::pow(y, 1.5));
            for (p = 1; p <= 6; ++p) {
                a = ep(1, p);
                bx = ep(2, p);
                c = ep(3, p);
                for (d = 1; d <= 3; ++d) {
                    for (e = 1; e <= 3; ++e) {
                        for (f = 1; f <= 3; ++f) {
                            for (h = 1; h <= 5; ++h) {
                                beta(h, t) = beta(h, t) + static_cast<double>(es(p)) * (wt(h, c, d, e, f) * (f1 * b1(i, a, d) * b1(j, bx, e) * b(f) * z(f, i, j) + f2 * b1(i, a, d) * b1(j, e, f) * b(bx) * z(bx, i, j)) + fx * wt(h, c, d, bx, f) * b(bx) * b1(j, a, d) * b1(i, e, f) * z(e, i, j));
                            }
                        }
                    }
                }
            }
            for (a = 1; a <= 3; ++a) {
                zz(a) = z(a, i, j);
                for (bx = 1; bx <= 3; ++bx) {
                    m(a, bx) = b1(i, a, bx);
                }
            }
            contract_mixed_axes(b.data(), wt.data(), m.data(), zz.data(), s1i.data());
            for (a = 1; a <= 3; ++a) {
                for (bx = 1; bx <= 3; ++bx) {
                    m(a, bx) = b1(j, a, bx);
                }
            }
            contract_mixed_axes(b.data(), wt.data(), m.data(), zz.data(), s1j.data());
            for (a = 1; a <= 3; ++a) {
                for (bx = 1; bx <= 3; ++bx) {
                    m(a, bx) = b2(i, j, a, bx);
                }
            }
            contract_mixed_axes(b.data(), wt.data(), m.data(), zz.data(), s2.data());
            for (h = 1; h <= 5; ++h) {
                beta(h, t) = beta(h, t) - 8.0 * std::sqrt(y / x) * (3.0 * x * x + y * y) / square(delta) * s2(h) + 4.0 * cubic_force(f3.data(), i, i, i) / std::pow(x * y, 1.5) * s1j(h) - 4.0 * cubic_force(f3.data(), i, i, j) * (fourth(x) - 8.0 * x * x * y * y - fourth(y)) / (std::pow(x * y, 1.5) * square(delta)) * s1i(h) + 8.0 * cubic_force(f3.data(), i, j, j) * (3.0 * x * x + y * y) / (std::sqrt(x * y) * square(delta)) * s1j(h);
            }
            for (k = 1; k <= n; ++k) {
                if (k == i || k == j) {
                    continue;
                }
                v = w(k);
                d2 = x * x - v * v;
                for (a = 1; a <= 3; ++a) {
                    zz(a) = z(a, j, k);
                    for (bx = 1; bx <= 3; ++bx) {
                        m(a, bx) = b1(k, a, bx);
                    }
                }
                contract_mixed_axes(b.data(), wt.data(), m.data(), zz.data(), sk.data());
                for (a = 1; a <= 3; ++a) {
                    zz(a) = z(a, i, k);
                    for (bx = 1; bx <= 3; ++bx) {
                        m(a, bx) = b1(j, a, bx);
                    }
                }
                contract_mixed_axes(b.data(), wt.data(), m.data(), zz.data(), sj.data());
                for (h = 1; h <= 5; ++h) {
                    beta(h, t) = beta(h, t) + 4.0 * cubic_force(f3.data(), i, i, j) / std::pow(y * v, 1.5) * sk(h) + 8.0 * cubic_force(f3.data(), i, j, k) * std::sqrt(v / x) * (3.0 * x * x + v * v) / (y * square(d2)) * sj(h);
                }
                fx = 16.0 * (5.0 * fourth(x) + 7.0 * x * x * y * y + 3.0 * x * x * v * v + y * y * v * v) / (x * square(delta) * d2);
                for (p = 1; p <= 6; ++p) {
                    a = ep(1, p);
                    bx = ep(2, p);
                    c = ep(3, p);
                    for (d = 1; d <= 3; ++d) {
                        for (f = 1; f <= 3; ++f) {
                            fac = fx * static_cast<double>(es(p)) * b(a) * b(bx) * b(d) * b(f) * z(a, i, j) * z(d, i, k) * z(f, j, k);
                            for (h = 1; h <= 5; ++h) {
                                beta(h, t) = beta(h, t) + fac * wt(h, c, bx, d, f);
                            }
                        }
                    }
                }
            }
        }
    }
}

// All three principal blocks, evaluated by the molecular equations.
void asymmetric_beta(Integer n, Integer nt, Integer* target_data, Integer ired, double* w_data,
    double* b_data, double* f3_data, double* f4_data, double* z_data, double* b1_data,
    double* b2_data, double* b3_data, double* beta_data, double* parts_data, Integer& ierr)
{
    ArrayView<Integer, 1> target{target_data, {nt}, {1}};
    ArrayView<double, 1> w{w_data, {n}, {1}};
    ArrayView<double, 1> b{b_data, {3}, {1}};
    ArrayView<double, 1> f3{f3_data, {1}, {1}};
    ArrayView<double, 1> f4{f4_data, {1}, {1}};
    ArrayView<double, 3> z{z_data, {3, n, n}, {1, 1, 1}};
    ArrayView<double, 3> b1{b1_data, {n, 3, 3}, {1, 1, 1}};
    ArrayView<double, 4> b2{b2_data, {n, n, 3, 3}, {1, 1, 1, 1}};
    ArrayView<double, 4> b3{b3_data, {n, n, 3, 3}, {1, 1, 1, 1}};
    ArrayView<double, 2> beta{beta_data, {5, nt}, {1, 1}};
    ArrayView<double, 3> parts{parts_data, {5, nt, 3}, {1, 1, 1}};
    Integer i;
    Integer j;

    adiabatic_beta(n, nt, target.data(), ired, w.data(), b.data(), f3.data(), f4.data(), z.data(), b1.data(), b2.data(), b3.data(), &parts(1, 1, 1), ierr);
    if (ierr != 0) {
        return;
    }
    mixed_force_coriolis_beta(n, nt, target.data(), ired, w.data(), b.data(), f3.data(), z.data(), b1.data(), b2.data(), &parts(1, 1, 2), ierr);
    if (ierr != 0) {
        return;
    }
    harmonic_rotational_beta(n, nt, target.data(), ired, w.data(), b.data(), z.data(), b1.data(), &parts(1, 1, 3), ierr);
    if (ierr != 0) {
        return;
    }
    for (j = 1; j <= nt; ++j) {
        for (i = 1; i <= 5; ++i) {
            beta(i, j) = parts(i, j, 1) + parts(i, j, 2) + parts(i, j, 3);
        }
    }
}

// Primitive geometric inputs only: physical effective inertia is
// quadratic in rectilinear normal coordinates. No full kinetic
// metric or effective-Hamiltonian tensor is constructed.
// Kin=hbar^2/(hc*mass*length^2), consistent with Crd*XScal.
void normal_field_derivatives(Integer na, Integer n, Integer* axes_data, double* mass_data,
    double* crd_data, double* evec_data, double* w_data, double kin, double xscal, double* b_data,
    double* z_data, double* m1_data, double* m2_data, double* b1_data, double* b2_data,
    double* b3_data, double* v0_data, double* dv_data, Integer& ierr)
{
    ArrayView<Integer, 1> axes{axes_data, {3}, {1}};
    ArrayView<double, 1> mass{mass_data, {na}, {1}};
    ArrayView<double, 2> crd{crd_data, {3, na}, {1, 1}};
    ArrayView<double, 3> evec{evec_data, {3, na, n}, {1, 1, 1}};
    ArrayView<double, 1> w{w_data, {n}, {1}};
    ArrayView<double, 1> b{b_data, {3}, {1}};
    ArrayView<double, 3> z{z_data, {3, n, n}, {1, 1, 1}};
    ArrayView<double, 3> m1{m1_data, {n, 3, 3}, {1, 1, 1}};
    ArrayView<double, 4> m2{m2_data, {n, n, 3, 3}, {1, 1, 1, 1}};
    ArrayView<double, 3> b1{b1_data, {n, 3, 3}, {1, 1, 1}};
    ArrayView<double, 4> b2{b2_data, {n, n, 3, 3}, {1, 1, 1, 1}};
    ArrayView<double, 4> b3{b3_data, {n, n, 3, 3}, {1, 1, 1, 1}};
    ArrayView<double, 3> v0{v0_data, {3, na, 3}, {1, 1, 1}};
    ArrayView<double, 4> dv{dv_data, {3, na, 3, n}, {1, 1, 1, 1}};
    Integer atom;
    Integer i;
    Integer j;
    Integer k;
    Integer a;
    Integer bx;
    Integer c;
    Integer d;
    Integer ax;
    double cm_storage[3];
    ArrayView<double, 1> cm{cm_storage, {3}, {1}};
    double total;
    double r_storage[3];
    ArrayView<double, 1> r{r_storage, {3}, {1}};
    double i0_storage[(3) * 3];
    ArrayView<double, 2> i0{i0_storage, {3, 3}, {1, 1}};
    double k0_storage[3];
    ArrayView<double, 1> k0{k0_storage, {3}, {1}};
    double scale;
    double x;

    ierr = 1;
    if (n < 1 || n > 384 || kin <= 0.0) {
        return;
    }
    if (n != 3 * na - 6) {
        return;
    }
    total = 0.0;
    for (a = 1; a <= 3; ++a) {
        cm(a) = 0.0;
    }
    for (atom = 1; atom <= na; ++atom) {
        if (mass(atom) <= 0.0) {
            return;
        }
        total = total + mass(atom);
        for (a = 1; a <= 3; ++a) {
            cm(a) = cm(a) + mass(atom) * crd(a, atom) * xscal;
        }
    }
    for (a = 1; a <= 3; ++a) {
        cm(a) = cm(a) / total;
        if (axes(a) < 1 || axes(a) > 3) {
            return;
        }
    }
    for (i = 1; i <= n; ++i) {
        if (w(i) <= 0.0) {
            return;
        }
        for (j = 1; j <= i; ++j) {
            x = 0.0;
            for (atom = 1; atom <= na; ++atom) {
                for (a = 1; a <= 3; ++a) {
                    x = x + mass(atom) * evec(a, atom, i) * evec(a, atom, j);
                }
            }
            if (i == j) {
                x = x - 1.0;
            }
            // Formatted checkpoint mode vectors carry nine significant digits.
            // This is a dimensionless input-precision check, not a spectral
            // denominator regularization or an alteration of the supplied modes.
            if (std::abs(x) > 1e-07) {
                ierr = 4;
                return;
            }
        }
    }
    for (atom = 1; atom <= na; ++atom) {
        for (a = 1; a <= 3; ++a) {
            r(a) = crd(a, atom) * xscal - cm(a);
        }
        for (a = 1; a <= 3; ++a) {
            ax = axes(a);
            for (c = 1; c <= 3; ++c) {
                v0(c, atom, a) = 0.0;
                for (d = 1; d <= 3; ++d) {
                    v0(c, atom, a) = v0(c, atom, a) + static_cast<double>(levi_civita(c, ax, d)) * r(d);
                }
                for (i = 1; i <= n; ++i) {
                    dv(c, atom, a, i) = 0.0;
                    scale = std::sqrt(kin / w(i));
                    for (d = 1; d <= 3; ++d) {
                        dv(c, atom, a, i) = dv(c, atom, a, i) + static_cast<double>(levi_civita(c, ax, d)) * evec(d, atom, i) * scale;
                    }
                }
            }
        }
    }
    for (a = 1; a <= 3; ++a) {
        for (bx = 1; bx <= 3; ++bx) {
            x = 0.0;
            for (atom = 1; atom <= na; ++atom) {
                for (c = 1; c <= 3; ++c) {
                    x = x + mass(atom) * v0(c, atom, a) * v0(c, atom, bx);
                }
            }
            i0(a, bx) = x;
        }
        if (i0(a, a) <= 0.0) {
            return;
        }
        k0(a) = 1.0 / i0(a, a);
        b(a) = kin * k0(a) * 0.5;
    }
    for (a = 1; a <= 3; ++a) {
        for (bx = 1; bx <= a - 1; ++bx) {
            if (std::abs(i0(a, bx)) / std::sqrt(i0(a, a) * i0(bx, bx)) > 1e-08) {
                ierr = 5;
                return;
            }
        }
        for (i = 1; i <= n; ++i) {
            x = 0.0;
            for (atom = 1; atom <= na; ++atom) {
                for (c = 1; c <= 3; ++c) {
                    x = x + mass(atom) * v0(c, atom, a) * evec(c, atom, i);
                }
            }
            if (std::abs(x) / std::sqrt(i0(a, a)) > 1e-08) {
                ierr = 6;
                return;
            }
        }
    }
    for (i = 1; i <= n; ++i) {
        for (j = 1; j <= n; ++j) {
            for (a = 1; a <= 3; ++a) {
                ax = axes(a);
                x = 0.0;
                for (atom = 1; atom <= na; ++atom) {
                    for (c = 1; c <= 3; ++c) {
                        for (d = 1; d <= 3; ++d) {
                            x = x + mass(atom) * static_cast<double>(levi_civita(ax, c, d)) * evec(c, atom, i) * evec(d, atom, j);
                        }
                    }
                }
                z(a, i, j) = x;
            }
        }
        for (a = 1; a <= 3; ++a) {
            for (bx = 1; bx <= 3; ++bx) {
                x = 0.0;
                for (atom = 1; atom <= na; ++atom) {
                    for (c = 1; c <= 3; ++c) {
                        x = x + mass(atom) * (dv(c, atom, a, i) * v0(c, atom, bx) + v0(c, atom, a) * dv(c, atom, bx, i));
                    }
                }
                m1(i, a, bx) = x;
                b1(i, a, bx) = -kin * k0(a) * k0(bx) * x * 0.5;
            }
        }
    }
    for (i = 1; i <= n; ++i) {
        for (j = 1; j <= n; ++j) {
            for (a = 1; a <= 3; ++a) {
                for (bx = 1; bx <= 3; ++bx) {
                    x = 0.0;
                    for (atom = 1; atom <= na; ++atom) {
                        for (c = 1; c <= 3; ++c) {
                            x = x + mass(atom) * (dv(c, atom, a, i) * dv(c, atom, bx, j) + dv(c, atom, a, j) * dv(c, atom, bx, i));
                        }
                    }
                    for (k = 1; k <= n; ++k) {
                        x = x - kin / std::sqrt(w(i) * w(j)) * (z(a, k, i) * z(bx, k, j) + z(a, k, j) * z(bx, k, i));
                    }
                    m2(i, j, a, bx) = x;
                    for (c = 1; c <= 3; ++c) {
                        x = x - k0(c) * (m1(i, a, c) * m1(j, c, bx) + m1(j, a, c) * m1(i, c, bx));
                    }
                    b2(i, j, a, bx) = -kin * k0(a) * k0(bx) * x * 0.5;
                }
            }
        }
    }
    for (i = 1; i <= n; ++i) {
        for (k = 1; k <= n; ++k) {
            for (a = 1; a <= 3; ++a) {
                for (bx = 1; bx <= 3; ++bx) {
                    x = 0.0;
                    for (c = 1; c <= 3; ++c) {
                        x = x + k0(c) * (m2(i, i, a, c) * m1(k, c, bx) + m1(k, a, c) * m2(i, i, c, bx) + 2.0 * m2(i, k, a, c) * m1(i, c, bx) + 2.0 * m1(i, a, c) * m2(i, k, c, bx));
                        for (d = 1; d <= 3; ++d) {
                            x = x - 2.0 * k0(c) * k0(d) * (m1(i, a, c) * m1(i, c, d) * m1(k, d, bx) + m1(i, a, c) * m1(k, c, d) * m1(i, d, bx) + m1(k, a, c) * m1(i, c, d) * m1(i, d, bx));
                        }
                    }
                    b3(i, k, a, bx) = kin * k0(a) * k0(bx) * x * 0.5;
                }
            }
        }
    }
    ierr = 0;
}


Integer levi_civita(Integer a, Integer b, Integer c)
{
    Integer result;

    result = 0;
    if (a == b || b == c || a == c) {
        return result;
    }
    result = -1;
    if ((a == 1 && b == 2 && c == 3) || (a == 2 && b == 3 && c == 1) || (a == 3 && b == 1 && c == 2)) {
        result = 1;
    }
    return result;
}


void inertia_shift(Integer n, Integer i, double* w_data, double* b_data, double* f3_data,
    double* z_data, double* b1_data, double* b2_data, double* al_data)
{
    ArrayView<double, 1> w{w_data, {n}, {1}};
    ArrayView<double, 1> b{b_data, {3}, {1}};
    ArrayView<double, 1> f3{f3_data, {1}, {1}};
    ArrayView<double, 3> z{z_data, {3, n, n}, {1, 1, 1}};
    ArrayView<double, 3> b1{b1_data, {n, 3, 3}, {1, 1, 1}};
    ArrayView<double, 4> b2{b2_data, {n, n, 3, 3}, {1, 1, 1, 1}};
    ArrayView<double, 2> al{al_data, {3, 3}, {1, 1}};
    Integer j;
    Integer k;
    Integer a;
    Integer bx;
    double fac;

    for (a = 1; a <= 3; ++a) {
        for (bx = 1; bx <= 3; ++bx) {
            al(a, bx) = b2(i, i, a, bx) * 0.5;
            for (k = 1; k <= n; ++k) {
                al(a, bx) = al(a, bx) - cubic_force(f3.data(), i, i, k) * b1(k, a, bx) / (2.0 * w(k));
            }
            for (j = 1; j <= n; ++j) {
                if (i == j) {
                    continue;
                }
                fac = 2.0 * b(a) * b(bx) / w(i) * (3.0 * square(w(i)) + square(w(j))) / (square(w(i)) - square(w(j)));
                al(a, bx) = al(a, bx) + fac * z(a, i, j) * z(bx, i, j);
            }
        }
    }
}


void adiabatic_along_direction(Integer n, Integer nt, Integer* target_data, double* w_data,
    double* b_data, double* f3_data, double* f4_data, double* z_data, double* b1_data,
    double* b2_data, double* b3_data, double* v_data, double* val_data, double& q0)
{
    ArrayView<Integer, 1> target{target_data, {nt}, {1}};
    ArrayView<double, 1> w{w_data, {n}, {1}};
    ArrayView<double, 1> b{b_data, {3}, {1}};
    ArrayView<double, 1> f3{f3_data, {1}, {1}};
    ArrayView<double, 1> f4{f4_data, {1}, {1}};
    ArrayView<double, 3> z{z_data, {3, n, n}, {1, 1, 1}};
    ArrayView<double, 3> b1{b1_data, {n, 3, 3}, {1, 1, 1}};
    ArrayView<double, 4> b2{b2_data, {n, n, 3, 3}, {1, 1, 1, 1}};
    ArrayView<double, 4> b3{b3_data, {n, n, 3, 3}, {1, 1, 1, 1}};
    ArrayView<double, 1> v{v_data, {3}, {1}};
    ArrayView<double, 1> val{val_data, {nt}, {1}};
    Integer i;
    Integer j;
    Integer k;
    Integer l;
    Integer m;
    Integer a;
    Integer bx;
    Integer c;
    Integer t;
    std::vector<double> r1_storage(n);
    ArrayView<double, 1> r1{r1_storage.data(), {n}, {1}};
    std::vector<double> r2_storage(n * n);
    ArrayView<double, 2> r2{r2_storage.data(), {n, n}, {1, 1}};
    std::vector<double> u_storage(n * n);
    ArrayView<double, 2> u{u_storage.data(), {n, n}, {1, 1}};
    std::vector<double> p_storage(n * 3);
    ArrayView<double, 2> p{p_storage.data(), {n, 3}, {1, 1}};
    double al_storage[(3) * 3];
    ArrayView<double, 2> al{al_storage, {3, 3}, {1, 1}};
    double s_storage[(3) * 3];
    ArrayView<double, 2> s{s_storage, {3, 3}, {1, 1}};
    double r3;
    double sum;
    double eterm;
    double fac;
    double aij;
    double aji;
    double bij;
    double bji;
    double cij;
    double cji;
    double ajk;
    double bjk;
    double aki;
    double bki;
    double akl;
    double ali;
    double xval;
    double frame;
    Integer index_storage[4];
    ArrayView<Integer, 1> index{index_storage, {4}, {1}};

    q0 = 0.0;
    for (k = 1; k <= n; ++k) {
        r1(k) = 0.0;
        for (a = 1; a <= 3; ++a) {
            p(k, a) = 0.0;
            for (bx = 1; bx <= 3; ++bx) {
                r1(k) = r1(k) + v(a) * b1(k, a, bx) * v(bx);
                p(k, a) = p(k, a) + b1(k, a, bx) * v(bx);
            }
        }
        q0 = q0 - square(r1(k)) / (2.0 * w(k));
        for (l = 1; l <= n; ++l) {
            r2(k, l) = 0.0;
            u(k, l) = 0.0;
            for (a = 1; a <= 3; ++a) {
                u(k, l) = u(k, l) + b(a) * v(a) * z(a, k, l);
                for (bx = 1; bx <= 3; ++bx) {
                    r2(k, l) = r2(k, l) + v(a) * b2(k, l, a, bx) * v(bx);
                }
            }
        }
    }
    for (t = 1; t <= nt; ++t) {
        i = target(t);
        sum = 0.0;
        for (k = 1; k <= n; ++k) {
            r3 = 0.0;
            for (a = 1; a <= 3; ++a) {
                for (bx = 1; bx <= 3; ++bx) {
                    r3 = r3 + v(a) * b3(i, k, a, bx) * v(bx);
                }
            }
            sum = sum - r3 * r1(k) / (2.0 * w(k));
            eterm = 0.0;
            for (a = 1; a <= n; ++a) {
                fac = 0.0;
                for (c = 1; c <= 3; ++c) {
                    fac = fac + z(c, a, i) * p(i, c);
                }
                eterm = eterm + fac * u(a, k);
            }
            sum = sum + 4.0 * eterm * r1(k) / (std::sqrt(w(i)) * std::pow(w(k), 1.5));
            for (l = 1; l <= n; ++l) {
                sum = sum + cubic_force(f3.data(), i, i, k) * r2(k, l) * r1(l) / (2.0 * w(k) * w(l)) + quartic_force(f4.data(), i, i, k, l) * r1(k) * r1(l) / (4.0 * w(k) * w(l));
                fac = 0.0;
                for (a = 1; a <= n; ++a) {
                    fac = fac + u(a, k) * u(a, l);
                }
                sum = sum - 2.0 * cubic_force(f3.data(), i, i, k) * fac * r1(l) / std::pow(w(k) * w(l), 1.5);
                for (m = 1; m <= n; ++m) {
                    sum = sum - cubic_force(f3.data(), i, i, k) * cubic_force(f3.data(), k, l, m) * r1(l) * r1(m) / (4.0 * w(k) * w(l) * w(m));
                }
            }
        }
        for (a = 1; a <= 3; ++a) {
            fac = 0.0;
            for (k = 1; k <= n; ++k) {
                fac = fac + z(a, i, k) * r1(k) / std::pow(w(k), 1.5);
            }
            sum = sum + w(i) * b(a) * square(fac);
        }
        index(1) = i;
        for (j = 1; j <= 2 * n; ++j) {
            index(2) = j;
            aij = signed_coriolis(n, w.data(), u.data(), i, j);
            aji = signed_coriolis(n, w.data(), u.data(), j, i);
            bij = signed_inertia_force(n, w.data(), f3.data(), r1.data(), r2.data(), i, j);
            bji = signed_inertia_force(n, w.data(), f3.data(), r1.data(), r2.data(), j, i);
            cij = signed_mixed_inertia(n, w.data(), z.data(), r1.data(), p.data(), i, j);
            cji = signed_mixed_inertia(n, w.data(), z.data(), r1.data(), p.data(), j, i);
            sum = sum + isolated_frequency_weight(n, w.data(), i, 2, index.data()) * (aij * cji + cij * aji + bij * bji);
            for (k = 1; k <= 2 * n; ++k) {
                index(3) = k;
                ajk = signed_coriolis(n, w.data(), u.data(), j, k);
                bjk = signed_inertia_force(n, w.data(), f3.data(), r1.data(), r2.data(), j, k);
                aki = signed_coriolis(n, w.data(), u.data(), k, i);
                bki = signed_inertia_force(n, w.data(), f3.data(), r1.data(), r2.data(), k, i);
                sum = sum - isolated_frequency_weight(n, w.data(), i, 3, index.data()) * (aij * ajk * bki + aij * bjk * aki + bij * ajk * aki);
                for (l = 1; l <= 2 * n; ++l) {
                    index(4) = l;
                    akl = signed_coriolis(n, w.data(), u.data(), k, l);
                    ali = signed_coriolis(n, w.data(), u.data(), l, i);
                    sum = sum + isolated_frequency_weight(n, w.data(), i, 4, index.data()) * aij * ajk * akl * ali;
                }
            }
        }
        // Analytic occupation derivative of the principal-axis frame.
        inertia_shift(n, i, w.data(), b.data(), f3.data(), z.data(), b1.data(), b2.data(), al.data());
        for (a = 1; a <= 3; ++a) {
            for (bx = 1; bx <= 3; ++bx) {
                s(a, bx) = 0.0;
                if (a != bx) {
                    s(a, bx) = -al(a, bx) / (b(a) - b(bx));
                }
            }
        }
        frame = 0.0;
        for (k = 1; k <= n; ++k) {
            xval = 0.0;
            for (a = 1; a <= 3; ++a) {
                for (bx = 1; bx <= 3; ++bx) {
                    for (c = 1; c <= 3; ++c) {
                        xval = xval + v(a) * b1(k, a, bx) * s(bx, c) * v(c);
                    }
                }
            }
            frame = frame - 2.0 * r1(k) * xval / w(k);
        }
        val(t) = sum + frame;
    }
}


double signed_coriolis(Integer n, double* w_data, double* u_data, Integer a, Integer b)
{
    ArrayView<double, 1> w{w_data, {n}, {1}};
    ArrayView<double, 2> u{u_data, {n, n}, {1, 1}};
    Integer i;
    Integer j;
    Integer sgn;
    double result;

    i = remainder(a - 1, n) + 1;
    j = remainder(b - 1, n) + 1;
    sgn = 1;
    if ((a > n) != (b > n)) {
        sgn = -1;
    }
    result = u(i, j) * (std::sqrt(w(i) / w(j)) + static_cast<double>(sgn) * std::sqrt(w(j) / w(i)));
    return result;
}


double signed_inertia_force(Integer n, double* w_data, double* f3_data, double* r1_data,
    double* r2_data, Integer a, Integer b)
{
    ArrayView<double, 1> w{w_data, {n}, {1}};
    ArrayView<double, 1> f3{f3_data, {1}, {1}};
    ArrayView<double, 1> r1{r1_data, {n}, {1}};
    ArrayView<double, 2> r2{r2_data, {n, n}, {1, 1}};
    Integer i;
    Integer j;
    Integer k;
    Integer sgn;
    double fac;
    double result;

    i = remainder(a - 1, n) + 1;
    j = remainder(b - 1, n) + 1;
    sgn = 1;
    if (a > n) {
        sgn = -1;
    }
    fac = r2(i, j);
    for (k = 1; k <= n; ++k) {
        fac = fac - cubic_force(f3.data(), i, j, k) * r1(k) / w(k);
    }
    result = static_cast<double>(sgn) * fac * 0.5;
    return result;
}


double signed_mixed_inertia(Integer n, double* w_data, double* z_data, double* r1_data,
    double* p_data, Integer a, Integer b)
{
    ArrayView<double, 1> w{w_data, {n}, {1}};
    ArrayView<double, 3> z{z_data, {3, n, n}, {1, 1, 1}};
    ArrayView<double, 1> r1{r1_data, {n}, {1}};
    ArrayView<double, 2> p{p_data, {n, 3}, {1, 1}};
    Integer i;
    Integer j;
    Integer k;
    Integer c;
    Integer sgn;
    double fac;
    double ratio;
    double result;

    i = remainder(a - 1, n) + 1;
    j = remainder(b - 1, n) + 1;
    sgn = 1;
    if ((a > n) != (b > n)) {
        sgn = -1;
    }
    ratio = std::sqrt(w(i) / w(j)) + static_cast<double>(sgn) * std::sqrt(w(j) / w(i));
    result = 0.0;
    for (k = 1; k <= n; ++k) {
        fac = 0.0;
        for (c = 1; c <= 3; ++c) {
            fac = fac + z(c, i, j) * p(k, c) * ratio + std::sqrt(w(i) / w(k)) * z(c, i, k) * p(j, c) - static_cast<double>(sgn) * std::sqrt(w(j) / w(k)) * z(c, j, k) * p(i, c);
        }
        result = result + r1(k) * fac / w(k);
    }
    return result;
}

// Explicit signed-frequency rational factors of the printed formula.
// The first index is the marked pole in the molecular caller.
// The usual case is a direct product; repeated poles use the
// unchanged general expression below.
double isolated_frequency_weight(Integer n, double* w_data, Integer target, Integer l, Integer* index_data)
{
    ArrayView<double, 1> w{w_data, {n}, {1}};
    ArrayView<Integer, 1> index{index_data, {4}, {1}};
    Integer a;
    Integer j;
    Integer b;
    double x;
    double p;
    double s1;
    double s2;
    double s3;
    double h;
    double freq;
    double result;

    if (l >= 2 && index(1) == target && index(2) != target
        && (l < 3 || index(3) != target)
        && (l < 4 || index(4) != target)) {
        p = 1.0;
        for (a = 2; a <= l; ++a) {
            j = index(a);
            freq = w(remainder(j - 1, n) + 1);
            if (j > n) {
                freq = -freq;
            }
            x = 1.0 / (w(target) - freq);
            p = p * x;
        }
        return p;
    }
    b = 0;
    p = 1.0;
    s1 = 0.0;
    s2 = 0.0;
    s3 = 0.0;
    for (a = 1; a <= l; ++a) {
        j = index(a);
        if (j == target) {
            b = b + 1;
        } else {
            freq = w(remainder(j - 1, n) + 1);
            if (j > n) {
                freq = -freq;
            }
            x = 1.0 / (w(target) - freq);
            p = p * x;
            s1 = s1 + x;
            s2 = s2 + x * x;
            s3 = s3 + x * x * x;
        }
    }
    h = 0.0;
    if (b == 1) {
        h = 1.0;
    }
    if (b == 2) {
        h = -s1;
    }
    if (b == 3) {
        h = (s1 * s1 + s2) * 0.5;
    }
    if (b == 4) {
        h = -(cube(s1) + 3.0 * s1 * s2 + 2.0 * s3) / 6.0;
    }
    result = h * p / static_cast<double>(b);
    return result;
}


double cubic_force(double* f_data, Integer i, Integer j, Integer k)
{
    ArrayView<double, 1> f{f_data, {1}, {1}};
    Integer t_storage[3];
    ArrayView<Integer, 1> t{t_storage, {3}, {1}};
    Integer a;
    Integer b;
    Integer h;
    Integer idx;
    double result;

    t(1) = i;
    t(2) = j;
    t(3) = k;
    for (a = 1; a <= 2; ++a) {
        for (b = a + 1; b <= 3; ++b) {
            if (t(a) > t(b)) {
                h = t(a);
                t(a) = t(b);
                t(b) = h;
            }
        }
    }
    idx = t(3) * (t(3) - 1) * (t(3) + 1) / 6 + t(2) * (t(2) - 1) / 2 + t(1);
    result = f(idx);
    return result;
}


double quartic_force(double* f_data, Integer i, Integer j, Integer k, Integer l)
{
    ArrayView<double, 1> f{f_data, {1}, {1}};
    Integer t_storage[4];
    ArrayView<Integer, 1> t{t_storage, {4}, {1}};
    Integer a;
    Integer b;
    Integer h;
    Integer idx;
    double result;

    t(1) = i;
    t(2) = j;
    t(3) = k;
    t(4) = l;
    for (a = 1; a <= 3; ++a) {
        for (b = a + 1; b <= 4; ++b) {
            if (t(a) > t(b)) {
                h = t(a);
                t(a) = t(b);
                t(b) = h;
            }
        }
    }
    idx = (t(4) + 2) * (t(4) + 1) * t(4) * (t(4) - 1) / 24 + (t(3) + 1) * t(3) * (t(3) - 1) / 6 + t(2) * (t(2) - 1) / 2 + t(1);
    result = f(idx);
    return result;
}


void watson_weights(double* b_data, Integer ired, double* w_data, Integer& ierr)
{
    ArrayView<double, 1> b{b_data, {3}, {1}};
    ArrayView<double, 2> w{w_data, {5, 6}, {1, 1}};
    Integer i;
    Integer j;
    double r;
    double s;
    double d;
    double h;

    ierr = 1;
    d = b(2) - b(3);
    h = b(2) + b(3) - 2.0 * b(1);
    if (std::abs(d) < 1e-14 || std::abs(h) < 1e-14) {
        return;
    }
    r = h / d;
    s = d / h;
    for (i = 1; i <= 5; ++i) {
        for (j = 1; j <= 6; ++j) {
            w(i, j) = 0.0;
        }
    }
    if (ired == 1) {
        w(1, 1) = 0.5;
        w(1, 2) = 0.5;
        w(2, 1) = -1.5;
        w(2, 2) = -1.5;
        w(2, 4) = 0.5;
        w(2, 5) = 0.5;
        w(2, 6) = 0.5;
        w(3, 1) = 1.0;
        w(3, 2) = 1.0;
        w(3, 3) = 1.0;
        w(3, 4) = -0.5;
        w(3, 5) = -0.5;
        w(3, 6) = -0.5;
        w(4, 1) = 0.25;
        w(4, 2) = -0.25;
        w(5, 1) = -(1.0 + r) / 4.0;
        w(5, 2) = (1.0 - r) / 4.0;
        w(5, 4) = r / 4.0;
        w(5, 5) = 0.25;
        w(5, 6) = -0.25;
    } else {
        w(1, 1) = (3.0 - s) / 8.0;
        w(1, 2) = (3.0 + s) / 8.0;
        w(1, 4) = 0.125;
        w(1, 5) = s / 8.0;
        w(1, 6) = -s / 8.0;
        w(2, 1) = (3.0 * s - 3.0) / 4.0;
        w(2, 2) = -(3.0 + 3.0 * s) / 4.0;
        w(2, 4) = -0.25;
        w(2, 5) = (2.0 - 3.0 * s) / 4.0;
        w(2, 6) = (2.0 + 3.0 * s) / 4.0;
        w(3, 1) = (3.0 - 5.0 * s) / 8.0;
        w(3, 2) = (3.0 + 5.0 * s) / 8.0;
        w(3, 3) = 1.0;
        w(3, 4) = 0.125;
        w(3, 5) = (5.0 * s - 4.0) / 8.0;
        w(3, 6) = -(4.0 + 5.0 * s) / 8.0;
        w(4, 1) = -0.25;
        w(4, 2) = 0.25;
        w(5, 1) = -(1.0 + s) / 16.0;
        w(5, 2) = (-1.0 + s) / 16.0;
        w(5, 4) = 0.0625;
        w(5, 5) = s / 16.0;
        w(5, 6) = -s / 16.0;
    }
    ierr = 0;
}

// Principal linear H24: literal force/inertia/Coriolis sums.
// No M_k/D_k matrices. Degenerate modes use the scalar cluster trace.
// Z(i,j,a)=zeta(i,j,a)*sqrt(W(j)/W(i)), as returned by RtLZet.
void linear_beta(Integer n, double b, double* w_data, double* c_data, double* f3_data,
    double* f4_data, double* z_data, double* beta_data, Integer& ierr)
{
    ArrayView<double, 1> w{w_data, {n}, {1}};
    ArrayView<double, 1> c{c_data, {n}, {1}};
    ArrayView<double, 1> f3{f3_data, {1}, {1}};
    ArrayView<double, 1> f4{f4_data, {1}, {1}};
    ArrayView<double, 3> z{z_data, {n, n, 2}, {1, 1, 1}};
    ArrayView<double, 1> beta{beta_data, {n}, {1}};
    std::vector<Integer> done_storage(n);
    ArrayView<Integer, 1> done{done_storage.data(), {n}, {1}};
    std::vector<Integer> mask_storage(2 * n);
    ArrayView<Integer, 1> mask{mask_storage.data(), {2 * n}, {1}};
    Integer index_storage[4];
    ArrayView<Integer, 1> index{index_storage, {4}, {1}};
    Integer tau;
    Integer i;
    Integer j;
    Integer k;
    Integer l;
    Integer m;
    Integer a;
    Integer bx;
    Integer nd;
    std::vector<double> d_storage(n);
    ArrayView<double, 1> d{d_storage.data(), {n}, {1}};
    std::vector<double> e_storage(2 * n);
    ArrayView<double, 1> e{e_storage.data(), {2 * n}, {1}};
    double center;
    double value;
    double fac;
    double aij;
    double aji;
    double ajk;
    double aki;
    double akl;
    double ali;
    double bij;
    double bji;
    double bjk;
    double bki;
    double cij;
    double cji;
    double total;

    ierr = 1;
    if (n < 1 || n > 384 || b <= 0.0) {
        return;
    }
    nd = 2 * n;
    for (i = 1; i <= n; ++i) {
        if (w(i) <= 0.0) {
            return;
        }
        done(i) = 0;
        d(i) = c(i) * w(i) / (2.0 * b);
        e(i) = w(i);
        e(n + i) = -w(i);
    }
    for (tau = 1; tau <= n; ++tau) {
        if (done(tau) != 0) {
            continue;
        }
        center = w(tau);
        m = 0;
        for (i = 1; i <= nd; ++i) {
            mask(i) = 0;
        }
        for (i = 1; i <= n; ++i) {
            if (std::abs(w(i) - center) <= 1e-08) {
                mask(i) = 1;
                m = m + 1;
            }
        }
        total = 0.0;
        for (i = 1; i <= n; ++i) {
            if (mask(i) == 0) {
                continue;
            }
            value = 0.0;
            for (k = 1; k <= n; ++k) {
                value = value + 4.0 * cube(b) * cubic_force(f3.data(), i, i, k) * d(k) / cube(w(k)) - 24.0 * b * b * d(i) * d(i) * d(k) * d(k) / w(k);
                for (l = 1; l <= n; ++l) {
                    value = value - 8.0 * b * b * cubic_force(f3.data(), i, i, k) * d(k) * d(l) * d(l) / (w(k) * w(l)) + b * b * quartic_force(f4.data(), i, i, k, l) * d(k) * d(l) / (w(k) * w(l)) + 16.0 * cube(b) * d(i) * z(i, l, 1) * z(k, l, 1) * d(k) / (w(k) * w(l));
                    for (a = 1; a <= 2; ++a) {
                        value = value + 4.0 * cube(b) * z(k, i, a) * z(l, i, a) * d(k) * d(l) / (w(k) * w(l));
                    }
                    for (bx = 1; bx <= n; ++bx) {
                        value = value - b * b * cubic_force(f3.data(), i, i, k) * cubic_force(f3.data(), k, l, bx) * d(l) * d(bx) / (w(k) * w(l) * w(bx));
                    }
                }
            }
            total = total + value;
            index(1) = i;
            for (j = 1; j <= nd; ++j) {
                index(2) = j;
                aij = linear_signed_coriolis(n, b, w.data(), z.data(), i, j);
                aji = linear_signed_coriolis(n, b, w.data(), z.data(), j, i);
                bij = linear_signed_force(n, b, w.data(), d.data(), f3.data(), i, j);
                bji = linear_signed_force(n, b, w.data(), d.data(), f3.data(), j, i);
                cij = linear_signed_mixed(n, b, w.data(), d.data(), z.data(), i, j);
                cji = linear_signed_mixed(n, b, w.data(), d.data(), z.data(), j, i);
                fac = linear_frequency_weight(nd, 2, index.data(), mask.data(), e.data(), center);
                // K1 and K3 below are their real factors multiplying i.
                total = total + fac * (-aij * cji - cij * aji + bij * bji);
                for (k = 1; k <= nd; ++k) {
                    index(3) = k;
                    ajk = linear_signed_coriolis(n, b, w.data(), z.data(), j, k);
                    aki = linear_signed_coriolis(n, b, w.data(), z.data(), k, i);
                    bjk = linear_signed_force(n, b, w.data(), d.data(), f3.data(), j, k);
                    bki = linear_signed_force(n, b, w.data(), d.data(), f3.data(), k, i);
                    fac = linear_frequency_weight(nd, 3, index.data(), mask.data(), e.data(), center);
                    total = total - fac * (aij * ajk * bki + aij * bjk * aki + bij * ajk * aki);
                    if (aij * ajk == 0.0) {
                        continue;
                    }
                    for (l = 1; l <= nd; ++l) {
                        index(4) = l;
                        akl = linear_signed_coriolis(n, b, w.data(), z.data(), k, l);
                        ali = linear_signed_coriolis(n, b, w.data(), z.data(), l, i);
                        fac = linear_frequency_weight(nd, 4, index.data(), mask.data(), e.data(), center);
                        total = total + fac * aij * ajk * akl * ali;
                    }
                }
            }
        }
        for (i = 1; i <= n; ++i) {
            if (mask(i) == 1) {
                beta(i) = total / static_cast<double>(m);
                done(i) = 1;
            }
        }
    }
    ierr = 0;
}


double linear_signed_coriolis(Integer n, double b, double* w_data, double* z_data, Integer a, Integer bx)
{
    ArrayView<double, 1> w{w_data, {n}, {1}};
    ArrayView<double, 3> z{z_data, {n, n, 2}, {1, 1, 1}};
    Integer i;
    Integer j;
    Integer s;
    Integer t;
    double result;

    i = remainder(a - 1, n) + 1;
    j = remainder(bx - 1, n) + 1;
    s = 1;
    t = 1;
    if (a > n) {
        s = -1;
    }
    if (bx > n) {
        t = -1;
    }
    result = b * z(i, j, 1) * (w(i) / w(j) + static_cast<double>(s * t));
    return result;
}


double linear_signed_force(Integer n, double b, double* w_data, double* d_data, double* f3_data,
    Integer a, Integer bx)
{
    ArrayView<double, 1> w{w_data, {n}, {1}};
    ArrayView<double, 1> d{d_data, {n}, {1}};
    ArrayView<double, 1> f3{f3_data, {1}, {1}};
    Integer i;
    Integer j;
    Integer k;
    Integer s;
    double x;
    double result;

    i = remainder(a - 1, n) + 1;
    j = remainder(bx - 1, n) + 1;
    s = 1;
    if (a > n) {
        s = -1;
    }
    x = 3.0 * d(i) * d(j);
    for (k = 1; k <= n; ++k) {
        x = x + cubic_force(f3.data(), i, j, k) * d(k) / w(k);
    }
    result = static_cast<double>(s) * b * x;
    return result;
}


double linear_signed_mixed(Integer n, double b, double* w_data, double* d_data, double* z_data,
    Integer a, Integer bx)
{
    ArrayView<double, 1> w{w_data, {n}, {1}};
    ArrayView<double, 1> d{d_data, {n}, {1}};
    ArrayView<double, 3> z{z_data, {n, n, 2}, {1, 1, 1}};
    Integer i;
    Integer j;
    Integer k;
    Integer s;
    Integer t;
    double x;
    double result;

    i = remainder(a - 1, n) + 1;
    j = remainder(bx - 1, n) + 1;
    s = 1;
    t = 1;
    if (a > n) {
        s = -1;
    }
    if (bx > n) {
        t = -1;
    }
    x = 0.0;
    for (k = 1; k <= n; ++k) {
        x = x + d(k) / w(k) * (-d(k) * z(i, j, 1) * (w(i) / w(j) + static_cast<double>(s * t)) + d(j) * z(k, i, 1) - static_cast<double>(s * t) * d(i) * z(k, j, 1));
    }
    result = 4.0 * b * b * x;
    return result;
}

// Exact cluster residue divided by target multiplicity within the
// ordered cycle. Fixing the first index in the target reduces the
// four-index contraction from O(N^4) to O(m_target*N^3).
double linear_frequency_weight(Integer nd, Integer k, Integer* index_data, Integer* mask_data,
    double* e_data, double center)
{
    ArrayView<Integer, 1> index{index_data, {4}, {1}};
    ArrayView<Integer, 1> mask{mask_data, {nd}, {1}};
    ArrayView<double, 1> e{e_data, {nd}, {1}};
    Integer a;
    Integer b;
    Integer j;
    double prod;
    double s1;
    double s2;
    double s3;
    double x;
    double result;

    b = 0;
    prod = 1.0;
    s1 = 0.0;
    s2 = 0.0;
    s3 = 0.0;
    for (a = 1; a <= k; ++a) {
        j = index(a);
        if (mask(j) == 1) {
            b = b + 1;
        } else {
            x = 1.0 / (center - e(j));
            prod = prod * x;
            s1 = s1 + x;
            s2 = s2 + x * x;
            s3 = s3 + x * x * x;
        }
    }
    result = 0.0;
    if (b == 1) {
        result = prod;
    }
    if (b == 2) {
        result = -prod * s1;
    }
    if (b == 3) {
        result = prod * (s1 * s1 + s2) * 0.5;
    }
    if (b == 4) {
        result = -prod * (cube(s1) + 3.0 * s1 * s2 + 2.0 * s3) / 6.0;
    }
    if (b > 0) {
        result = result / static_cast<double>(b);
    }
    return result;
}

// Fixed-degree molecular monomial index; no oscillator basis.
Integer monomial_index(Integer m, Integer* vm_data, Integer* a_data, Integer* off_data, Integer* nang_data)
{
    ArrayView<Integer, 1> vm{vm_data, {4}, {1}};
    ArrayView<Integer, 1> a{a_data, {3}, {1}};
    ArrayView<Integer, 1> off{off_data, {5}, {0}};
    ArrayView<Integer, 1> nang{nang_data, {5}, {0}};
    Integer t_storage[4];
    ArrayView<Integer, 1> t{t_storage, {4}, {1}};
    Integer i;
    Integer j;
    Integer k;
    Integer h;
    Integer r;
    Integer g;
    Integer a1;
    Integer a2;
    Integer a3;
    Integer ap;

    for (i = 1; i <= m; ++i) {
        t(i) = vm(i);
    }
    for (i = 1; i <= m; ++i) {
        for (j = i + 1; j <= m; ++j) {
            if (t(i) > t(j)) {
                h = t(i);
                t(i) = t(j);
                t(j) = h;
            }
        }
    }
    r = 0;
    for (i = 1; i <= m; ++i) {
        r = r + binomial(t(i) + i - 2, i);
    }
    g = a(1) + a(2) + a(3);
    ap = 0;
    for (k = 0; k <= g; ++k) {
        for (a1 = 0; a1 <= k; ++a1) {
            for (a2 = 0; a2 <= k - a1; ++a2) {
                a3 = k - a1 - a2;
                ap = ap + 1;
                if (a1 == a(1) && a2 == a(2) && a3 == a(3)) {
                    return off(m) + r * nang(m) + ap;
                }
            }
        }
    }
    return off(m) + r * nang(m) + ap;
}


void monomial_basis(Integer n, Integer nl, Integer* len_data, Integer* vm_data, Integer* am_data,
    Integer* off_data, Integer* nang_data, Integer& ierr)
{
    ArrayView<Integer, 1> len{len_data, {nl}, {1}};
    ArrayView<Integer, 2> vm{vm_data, {4, nl}, {1, 1}};
    ArrayView<Integer, 2> am{am_data, {3, nl}, {1, 1}};
    ArrayView<Integer, 1> off{off_data, {5}, {0}};
    ArrayView<Integer, 1> nang{nang_data, {5}, {0}};
    Integer m;
    Integer g;
    Integer gmax;
    Integer a;
    Integer b;
    Integer c;
    Integer k;
    Integer l;
    Integer j;
    Integer word_storage[4];
    ArrayView<Integer, 1> word{word_storage, {4}, {1}};
    Integer id;

    ierr = 1;
    id = 0;
    for (m = 0; m <= 4; ++m) {
        off(m) = id;
        gmax = std::min<Integer>(4, 6 - m);
        nang(m) = binomial(gmax + 3, 3);
        for (k = 1; k <= 4; ++k) {
            word(k) = 1;
        }
        bool more_words;
        do {
            for (g = 0; g <= gmax; ++g) {
                for (a = 0; a <= g; ++a) {
                    for (b = 0; b <= g - a; ++b) {
                        c = g - a - b;
                        id = id + 1;
                        if (id > nl) {
                            return;
                        }
                        len(id) = m;
                        for (k = 1; k <= 4; ++k) {
                            vm(k, id) = 0;
                        }
                        for (k = 1; k <= m; ++k) {
                            vm(k, id) = word(k);
                        }
                        am(1, id) = a;
                        am(2, id) = b;
                        am(3, id) = c;
                    }
                }
            }
            more_words = false;
            for (k = 1; k <= m; ++k) {
                l = 2 * n;
                if (k < m) {
                    l = word(k + 1);
                }
                if (word(k) < l) {
                    word(k) = word(k) + 1;
                    for (j = 1; j <= k - 1; ++j) {
                        word(j) = 1;
                    }
                    more_words = true;
                    break;
                }
            }
        } while (more_words);
    }
    if (id != nl) {
        return;
    }
    ierr = 0;
}

// Literal q=(a*+a)/sqrt(2), p=i(a*-a)/sqrt(2) substitution.
void add_monomial(Integer n, Integer nl, Integer* off_data, Integer* nang_data, Integer m,
    Integer* mode_data, Integer* mom_data, Integer g, Integer* axis_data, double c, Complex* h_data)
{
    ArrayView<Integer, 1> off{off_data, {5}, {0}};
    ArrayView<Integer, 1> nang{nang_data, {5}, {0}};
    ArrayView<Integer, 1> mode{mode_data, {4}, {1}};
    ArrayView<Integer, 1> mom{mom_data, {4}, {1}};
    ArrayView<Integer, 1> axis{axis_data, {4}, {1}};
    ArrayView<Complex, 1> h{h_data, {nl}, {1}};
    Integer mask;
    Integer k;
    Integer id;
    Integer v_storage[4];
    ArrayView<Integer, 1> v{v_storage, {4}, {1}};
    Integer a_storage[3];
    ArrayView<Integer, 1> a{a_storage, {3}, {1}};
    Complex x;
    constexpr Complex ii = Complex{0.0, 1.0};

    if (c == 0.0) {
        return;
    }
    for (k = 1; k <= 3; ++k) {
        a(k) = 0;
    }
    for (k = 1; k <= g; ++k) {
        a(axis(k)) = a(axis(k)) + 1;
    }
    for (mask = 0; mask <= (Integer{1} << (m)) - 1; ++mask) {
        x = c / std::pow(2.0, static_cast<double>(m) * 0.5);
        for (k = 1; k <= m; ++k) {
            v(k) = mode(k);
            if (bit_test(mask, k - 1)) {
                v(k) = v(k) + n;
            }
            if (mom(k) != 0) {
                if (bit_test(mask, k - 1)) {
                    x = -ii * x;
                } else {
                    x = ii * x;
                }
            }
        }
        id = monomial_index(m, v.data(), a.data(), off.data(), nang.data());
        h(id) = h(id) + x;
    }
}

// Fixed algebraic principal contact i[S,H]: canonical vibrational
// bracket and body-fixed angular bracket. Higher Moyal terms are
// precisely the relative kappa^4 corrections excluded here.
void poisson_bracket(Integer n, Integer nl, Integer* len_data, Integer* vm_data, Integer* am_data,
    Integer* off_data, Integer* nang_data, Complex* s_data, Complex* h_data, Complex* t_data)
{
    ArrayView<Integer, 1> len{len_data, {nl}, {1}};
    ArrayView<Integer, 2> vm{vm_data, {4, nl}, {1, 1}};
    ArrayView<Integer, 2> am{am_data, {3, nl}, {1, 1}};
    ArrayView<Integer, 1> off{off_data, {5}, {0}};
    ArrayView<Integer, 1> nang{nang_data, {5}, {0}};
    ArrayView<Complex, 1> s{s_data, {nl}, {1}};
    ArrayView<Complex, 1> h{h_data, {nl}, {1}};
    ArrayView<Complex, 1> t{t_data, {nl}, {1}};
    Integer i;
    Integer j;
    Integer u;
    Integer v;
    Integer k;
    Integer l;
    Integer m;
    Integer g;
    Integer ga;
    Integer gb;
    Integer ma;
    Integer mb;
    Integer idx;
    Integer a;
    Integer b;
    Integer c;
    Integer sgn;
    Integer fac;
    Integer anew_storage[3];
    ArrayView<Integer, 1> anew{anew_storage, {3}, {1}};
    Integer vnew_storage[4];
    ArrayView<Integer, 1> vnew{vnew_storage, {4}, {1}};
    Complex x;
    constexpr Complex ii = Complex{0.0, 1.0};

    for (i = 1; i <= nl; ++i) {
        t(i) = Complex{0.0, 0.0};
    }
    for (i = 1; i <= nl; ++i) {
        if (std::abs(s(i)) < 1e-28) {
            continue;
        }
        ma = len(i);
        ga = am(1, i) + am(2, i) + am(3, i);
        for (j = 1; j <= nl; ++j) {
            if (std::abs(h(j)) < 1e-28) {
                continue;
            }
            mb = len(j);
            gb = am(1, j) + am(2, j) + am(3, j);
            x = s(i) * h(j);
            m = ma + mb - 2;
            g = ga + gb;
            if (m >= 0 && m <= 4 && g <= 4 && m + g <= 6) {
                for (u = 1; u <= ma; ++u) {
                    for (v = 1; v <= mb; ++v) {
                        a = vm(u, i);
                        b = vm(v, j);
                        if (std::abs(a - b) != n) {
                            continue;
                        }
                        sgn = 1;
                        if (a > n) {
                            sgn = -1;
                        }
                        l = 0;
                        for (k = 1; k <= ma; ++k) {
                            if (k == u) {
                                continue;
                            }
                            l = l + 1;
                            vnew(l) = vm(k, i);
                        }
                        for (k = 1; k <= mb; ++k) {
                            if (k == v) {
                                continue;
                            }
                            l = l + 1;
                            vnew(l) = vm(k, j);
                        }
                        for (k = 1; k <= 3; ++k) {
                            anew(k) = am(k, i) + am(k, j);
                        }
                        idx = monomial_index(m, vnew.data(), anew.data(), off.data(), nang.data());
                        t(idx) = t(idx) - ii * static_cast<double>(sgn) * x;
                    }
                }
            }
            m = ma + mb;
            g = ga + gb - 1;
            if (ga > 0 && gb > 0 && m <= 4 && g <= 4 && m + g <= 6) {
                for (k = 1; k <= ma; ++k) {
                    vnew(k) = vm(k, i);
                }
                for (k = 1; k <= mb; ++k) {
                    vnew(ma + k) = vm(k, j);
                }
                for (a = 1; a <= 3; ++a) {
                    for (b = 1; b <= 3; ++b) {
                        if (a == b) {
                            continue;
                        }
                        c = 6 - a - b;
                        fac = levi_civita(a, b, c) * am(a, i) * am(b, j);
                        if (fac == 0) {
                            continue;
                        }
                        for (k = 1; k <= 3; ++k) {
                            anew(k) = am(k, i) + am(k, j);
                        }
                        anew(a) = anew(a) - 1;
                        anew(b) = anew(b) - 1;
                        anew(c) = anew(c) + 1;
                        idx = monomial_index(m, vnew.data(), anew.data(), off.data(), nang.data());
                        t(idx) = t(idx) + static_cast<double>(fac) * x;
                    }
                }
            }
        }
    }
}

// One of the five fixed principal algebraic contacts. The inverse
// is a scalar frequency denominator; resonant terms remain intact.
void watson_contact(Integer n, Integer nl, double* w_data, Integer m, Integer g, double tol,
    Integer* len_data, Integer* vm_data, Integer* am_data, Integer* off_data, Integer* nang_data,
    Complex* h_data, Complex* s_data, Complex* t_data, Complex* u_data, Integer& ierr)
{
    ArrayView<double, 1> w{w_data, {n}, {1}};
    ArrayView<Integer, 1> len{len_data, {nl}, {1}};
    ArrayView<Integer, 2> vm{vm_data, {4, nl}, {1, 1}};
    ArrayView<Integer, 2> am{am_data, {3, nl}, {1, 1}};
    ArrayView<Integer, 1> off{off_data, {5}, {0}};
    ArrayView<Integer, 1> nang{nang_data, {5}, {0}};
    ArrayView<Complex, 1> h{h_data, {nl}, {1}};
    ArrayView<Complex, 1> s{s_data, {nl}, {1}};
    ArrayView<Complex, 1> t{t_data, {nl}, {1}};
    ArrayView<Complex, 1> u{u_data, {nl}, {1}};
    Integer i;
    Integer k;
    Integer j;
    Integer gdeg;
    Integer depth;
    double gap;
    double fact;
    constexpr Complex ii = Complex{0.0, 1.0};

    ierr = 0;
    for (i = 1; i <= nl; ++i) {
        s(i) = Complex{0.0, 0.0};
        t(i) = h(i);
        gdeg = am(1, i) + am(2, i) + am(3, i);
        if (len(i) != m || gdeg != g) {
            continue;
        }
        gap = 0.0;
        for (k = 1; k <= m; ++k) {
            j = vm(k, i);
            if (j <= n) {
                gap = gap + w(j);
            } else {
                gap = gap - w(j - n);
            }
        }
        if (std::abs(gap) > tol) {
            s(i) = -ii * h(i) / gap;
        }
    }
    fact = 1.0;
    for (depth = 1; depth <= 6; ++depth) {
        fact = fact * static_cast<double>(depth);
        poisson_bracket(n, nl, len.data(), vm.data(), am.data(), off.data(), nang.data(), s.data(), t.data(), u.data());
        for (i = 1; i <= nl; ++i) {
            h(i) = h(i) + u(i) / fact;
            t(i) = u(i);
        }
    }
    // Enforce the exact off-block cancellation, not a frequency shift.
    for (i = 1; i <= nl; ++i) {
        gdeg = am(1, i) + am(2, i) + am(3, i);
        if (len(i) != m || gdeg != g) {
            continue;
        }
        gap = 0.0;
        for (k = 1; k <= m; ++k) {
            j = vm(k, i);
            if (j <= n) {
                gap = gap + w(j);
            } else {
                gap = gap - w(j - n);
            }
        }
        if (std::abs(gap) > tol) {
            h(i) = Complex{0.0, 0.0};
        }
    }
}

// Explicit fixed principal Watson-Aliev algebraic construction in
// primitive F3,F4, frequencies, Coriolis and inertia derivatives.
// Five contacts S12,S13,S14,S21,S22; no oscillator state sum,
// effective-metric Taylor bank, numerical derivative or upper order.
void principal_contact(Integer n, double* w_data, double* b_data, double* f3_data, double* f4_data,
    double* z_data, double* m1_data, double* m2_data, double* b1_data, double* b2_data, double kin,
    double tol, Integer nl, Integer* len_data, Integer* vm_data, Integer* am_data, Integer* off_data,
    Integer* nang_data, Complex* h_data, Complex* s_data, Complex* t_data, Complex* u_data,
    Integer& ierr)
{
    ArrayView<double, 1> w{w_data, {n}, {1}};
    ArrayView<double, 1> b{b_data, {3}, {1}};
    ArrayView<double, 1> f3{f3_data, {1}, {1}};
    ArrayView<double, 1> f4{f4_data, {1}, {1}};
    ArrayView<double, 3> z{z_data, {3, n, n}, {1, 1, 1}};
    ArrayView<double, 3> m1{m1_data, {n, 3, 3}, {1, 1, 1}};
    ArrayView<double, 4> m2{m2_data, {n, n, 3, 3}, {1, 1, 1, 1}};
    ArrayView<double, 3> b1{b1_data, {n, 3, 3}, {1, 1, 1}};
    ArrayView<double, 4> b2{b2_data, {n, n, 3, 3}, {1, 1, 1, 1}};
    ArrayView<Integer, 1> len{len_data, {nl}, {1}};
    ArrayView<Integer, 2> vm{vm_data, {4, nl}, {1, 1}};
    ArrayView<Integer, 2> am{am_data, {3, nl}, {1, 1}};
    ArrayView<Integer, 1> off{off_data, {5}, {0}};
    ArrayView<Integer, 1> nang{nang_data, {5}, {0}};
    ArrayView<Complex, 1> h{h_data, {nl}, {1}};
    ArrayView<Complex, 1> s{s_data, {nl}, {1}};
    ArrayView<Complex, 1> t{t_data, {nl}, {1}};
    ArrayView<Complex, 1> u{u_data, {nl}, {1}};
    Integer i;
    Integer j;
    Integer k;
    Integer l;
    Integer a;
    Integer bx;
    Integer mode_storage[5];
    ArrayView<Integer, 1> mode{mode_storage, {5}, {1}};
    Integer mom_storage[4];
    ArrayView<Integer, 1> mom{mom_storage, {4}, {1}};
    Integer axis_storage[4];
    ArrayView<Integer, 1> axis{axis_storage, {4}, {1}};
    Integer idx;
    Integer p;
    Integer r;
    Integer fac;
    Integer aa_storage[3];
    ArrayView<Integer, 1> aa{aa_storage, {3}, {1}};
    Integer vv_storage[4];
    ArrayView<Integer, 1> vv{vv_storage, {4}, {1}};
    double x_storage[(3) * 3];
    ArrayView<double, 2> x{x_storage, {3, 3}, {1, 1}};
    double c;

    monomial_basis(n, nl, len.data(), vm.data(), am.data(), off.data(), nang.data(), ierr);
    if (ierr != 0) {
        return;
    }
    for (i = 1; i <= nl; ++i) {
        h(i) = Complex{0.0, 0.0};
    }
    for (i = 1; i <= 4; ++i) {
        mom(i) = 0;
    }
    for (i = 1; i <= 3; ++i) {
        aa(i) = 0;
    }
    for (i = 1; i <= n; ++i) {
        vv(1) = i;
        vv(2) = n + i;
        idx = monomial_index(2, vv.data(), aa.data(), off.data(), nang.data());
        h(idx) = w(i);
    }
    for (a = 1; a <= 3; ++a) {
        axis(1) = a;
        axis(2) = a;
        add_monomial(n, nl, off.data(), nang.data(), 0, mode.data(), mom.data(), 2, axis.data(), b(a), h.data());
    }
    for (i = 1; i <= n; ++i) {
        mode(1) = i;
        for (a = 1; a <= 3; ++a) {
            for (bx = 1; bx <= 3; ++bx) {
                axis(1) = a;
                axis(2) = bx;
                add_monomial(n, nl, off.data(), nang.data(), 1, mode.data(), mom.data(), 2, axis.data(), b1(i, a, bx), h.data());
            }
        }
        for (j = 1; j <= i; ++j) {
            mode(2) = j;
            fac = 1;
            if (i == j) {
                fac = 2;
            }
            for (a = 1; a <= 3; ++a) {
                for (bx = 1; bx <= 3; ++bx) {
                    axis(1) = a;
                    axis(2) = bx;
                    c = b2(i, j, a, bx) / static_cast<double>(fac);
                    add_monomial(n, nl, off.data(), nang.data(), 2, mode.data(), mom.data(), 2, axis.data(), c, h.data());
                }
            }
        }
    }
    p = 0;
    for (i = 1; i <= n; ++i) {
        for (j = 1; j <= i; ++j) {
            for (k = 1; k <= j; ++k) {
                p = p + 1;
                mode(1) = i;
                mode(2) = j;
                mode(3) = k;
                fac = 1;
                if (i == j || j == k) {
                    fac = 2;
                }
                if (i == k) {
                    fac = 6;
                }
                c = f3(p) / static_cast<double>(fac);
                add_monomial(n, nl, off.data(), nang.data(), 3, mode.data(), mom.data(), 0, axis.data(), c, h.data());
                inverse_inertia_derivative(n, 3, mode.data(), b.data(), kin, m1.data(), m2.data(), x.data(), ierr);
                if (ierr != 0) {
                    return;
                }
                for (a = 1; a <= 3; ++a) {
                    for (bx = 1; bx <= 3; ++bx) {
                        axis(1) = a;
                        axis(2) = bx;
                        c = x(a, bx) / static_cast<double>(fac);
                        add_monomial(n, nl, off.data(), nang.data(), 3, mode.data(), mom.data(), 2, axis.data(), c, h.data());
                    }
                }
            }
        }
    }
    p = 0;
    for (i = 1; i <= n; ++i) {
        for (j = 1; j <= i; ++j) {
            for (k = 1; k <= j; ++k) {
                for (l = 1; l <= k; ++l) {
                    p = p + 1;
                    mode(1) = i;
                    mode(2) = j;
                    mode(3) = k;
                    mode(4) = l;
                    fac = 1;
                    r = 1;
                    for (a = 2; a <= 4; ++a) {
                        if (mode(a) == mode(a - 1)) {
                            r = r + 1;
                        } else {
                            r = 1;
                        }
                        fac = fac * r;
                    }
                    c = f4(p) / static_cast<double>(fac);
                    add_monomial(n, nl, off.data(), nang.data(), 4, mode.data(), mom.data(), 0, axis.data(), c, h.data());
                }
            }
        }
    }
    for (a = 1; a <= 3; ++a) {
        for (i = 1; i <= n; ++i) {
            for (j = 1; j <= n; ++j) {
                if (z(a, i, j) == 0.0) {
                    continue;
                }
                mode(1) = j;
                mode(2) = i;
                mom(1) = 0;
                mom(2) = 1;
                mom(3) = 0;
                mom(4) = 0;
                axis(1) = a;
                c = 2.0 * b(a) * z(a, i, j) * std::sqrt(w(i) / w(j));
                add_monomial(n, nl, off.data(), nang.data(), 2, mode.data(), mom.data(), 1, axis.data(), c, h.data());
                for (k = 1; k <= n; ++k) {
                    mode(3) = k;
                    for (bx = 1; bx <= 3; ++bx) {
                        axis(1) = bx;
                        c = 2.0 * b1(k, bx, a) * z(a, i, j) * std::sqrt(w(i) / w(j));
                        add_monomial(n, nl, off.data(), nang.data(), 3, mode.data(), mom.data(), 1, axis.data(), c, h.data());
                    }
                }
                for (k = 1; k <= n; ++k) {
                    for (l = 1; l <= n; ++l) {
                        if (z(a, k, l) == 0.0) {
                            continue;
                        }
                        mode(3) = l;
                        mode(4) = k;
                        mom(4) = 1;
                        c = b(a) * z(a, i, j) * z(a, k, l) * std::sqrt(w(i) * w(k) / (w(j) * w(l)));
                        add_monomial(n, nl, off.data(), nang.data(), 4, mode.data(), mom.data(), 0, axis.data(), c, h.data());
                    }
                }
            }
        }
    }
    watson_contact(n, nl, w.data(), 1, 2, tol, len.data(), vm.data(), am.data(), off.data(), nang.data(), h.data(), s.data(), t.data(), u.data(), ierr);
    watson_contact(n, nl, w.data(), 1, 3, tol, len.data(), vm.data(), am.data(), off.data(), nang.data(), h.data(), s.data(), t.data(), u.data(), ierr);
    watson_contact(n, nl, w.data(), 1, 4, tol, len.data(), vm.data(), am.data(), off.data(), nang.data(), h.data(), s.data(), t.data(), u.data(), ierr);
    watson_contact(n, nl, w.data(), 2, 1, tol, len.data(), vm.data(), am.data(), off.data(), nang.data(), h.data(), s.data(), t.data(), u.data(), ierr);
    watson_contact(n, nl, w.data(), 2, 2, tol, len.data(), vm.data(), am.data(), off.data(), nang.data(), h.data(), s.data(), t.data(), u.data(), ierr);
}


Integer binomial(Integer n, Integer k)
{
    Integer j;
    Integer m;
    Integer result;

    result = 0;
    if (k < 0 || n < k) {
        return result;
    }
    result = 1;
    m = std::min<Integer>(k, n - k);
    for (j = 1; j <= m; ++j) {
        if (static_cast<double>(result) * static_cast<double>(n - m + j) > 9e+18) {
            result = -1;
            return result;
        }
        result = result * (n - m + j) / j;
    }
    return result;
}

// Physical inverse-inertia derivative from the exact quadratic
// rectilinear Schur inertia. At most 32 small 3 by 3 matrices;
// no N**5 derivative bank or full kinetic metric is allocated.
// Leibniz subsets are labelled, retaining repeated-mode factors.
void inverse_inertia_derivative(Integer n, Integer r, Integer* mode_data, double* b_data, double kin,
    double* m1_data, double* m2_data, double* x_data, Integer& ierr)
{
    ArrayView<Integer, 1> mode{mode_data, {5}, {1}};
    ArrayView<double, 1> b{b_data, {3}, {1}};
    ArrayView<double, 3> m1{m1_data, {n, 3, 3}, {1, 1, 1}};
    ArrayView<double, 4> m2{m2_data, {n, n, 3, 3}, {1, 1, 1, 1}};
    ArrayView<double, 2> x{x_data, {3, 3}, {1, 1}};
    Integer mask;
    Integer rest;
    Integer i;
    Integer j;
    Integer a;
    Integer bx;
    Integer c;
    Integer biti;
    Integer bitj;
    Integer limit;
    double d_storage[(3) * (3) * (32)];
    ArrayView<double, 3> d{d_storage, {3, 3, 32}, {1, 1, 0}};
    double value;

    ierr = 1;
    if (n < 1 || n > 384 || r < 0 || r > 5) {
        return;
    }
    if (kin <= 0.0) {
        return;
    }
    for (i = 1; i <= r; ++i) {
        if (mode(i) < 1 || mode(i) > n) {
            return;
        }
    }
    limit = (Integer{1} << (r)) - 1;
    for (a = 1; a <= 3; ++a) {
        for (bx = 1; bx <= 3; ++bx) {
            d(a, bx, 0) = 0.0;
        }
        d(a, a, 0) = b(a);
    }
    for (mask = 1; mask <= limit; ++mask) {
        for (a = 1; a <= 3; ++a) {
            for (bx = 1; bx <= 3; ++bx) {
                value = 0.0;
                for (i = 1; i <= r; ++i) {
                    biti = (Integer{1} << (i - 1));
                    if (bit_and(mask, biti) == 0) {
                        continue;
                    }
                    rest = mask - biti;
                    for (c = 1; c <= 3; ++c) {
                        value = value - m1(mode(i), a, c) * d(c, bx, rest);
                    }
                    for (j = i + 1; j <= r; ++j) {
                        bitj = (Integer{1} << (j - 1));
                        if (bit_and(mask, bitj) == 0) {
                            continue;
                        }
                        rest = mask - biti - bitj;
                        for (c = 1; c <= 3; ++c) {
                            value = value - m2(mode(i), mode(j), a, c) * d(c, bx, rest);
                        }
                    }
                }
                d(a, bx, mask) = 2.0 * b(a) * value / kin;
            }
        }
    }
    for (a = 1; a <= 3; ++a) {
        for (bx = 1; bx <= 3; ++bx) {
            x(a, bx) = d(a, bx, limit);
        }
    }
    ierr = 0;
}

}  // namespace

// Export a narrow C ABI for the Python wrapper.
#if defined(_WIN32)
#define LOCK_BETA_EXPORT __declspec(dllexport)
#else
#define LOCK_BETA_EXPORT __attribute__((visibility("default")))
#endif

extern "C" {
LOCK_BETA_EXPORT void lock_beta_normal_field(Integer* na, Integer* n, Integer* axes, double* mass,
    double* crd, double* evec, double* w, double* kin, double* xscal, double* b, double* z,
    double* m1, double* m2, double* b1, double* b2, double* b3, double* v0, double* dv, Integer* ierr)
{
    normal_field_derivatives(*na, *n, axes, mass, crd, evec, w, *kin, *xscal, b, z, m1, m2, b1, b2, b3, v0, dv, *ierr);
}

LOCK_BETA_EXPORT void lock_beta_asymmetric(Integer* n, Integer* nt, Integer* target, Integer* ired,
    double* w, double* b, double* f3, double* f4, double* z, double* b1, double* b2, double* b3,
    double* beta, double* parts, Integer* ierr)
{
    asymmetric_beta(*n, *nt, target, *ired, w, b, f3, f4, z, b1, b2, b3, beta, parts, *ierr);
}

LOCK_BETA_EXPORT void lock_beta_linear(Integer* n, double* b, double* w, double* c, double* f3,
    double* f4, double* z, double* beta, Integer* ierr)
{
    linear_beta(*n, *b, w, c, f3, f4, z, beta, *ierr);
}

LOCK_BETA_EXPORT void lock_beta_contact(Integer* n, double* w, double* b, double* f3, double* f4,
    double* z, double* m1, double* m2, double* b1, double* b2, double* kin, double* tol, Integer* nl,
    Integer* len, Integer* vm, Integer* am, Integer* off, Integer* nang, Complex* h, Complex* s,
    Complex* t, Complex* u, Integer* ierr)
{
    principal_contact(*n, w, b, f3, f4, z, m1, m2, b1, b2, *kin, *tol, *nl, len, vm, am, off, nang, h, s, t, u, *ierr);
}

LOCK_BETA_EXPORT void lock_beta_watson_weights(double* b, Integer* ired, double* w, Integer* ierr)
{
    watson_weights(b, *ired, w, *ierr);
}
}
