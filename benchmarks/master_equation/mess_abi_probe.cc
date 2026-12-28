// Verify the integer ABI at actual LAPACK write boundaries, independently of
// successful linking or a library name. All original MESS declarations apply.
#include "libmess/lapack.hh"
#include "libmess/lapack.h"
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>

int main() {
    static_assert(sizeof(Lapack::int_t)==8,"MESS requires the ILP64 interface");
    Lapack::int_t n=2,one=1,info=INT64_C(0x1234567800000000);
    double packed[3]={4,1,3};
    dpptrf_('U',n,packed,info);
    if(info!=0 || std::abs(packed[0]-2)>1e-12 || std::abs(packed[1]-.5)>1e-12
            || std::abs(packed[2]-std::sqrt(2.75))>1e-12) return 2;
    Lapack::int_t pivot[2]={INT64_C(0x1234567800000000),INT64_C(0x1234567800000000)};
    double matrix[4]={4,1,1,3},rhs[2]={1,2};info=INT64_C(0x1234567800000000);
    dgesv_(n,one,matrix,n,pivot,rhs,n,info);
    if(info || pivot[0]<1 || pivot[0]>2 || pivot[1]<1 || pivot[1]>2) return 3;
    const double error=std::max(std::abs(rhs[0]-1./11),std::abs(rhs[1]-7./11));
    if(error>1e-12) return 4;
    std::cout<<std::setprecision(17)<<"{\"blas_integer_bytes\":8,\"cholesky_info\":0,\"lu_info\":0,\"lu_solution_error\":"<<error<<"}\n";
}
