// External timing adapter, linked to the unmodified official MESS library.
// Input/output is excluded from the measured interval. The same full-spectrum
// eigensolver called by MESS's direct master-equation method is invoked here.
#include "libmess/offload.hh"
#include "libmess/units.hh"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if(argc != 3) return 2;
    std::ifstream input(argv[1]);
    if(!input) return 3;
    std::string header; std::getline(input,header);
    int n; input >> n;
    const int k=std::stoi(argv[2]);
    if(n<k || k<1) return 4;
    Lapack::SymmetricMatrix matrix(n); matrix=0.;
    int i,j;double value;
    while(input >> i >> j >> value) matrix(i,j)=value;
    std::vector<double> times;
    Lapack::Vector values;
    for(int repeat=0;repeat<4;++repeat) {
        const auto start=std::chrono::steady_clock::now();
        Lapack::Matrix vectors;
        values=Offload::eigenvalues(matrix,&vectors);
        const double elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
        if(repeat) times.push_back(elapsed);
    }
    auto sorted=times;std::sort(sorted.begin(),sorted.end());
    std::cout << std::setprecision(17) << "{\"median_s\":" << sorted[1] << ",\"timings_s\":[";
    for(int r=0;r<3;++r) std::cout << (r ? ",":"") << times[r];
    std::cout << "],\"decay_s1\":[";
    for(int r=0;r<k;++r) std::cout << (r ? ",":"") << values[r]/Phys_const::herz;
    std::cout << "]}\n";
}
