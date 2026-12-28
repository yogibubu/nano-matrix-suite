"""Build a read-only molecular-grid exporter against the unmodified MESS library.

The generated driver adds output after set_pressure; no model, matrix or rate
routine is replaced. Run on the verified Mac Studio reference installation.
"""
from pathlib import Path
import hashlib,json,re,shlex,subprocess

EXPORT=r'''
        {
          std::ostringstream filename;
          filename << "snapshot_" << *t / Phys_const::kelv << "K_" << *p / Phys_const::atm << "atm.dat";
          std::ofstream snap(filename.str().c_str());
          snap.precision(17);
          snap << "HEADER " << MasterEquation::temperature() << " " << MasterEquation::energy_reference()
               << " " << MasterEquation::energy_step() << " " << Phys_const::incm << " " << Phys_const::herz
               << " " << Model::well_size() << " " << Model::bimolecular_size() << "\n";
          for(int w=0;w<Model::well_size();++w) {
            const MasterEquation::Well& well=MasterEquation::well(w);
            snap << "WELL " << w << " " << well.size() << " " << well.weight() << " " << well.collision_frequency() << " " << Model::well(w).weight(MasterEquation::temperature()) * std::exp((MasterEquation::energy_reference()-Model::well(w).ground())/MasterEquation::temperature()) << "\n";
            for(int i=0;i<well.size();++i)
              snap << "STATE " << i << " " << well.state_density(i) << " " << well.boltzman(i) << "\n";
            for(int i=0;i<well.size();++i) for(int j=i;j<well.size() && j-i<well.kernel_bandwidth;++j)
              snap << "KERNEL " << i << " " << j << " " << well.kernel(i,j) << "\n";
          }
          for(int b=0;b<Model::bimolecular_size();++b)
            snap << "BIMOLECULAR " << b << " " << Model::bimolecular(b).weight(MasterEquation::temperature()) * std::exp((MasterEquation::energy_reference()-Model::bimolecular(b).ground())/MasterEquation::temperature()) * Phys_const::cm * Phys_const::cm * Phys_const::cm << "\n";
          for(int b=0;b<Model::inner_barrier_size();++b) {
            snap << "INNER " << Model::inner_connect(b).first << " " << Model::inner_connect(b).second << " " << MasterEquation::inner_barrier(b).size() << "\n";
            for(int i=0;i<MasterEquation::inner_barrier(b).size();++i)
              snap << "NOS " << i << " " << MasterEquation::inner_barrier(b).state_number(i) << "\n";
          }
          for(int b=0;b<Model::outer_barrier_size();++b) {
            snap << "OUTER " << Model::outer_connect(b).first << " " << Model::outer_connect(b).second << " " << MasterEquation::outer_barrier(b).size() << "\n";
            for(int i=0;i<MasterEquation::outer_barrier(b).size();++i)
              snap << "NOS " << i << " " << MasterEquation::outer_barrier(b).state_number(i) << "\n";
          }
        }
'''
def main():
 if subprocess.check_output(['scutil','--get','ComputerName'],text=True).strip()!='Mac Studio di Vincenzo':raise SystemExit('verified Mac Studio required')
 root=Path(__file__).resolve().parents[2];build=root/'reference/mess-portable-build/build'
 driver=root/'reference/MESS/src/mess_driver.cc';s=driver.read_text()
 anchor='MasterEquation::set_pressure(*p);'
 if s.count(anchor)!=1:raise ValueError('reference driver hook is ambiguous')
 output=root/'qualification/mess_snapshot_adapter';output.mkdir(exist_ok=True)
 generated=output/'driver.cc';generated.write_text('#include <sstream>\n#include <chrono>\n#include <cstdlib>\n'+s.replace('  // Output\n', '  if(std::getenv("MATRIX_MESS_EXPORT_ONLY")) return 0;\n  // Output\n').replace(anchor,anchor+'if(!std::getenv("MATRIX_MESS_NO_SNAPSHOT"))'+EXPORT+'if(std::getenv("MATRIX_MESS_EXPORT_ONLY")) continue;').replace('method(rate_data, well_partition.back(), 0);', r'''const auto matrix_benchmark_start = std::chrono::steady_clock::now();
          method(rate_data, well_partition.back(), 0);
          const double matrix_benchmark_elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now()-matrix_benchmark_start).count();
          std::ofstream matrix_benchmark_timing("method_timing.dat",std::ios_base::app);
          matrix_benchmark_timing.precision(17);
          matrix_benchmark_timing << *t/Phys_const::kelv << " " << *p/Phys_const::atm << " " << matrix_benchmark_elapsed << "\n";'''))
 flags=(build/'CMakeFiles/mess.dir/flags.make').read_text()
 def flag(name):return shlex.split(re.search('^'+name+r' = (.*)$',flags,re.M).group(1))
 obj=output/'driver.o'
 subprocess.run(['/opt/homebrew/bin/g++-16',*flag('CXX_INCLUDES'),*flag('CXX_FLAGS'),'-c',str(generated),'-o',str(obj)],check=True)
 link=shlex.split((build/'CMakeFiles/mess.dir/link.txt').read_text())
 index=next(i for i,x in enumerate(link) if x.endswith('.o'));link[index]=str(obj)
 link[link.index('-o')+1]=str(output/'mess_snapshot')
 subprocess.run(link,cwd=build,check=True)
 info={'reference_driver_sha256':hashlib.sha256(driver.read_bytes()).hexdigest(),'generated_driver_sha256':hashlib.sha256(generated.read_bytes()).hexdigest(),'hook':'read-only export after set_pressure','reference_library_sha256':hashlib.sha256((build/'libmess_reference.a').read_bytes()).hexdigest()}
 (output/'identity.json').write_text(json.dumps(info,indent=2)+'\n');print(json.dumps(info))
if __name__=='__main__':main()
