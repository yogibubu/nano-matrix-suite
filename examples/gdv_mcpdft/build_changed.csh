#!/usr/bin/env tcsh
# Compile only the named routines in the private MC build.
if ($#argv < 2) exit 2
umask 027
setenv gdvroot /home/enzo/gaussian_versions/gdv.j32
source $gdvroot/gdv/bsd/gdv.login
set path = (/opt/nvidia/hpc_sdk/Linux_x86_64/21.7/compilers/bin $path)
if ($?MATRIX_GDV_BUILD) then
  set build = "$MATRIX_GDV_BUILD"
else
  set build = /local/scratch/home/enzo/gdv-mcpdft-20261225/build
endif
cd $build
set mflags = (`$gdvroot/gdv/bsd/set-mflags`)
set link = $1
shift
if (! -d changed-$link) mkdir changed-$link
cd changed-$link
gau-fsplit ../$link.F
if ($status != 0) exit 1
foreach name ($argv)
  make -f $gdvroot/gdv/bsd/gdv.make $mflags $name.o
  if ($status != 0) exit 1
  ar rv ../$link.a $name.o
  if ($status != 0) exit 1
end
cd ..
gau-ranlib $link.a
if ($status != 0) exit 1
make -f $gdvroot/gdv/bsd/gdv.make $mflags -W $link.F $link.exe
if ($status != 0) exit 1
chmod 750 $link.exe
