program qualify
use modul_orbread
implicit none
integer i,j,k,t,n,seed_size
integer, allocatable :: seed(:)
real*8 oldmo(8),newmo(8),oldgrad(8,3),newgrad(8,3),point(3),err,largest,started,finished
natom=2
nflag=0
nstates=8
coefftot=70
lmaxx=4
lmax=4
allocate(punt(2),nccgto(2),nprim(5,2),alfa(20,2),coef(20,2),Lmat(5,2))
allocate(frad_cgto(5,2),fradg_cgto(5,2),cfmo(70,8),array_cgto(35,2))
allocate(array_cfmo(560),fbas(70),grbas(70,3),occno(8))
call random_seed(size=seed_size)
allocate(seed(seed_size))
seed=26102026
call random_seed(put=seed)
xat=0.d0
yat=0.d0
zat=0.d0
xat(2)=1.3d0
yat(2)=0.4d0
zat(2)=-0.7d0
nprim=4
nccgto=5
punt=20
do i=1,2
 do j=1,5
  Lmat(j,i)=j-1
 enddo
enddo
call random_number(alfa)
alfa=alfa+0.1d0
call random_number(coef)
coef=coef-0.5d0
largest=0.d0
do t=1,3
 call random_number(array_cfmo)
 array_cfmo=array_cfmo-0.5d0
 if(t==2) then
  where(abs(array_cfmo)<0.35d0) array_cfmo=0.d0
 endif
 if(t==3) array_cfmo=0.d0
 call initialize_static_gto()
 do n=1,200
  call random_number(point)
  point=(point-0.5d0)*8.d0
  call orbden_reference(point(1),point(2),point(3),oldmo)
  call orbden(point(1),point(2),point(3),newmo)
  err=maxval(abs(oldmo-newmo))/(1.d0+maxval(abs(oldmo)))
  largest=max(largest,err)
  if(err>5.d-13) stop 1
  call orbgrad_reference(point(1),point(2),point(3),oldmo,oldgrad)
  call orbgrad(point(1),point(2),point(3),newmo,newgrad)
  err=maxval(abs(oldmo-newmo))/(1.d0+maxval(abs(oldmo)))
  largest=max(largest,err)
  if(err>5.d-13) stop 2
  err=maxval(abs(oldgrad-newgrad))/(1.d0+maxval(abs(oldgrad)))
  largest=max(largest,err)
  if(err>5.d-13) stop 3
 enddo
enddo
write(*,*) 'passed 600 points; maximum scaled error',largest
call random_number(array_cfmo)
array_cfmo=array_cfmo-0.5d0
where(abs(array_cfmo)<0.35d0) array_cfmo=0.d0
call initialize_static_gto()
point=(/0.3d0,0.2d0,-0.4d0/)
do t=1,3
 call cpu_time(started)
 do n=1,200000
  call orbgrad_reference(point(1),point(2),point(3),oldmo,oldgrad)
 enddo
 call cpu_time(finished)
 write(*,*) 'reference gradient CPU seconds',finished-started
 call cpu_time(started)
 do n=1,200000
  call orbgrad(point(1),point(2),point(3),newmo,newgrad)
 enddo
 call cpu_time(finished)
 write(*,*) 'candidate gradient CPU seconds',finished-started
enddo
end program
