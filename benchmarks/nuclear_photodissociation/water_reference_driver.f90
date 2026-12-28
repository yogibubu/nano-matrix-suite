module variable
real(8) :: ama=1.007825d0,amb=15.99491d0,amc=1.007825d0
real(8),parameter :: pi=acos(-1d0)
end module
program reference
implicit none
real(8) r1,r2,c,h(4,4),e(4),b(2),d(2)
integer i,j,ios
open(10,file='reference_points.txt')
open(11,file='fortran_reference.txt')
do
read(10,*,iostat=ios)r1,r2,c
if(ios/=0)exit
call h2odiapes(r1,r2,c,h,e)
call dipleXB(r1,r2,c,b)
call dipleXD(r1,r2,c,d)
write(11,'(24ES26.17)')((h(i,j),j=1,4),i=1,4),e,b,d
enddo
end program
