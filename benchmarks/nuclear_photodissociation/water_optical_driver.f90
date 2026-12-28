module variable
real(8) :: ama=1.00782503223d0,amb=15.99491461957d0,amc=1.00782503223d0
real(8),parameter :: pi=acos(-1d0)
end module
program reference
implicit none
real(8) r,Rbig,c,XBtran,XDtran
integer ios
external XBtran,XDtran
open(10,file='reference_points.txt')
open(11,file='fortran_optical.txt')
do
read(10,*,iostat=ios)r,Rbig,c
if(ios/=0)exit
write(11,'(4ES26.17)') XBtran(r,Rbig,c,3),XBtran(r,Rbig,c,2),XDtran(r,Rbig,c,3),XDtran(r,Rbig,c,2)
enddo
end program
