program qualification
implicit none
integer l,li,lj,mi,m,mj,d,repeat,count
integer, parameter :: probes(8)=(/0,16,17,33,65,129,256,257/)
real*8, external :: a3j,matrix_a3j_reference
real*8 actual,reference
call logfact()
count=0
do repeat=1,2
 do l=0,32
  do d=-2,2
   lj=l+d
   do mi=-2,2
    do m=-l-1,l+1
     mj=-mi-m
     call compare(1,l,lj,mi,m,mj)
     call compare(1,l,lj,mi,m,mj+1)
    enddo
   enddo
  enddo
 enddo
enddo
do li=0,4
 do l=0,8
  do mi=-li,li
   call compare(li,l,l,mi,0,-mi)
  enddo
 enddo
enddo
do d=1,size(probes)
 l=probes(d)
 call compare(1,l,l+1,0,0,0)
 call compare(1,l,l+1,1,-l,l-1)
enddo
write(*,*) 'exact agreement for',count,'cached/reference comparisons'
contains
subroutine compare(li,l,lj,mi,m,mj)
 integer, intent(in) :: li,l,lj,mi,m,mj
 actual=a3j(li,l,lj,mi,m,mj)
 reference=matrix_a3j_reference(li,l,lj,mi,m,mj)
 if(actual/=reference) then
  write(*,*) li,l,lj,mi,m,mj,actual,reference
  stop 1
 endif
 count=count+1
end subroutine
end program
