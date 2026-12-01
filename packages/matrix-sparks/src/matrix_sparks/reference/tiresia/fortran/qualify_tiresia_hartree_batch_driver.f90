program qualification
use matrix_hartree_batch
implicit none
integer lmax0,lmax1,lmax2,khigh0,khigh1,npph,iph,t,count,i,seed_size
integer,parameter :: nsplmx=20,nspl1x=20,natneq=2,iord=8,ibl0=2,iblr=1,iq=2,lmaxx=8
integer,allocatable :: seed(:)
real*8 f0(8*81),f4(8*81),acc0(0:8,-8:8,20),acc1(0:8,-8:8,20,2),q2(-8:8,17),reference,r1,largest,error
real*8,allocatable :: a0(:,:,:),a1(:,:,:,:),q(:,:)
call random_seed(size=seed_size)
allocate(seed(seed_size))
seed=26102026
call random_seed(put=seed)
largest=0.d0
count=0
do lmax0=0,6
 do lmax1=0,5
  lmax2=max(lmax0,lmax1)
  allocate(a0(0:lmax0,-lmax0:lmax0,nsplmx),a1(0:lmaxx,-lmaxx:lmaxx,nspl1x,natneq))
  do khigh0=0,7
   do khigh1=0,7
    call random_number(f0)
    call random_number(f4)
    call random_number(a0)
    call random_number(a1)
    a0=a0-0.5d0
    a1=a1-0.5d0
    do t=1,2
     npph=1
     if(t==2)npph=17
     allocate(q(-lmax2:lmax2,npph))
     call random_number(q)
     q=q-0.5d0
     r1=0.37d0
     call prepare_hartree(lmax1,khigh1,f4,r1,q,a1,lmax0,khigh0,f0,a0, &
                         nsplmx,nspl1x,natneq,iord,lmax2,npph,ibl0,iblr,iq,lmaxx)
     do iph=1,npph
      call upstream(lmax1,khigh1,f4,r1,q,a1,lmax0,khigh0,f0,a0, &
                    nsplmx,nspl1x,natneq,iord,lmax2,npph,ibl0,iblr,iq,lmaxx,iph,reference)
      error=abs(reference-hartree_phi(iph))/(1.d0+abs(reference))
      largest=max(largest,error)
      if(error>5.d-13)stop 1
      count=count+1
     enddo
     deallocate(q)
    enddo
   enddo
  enddo
  deallocate(a0,a1)
 enddo
enddo
write(*,*)'passed',count,'Hartree values; maximum scaled error',largest
end program
