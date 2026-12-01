module matrix_hartree_batch
  implicit none
  real*8, allocatable, save :: hartree_phi(:)
contains
subroutine prepare_hartree(lmax1,khigh1,f4,r1,q2,acc1,lmax0,khigh0,f0,acc0, &
                           nsplmx,nspl1x,natneq,iord,lmax2,npph,ibl0,iblr,iq,lmaxx)
  integer, intent(in) :: lmax1,khigh1,lmax0,khigh0,nsplmx,nspl1x,natneq,iord,lmax2,npph,ibl0,iblr,iq,lmaxx
  real*8, intent(in) :: f4(*),r1,q2(-lmax2:lmax2,npph),f0(*)
  real*8, intent(in) :: acc1(0:lmaxx,-lmaxx:lmaxx,nspl1x,natneq),acc0(0:lmax0,-lmax0:lmax0,nsplmx)
  real*8 :: angular(-lmax2:lmax2),local
  integer :: l,m,k,i,ip
  angular=0.d0
  i=0
  do l=0,lmax1
    do m=-l,l
      local=0.d0
      do k=1,khigh1
        i=i+1
        local=local+f4(i)*acc1(l,m,k+iblr,iq)/r1
      enddo
      angular(m)=angular(m)+local
    enddo
  enddo
  i=0
  do l=0,lmax0
    do m=-l,l
      local=0.d0
      do k=1,khigh0
        i=i+1
        local=local+f0(i)*acc0(l,m,k+ibl0)
      enddo
      angular(m)=angular(m)+local
    enddo
  enddo
  if (allocated(hartree_phi)) then
    if (size(hartree_phi)/=npph) deallocate(hartree_phi)
  endif
  if (.not.allocated(hartree_phi)) allocate(hartree_phi(npph))
  hartree_phi=0.d0
  do ip=1,npph
    do m=-lmax2,lmax2
      hartree_phi(ip)=hartree_phi(ip)+q2(m,ip)*angular(m)
    enddo
  enddo
end subroutine
end module
