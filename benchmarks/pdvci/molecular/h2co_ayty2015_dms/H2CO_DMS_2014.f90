program h2co_dms_2014
  implicit none

  integer :: ipar,nparam(3),info,i,j,iounit=10
  integer :: par_ind(6,300,3)
  real*8 :: f(3), coord(6), rho
  real*8 :: par(300,3)
  character(30) :: buf30
  !
  par_ind(:,:,:)=0.0d0
  par(:,:)=0.0d0
  !
  !read parameters
  !
  open(iounit,file='H2CO_DMS_2014.params',form='formatted',position='rewind')
  !
  read(iounit,*) nparam(1:3)
  !
  do ipar=1, nparam(1)
    read(iounit,*) buf30, par_ind(1:6,ipar,1), par(ipar,1)
  enddo
  !
  do ipar=1, nparam(2)
    read(iounit,*) buf30, par_ind(1:6,ipar,2), par(ipar,2)
  enddo
  !
  do ipar=1, nparam(3)
    read(iounit,*) buf30, par_ind(1:6,ipar,3), par(ipar,3)
  enddo
  !
  close(iounit)
  !
  !read geometries, print dms
  !
  do
    read(*,*,end=10,err=10) coord(1:6)
    call dms2xyz(coord,nparam,par_ind,par,f)
    write(*,'(6(1x,f12.6),5x,3(1x,f18.6))') coord(1:6), f(1:3)
    cycle
10  exit
  enddo
  !
  contains
    subroutine dms2xyz(local,nterms,term,coef,f)
      !
      implicit none
      !
      double precision  local(6)
      integer           nterms(3)
      integer           term(6,300,3)
      double precision  coef(300,3)
      !
      double precision  f(3)
      !
      integer             :: i,imu,iterm,lwork,info,nsv
      double precision    :: r_CO,r_CH1,r_CH2,a_H1CO,a_H2CO,re_CO(3),re_CH(3),ae_HCO(3),y(6,3),xi(6),dip(3)
      double precision, parameter :: rad = 0.0174532925199433d0
      !
      ! internal coordinates
      !
      r_CO   = local(3)
      r_CH1  = local(1)
      r_CH2  = local(2)
      a_H1CO = local(4)*rad
      a_H2CO = local(5)*rad
      rho = local(6)*rad
      !
      ! expansion functions
      !
      re_CO(1:3)  = coef(1,1:3)
      re_CH(1:3)  = coef(2,1:3)
      ae_HCO(1:3) = coef(3,1:3)*rad
      !
      y(1,1:3) = r_CO-re_CO(1:3)
      y(2,1:3) = r_CH1-re_CH(1:3)
      y(3,1:3) = r_CH2-re_CH(1:3)
      y(4,1:3) = a_H1CO-ae_HCO(1:3)
      y(5,1:3) = a_H2CO-ae_HCO(1:3)
      y(6,1:3) = cos(rho)+1.0d0
      !
      ! symmetry-adapted dipole moment (in the order a1 b1 b2)
      !
      dip(1:3)=0.0d0
      !
      do imu=1,3
        do iterm=4,nterms(imu) !(iterm=1:3 are equilibrium constants)
          !
          xi(1:6)=y(1:6,imu)**term(1:6,iterm,imu)
          !
          dip(imu)=dip(imu)+coef(iterm,imu)*product(xi(1:6))
          !
        enddo
      enddo
      !
      dip(2)=dip(2)*sin(rho)
      !
      f(1:3)=dip(1:3)

    end subroutine dms2xyz

end program h2co_dms_2014
