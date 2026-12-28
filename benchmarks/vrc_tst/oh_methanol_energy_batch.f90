subroutine matrix_ch5o2_energy_batch(n, x, e) bind(C)
  use iso_c_binding
  implicit none
  integer(c_int), value :: n
  real(c_double), intent(in) :: x(3,8,n)
  real(c_double), intent(out) :: e(n)
  real(c_double) :: p(1), g(1,8,3), d(1,1,8,3)
  integer :: i
  do i = 1,n
    call pes(transpose(x(:,:,i)),0,p,g,d)
    e(i) = p(1)/27.211386d0
  end do
end subroutine
