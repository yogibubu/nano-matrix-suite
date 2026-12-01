! MATRIX: lazy process-local cache of dipole Wigner 3j values.
real(kind(0.d0)) function a3j(li,l,lj,mi,m,mj)
  use vast_kind_param, only: double
  implicit none
  integer, intent(in) :: li,l,lj,mi,m,mj
  integer, save :: capacity = -1
  integer :: next_capacity, delta
  real(double), allocatable, save :: values(:,:,:,:)
  logical, allocatable, save :: ready(:,:,:,:)
  real(double), external :: matrix_a3j_reference
  ! The existing exact selection rules precede any array indexing.
  if (li /= 1 .or. l < 0 .or. l > 256) then
    a3j = matrix_a3j_reference(li,l,lj,mi,m,mj)
    return
  endif
  delta = lj-l
  if (abs(delta)>1 .or. lj<0 .or. abs(mi)>1 .or. abs(m)>l &
      .or. abs(mj)>lj .or. mi+m+mj/=0) then
    a3j = 0.d0
    return
  endif
  if (l > capacity) then
    next_capacity = min(256,max(16,2*l))
    if (allocated(values)) deallocate(values,ready)
    allocate(values(-1:1,-1:1,-next_capacity:next_capacity,0:next_capacity))
    allocate(ready(-1:1,-1:1,-next_capacity:next_capacity,0:next_capacity))
    ready = .false.
    capacity = next_capacity
  endif
  if (.not. ready(delta,mi,m,l)) then
    values(delta,mi,m,l) = matrix_a3j_reference(li,l,lj,mi,m,mj)
    ready(delta,mi,m,l) = .true.
  endif
  a3j = values(delta,mi,m,l)
end function a3j

