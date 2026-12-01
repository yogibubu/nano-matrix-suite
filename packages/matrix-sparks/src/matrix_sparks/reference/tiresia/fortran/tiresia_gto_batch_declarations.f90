
type(c_ptr), save :: sparks_context = c_null_ptr
integer, save :: sparks_cursor = 0
real(c_double), allocatable :: sparks_density(:), sparks_gradient(:)
interface
  function sparks_create(na,ns,nf,nm,ne,at,bs,loc,ev,cf,oc) bind(C,name='sparks_grid_create') result(ctx)
    import
    integer(c_int), value :: na,ns,nf,nm,ne
    integer(c_int), intent(in) :: at(*),bs(*),loc(*)
    real(c_double), intent(in) :: ev(*),cf(*),oc(*)
    type(c_ptr) :: ctx
  end function
  subroutine sparks_destroy(ctx) bind(C,name='sparks_grid_destroy')
    import
    type(c_ptr), value :: ctx
  end subroutine
  function sparks_evaluate(ctx,n,xyz,den,grad,derivatives) bind(C,name='sparks_grid_evaluate') result(status)
    import
    type(c_ptr), value :: ctx
    integer(c_int), value :: n,derivatives
    real(c_double), intent(in) :: xyz(*)
    real(c_double), intent(out) :: den(*),grad(*)
    integer(c_int) :: status
  end function
  function sparks_common(l) bind(C,name='sparks_grid_common_factor') result(factor)
    import
    integer(c_int), value :: l
    real(c_double) :: factor
  end function
end interface
