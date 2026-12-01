function gnu_tiresia_unit_name(unit) result(filename)
  implicit none
  integer, intent(in) :: unit
  character(len=64) :: filename
  write(filename, '(a,i0)') 'fort.', unit
end function gnu_tiresia_unit_name
