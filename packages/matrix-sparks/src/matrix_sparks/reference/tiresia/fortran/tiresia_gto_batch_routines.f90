
subroutine initialize_sparks_grid()
  integer :: ns,ne,cursor,atom,sh,k,primitive,l,ao,original_ao,lx,ly,lz,row,first_row,status
  integer, parameter :: first(0:4) = (/1,2,5,11,21/)
  integer(c_int), allocatable :: at(:,:),bs(:,:),loc(:)
  real(c_double), allocatable :: ev(:),cf(:,:)
  if (c_associated(sparks_context)) call sparks_destroy(sparks_context)
  sparks_context = c_null_ptr
  sparks_cursor = 0
  if (nflag /= 0) return
  ns = sum(nccgto)
  ne = 20+3*natom+2*sum(punt)
  allocate(at(6,natom),bs(8,ns),loc(ns+1),ev(ne),cf(coefftot,nstates))
  at=0
  bs=0
  ev=0.d0
  loc=0
  cf=0.d0
  cursor=20
  do atom=1,natom
    at(2,atom)=cursor
    ev(cursor+1:cursor+3)=(/xat(atom),yat(atom),zat(atom)/)
    cursor=cursor+3
  enddo
  sh=0
  ao=0
  original_ao=1
  do atom=1,natom
    primitive=1
    do k=1,nccgto(atom)
      sh=sh+1
      l=Lmat(k,atom)
      if (l<0 .or. l>4 .or. nprim(k,atom)>64) stop 'SPARKS unsupported Cartesian shell'
      bs(1,sh)=atom-1
      bs(2,sh)=l
      bs(3,sh)=nprim(k,atom)
      bs(4,sh)=1
      bs(6,sh)=cursor
      ev(cursor+1:cursor+nprim(k,atom))=alfa(primitive:primitive+nprim(k,atom)-1,atom)
      cursor=cursor+nprim(k,atom)
      bs(7,sh)=cursor
      ev(cursor+1:cursor+nprim(k,atom))=coef(primitive:primitive+nprim(k,atom)-1,atom)/sparks_common(l)
      cursor=cursor+nprim(k,atom)
      primitive=primitive+nprim(k,atom)
      first_row=first(l)
      do lx=l,0,-1
        do ly=l-lx,0,-1
          lz=l-lx-ly
          do row=first_row,first_row+(l+1)*(l+2)/2-1
            if (Lval(row,1)==lx .and. Lval(row,2)==ly .and. Lval(row,3)==lz) exit
          enddo
          if (row>=first_row+(l+1)*(l+2)/2) stop 'SPARKS Cartesian ordering mismatch'
          ao=ao+1
          cf(ao,:)=cfmo(original_ao+row-first_row,:)*cartesian_normalization(row)
        enddo
      enddo
      original_ao=original_ao+(l+1)*(l+2)/2
      loc(sh+1)=ao
    enddo
  enddo
  if (ao/=coefftot) stop 'SPARKS AO dimension mismatch'
  sparks_context=sparks_create(natom,ns,coefftot,nstates,ne,at,bs,loc,ev,cf,occno)
  if (.not.c_associated(sparks_context)) stop 'SPARKS native context creation failed'
end subroutine

subroutine sparks_prefill_two_center(costh,sinth,nrad,rad,nph,nphi,cosphi,sinphi,x1,y1,z1,ausi,derivatives)
  integer, intent(in) :: nrad,nph,nphi,derivatives
  real*8, intent(in) :: costh,sinth,rad(*),cosphi(*),sinphi(*),x1,y1,z1,ausi(3,3)
  real(c_double), allocatable :: xyz(:,:)
  real*8 :: xq,yq,zq,pq
  integer :: nr,ip,j,np,n,status
  sparks_cursor=0
  if (.not.c_associated(sparks_context)) return
  np=1
  if (nph/=0) np=nphi
  n=nrad*np
  allocate(xyz(n,3))
  if (allocated(sparks_density)) deallocate(sparks_density,sparks_gradient)
  allocate(sparks_density(n),sparks_gradient(n))
  do nr=1,nrad
    zq=rad(nr)*costh
    pq=rad(nr)*sinth
    do ip=1,np
      j=(nr-1)*np+ip
      xq=pq
      yq=0.d0
      if (nph/=0) then
        xq=pq*cosphi(ip)
        yq=pq*sinphi(ip)
      endif
      xyz(j,1)=x1+ausi(1,1)*xq+ausi(1,2)*yq+ausi(1,3)*zq
      xyz(j,2)=y1+ausi(2,1)*xq+ausi(2,2)*yq+ausi(2,3)*zq
      xyz(j,3)=z1+ausi(3,1)*xq+ausi(3,2)*yq+ausi(3,3)*zq
    enddo
  enddo
  status=sparks_evaluate(sparks_context,n,xyz,sparks_density,sparks_gradient,derivatives)
  if (status/=0) stop 'SPARKS batch evaluation failed'
  sparks_cursor=1
end subroutine

subroutine sparks_batch_clear()
  if (sparks_cursor/=0) then
    if (sparks_cursor/=size(sparks_density)+1) stop 'SPARKS batch consumption mismatch'
  endif
  sparks_cursor=0
end subroutine
