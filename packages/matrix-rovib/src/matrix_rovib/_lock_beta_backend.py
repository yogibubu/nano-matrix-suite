"""Load the C++ Watson beta kernels shipped with the LOCK extension."""

import ctypes
from functools import lru_cache


@lru_cache(maxsize=1)
def lock_beta_library():
    from . import _lock_native

    library = ctypes.CDLL(_lock_native.__file__)
    for name, argument_count in (
        ("lock_beta_normal_field", 19),
        ("lock_beta_asymmetric", 15),
        ("lock_beta_linear", 9),
        ("lock_beta_contact", 23),
        ("lock_beta_watson_weights", 4),
    ):
        routine = getattr(library, name)
        routine.argtypes = (ctypes.c_void_p,) * argument_count
        routine.restype = None
    return library
