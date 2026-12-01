"""Compatibility imports; shared occupation counting is owned by TRINITY."""
from matrix_trinity.mixed_statistical import (
    MixedTransverseModel, mixed_from_gvpt2, mixed_transverse_partition, occupation_shells,
)
__all__ = ["MixedTransverseModel", "mixed_from_gvpt2", "mixed_transverse_partition", "occupation_shells"]
