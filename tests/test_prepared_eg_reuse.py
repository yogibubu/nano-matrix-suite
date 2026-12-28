"""The incremental E/G driver must not discard paid, available Hessians."""
from pathlib import Path
import importlib.util
import numpy as np


def test_cached_hessians_are_reused_by_default_and_missing_ones_remain_missing(tmp_path):
    root=Path(__file__).resolve().parents[1]
    spec=importlib.util.spec_from_file_location('prepared_eg_driver',root/'tools/benchmarks/fit_prepared_eg_batch.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    path=tmp_path/'point.npz'
    e=np.arange(3.);g=np.arange(12.).reshape(4,3);h=np.arange(48.).reshape(4,4,3)
    dy=np.arange(4.);ddy=np.eye(4)
    np.savez(path,e=e,g=g,h=h,y=2.,dy=dy,ddy=ddy)
    fields=module.read_cached_observations(path,[0,2])
    np.testing.assert_array_equal(fields[2],h[:,:,[0,2]])
    np.testing.assert_array_equal(fields[5],ddy)
    assert np.isnan(module.read_cached_observations(path,[0,2],reuse_hessians=False)[5]).all()
    np.savez(path,e=e,g=g,y=2.,dy=dy)
    assert np.isnan(module.read_cached_observations(path,[0,2])[5]).all()


def test_cached_partitions_preserve_excluded_records():
    import pytest
    import importlib.util
    from pathlib import Path
    root=Path(__file__).resolve().parents[1]
    spec=importlib.util.spec_from_file_location('prepared_partition_driver',root/'tools/benchmarks/fit_prepared_eg_batch.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    assert module.cached_partitions({'training':['a'],'cached_validation':['b']}) == (['a'],['b'])
    assert module.cached_partitions({'training':['a']}) == (['a'],[])
    for split in ({'training':['a'],'cached_validation':['a']}, {'training':['a','a']}):
        with pytest.raises(ValueError):module.cached_partitions(split)
