"""Run upstream tests on the installed GPU and record numerical differences."""
import time
import torch
from .phase15_binding import setup,save

if __name__ == '__main__':
    t=time.monotonic()
    a=setup()
    import test_mamba2 as suite
    import triton
    rows=[]
    for bits in [4,8]:
        for window in [1,8]:
            fmt=suite.formats('p2')[f'int{bits}-k-g32']
            worst,folds,flips,ker=suite.run_decode('p2',fmt,window,8)
            rows.append(dict(bits=bits,m=window,rel=worst,flips=flips,folds=folds,storage=ker.stored_bytes()))
            print(rows[-1],flush=True)
    save(a,t,dict(rows=rows,triton=triton.__version__))
