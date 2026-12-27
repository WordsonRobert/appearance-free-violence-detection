"""ST-GCN++ and CTR-GCN backbones vendored from pyskl (Apache-2.0, see LICENSE.pyskl) at commit
f2bf3a6b08e2e8dec744692d64efdb187fd6719a: pyskl/models/gcns/{stgcn,ctrgcn}.py, utils/{gcn,tcn,init_func,msg3d_utils}.py and
pyskl/utils/graph.py. Changes: mmcv imports replaced by mmcv_shim, registry decorators and checkpoint loading removed.
Nothing else edited (lint is disabled for these files to keep them byte-comparable with upstream)."""
from .ctrgcn import CTRGCN  # noqa: F401
from .stgcn import STGCN  # noqa: F401
