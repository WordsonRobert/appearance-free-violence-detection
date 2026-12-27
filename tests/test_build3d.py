import numpy as np
import pytest

pytest.importorskip("torch")  # contact_block uses torch; CI has no torch

from vio.graphs.lift_blocks import RUNG3D, build_3d_inputs, contact_block, lift_nodes  # noqa: E402


def test_chunked_build_identical():
    rng = np.random.default_rng(0)
    N, T, K = 9, 5, 3
    G = {"node": rng.normal(size=(N, T, K, 746)).astype(np.float16),
         "edge": rng.normal(size=(N, T, K, K, 8)).astype(np.float16),
         "nmask": rng.random((N, T, K)) > 0.3}
    Z = {"j3d": rng.normal(size=(N, T, K, 51)).astype(np.float16), "traj": rng.normal(size=(N, T, K, 3)),
         "rep": rng.normal(size=(N, T, K, 16)), "ok": G["nmask"].copy(),
         "tsec": np.cumsum(rng.random((N, T)) + 0.01, 1), "obj": rng.normal(size=(N, T, K, 8))}
    blocks, wc = RUNG3D["L8"]
    ncol, ecol = np.arange(0, 746, 7), np.arange(6)
    ref_n = np.concatenate([G["node"][..., ncol].astype(np.float32), lift_nodes(Z, blocks)], -1).astype(np.float16)
    ref_e = np.concatenate([G["edge"][..., ecol].astype(np.float32), contact_block(G["node"], G["nmask"])],
                           -1).astype(np.float16)
    n, e = build_3d_inputs(G, Z, ncol, ecol, blocks, wc, chunk=4)
    assert np.array_equal(ref_n, n, equal_nan=True) and np.array_equal(ref_e, e, equal_nan=True)
