# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Numerical checks for the high-order coupling and the weight migration.

The reference values are computed with explicit per-index sums, independent of
the reshape/einsum path used by ``ppmat.models.common.e3nn.o3._reduce``.
"""

import itertools

import numpy as np
import paddle
import pytest

from ppmat.models.common.e3nn import o3
from ppmat.models.common.e3nn.o3._einsum import einsum
from ppmat.models.common.e3nn.o3._reduce import _get_ops
from ppmat.models.common.e3nn.o3._reduce import _wigner_nj
from ppmat.models.mace.symmetric_contraction import Contraction

L_LABELS = "kmnqrstuvw"


def _u_labels(u_matrix, correlation):
    has_irrep_out = u_matrix.ndim == correlation + 2
    return (["o"] if has_irrep_out else []) + list(L_LABELS[:correlation]) + ["p"]


def _reference_wigner_nj(irrepss, normalization="component"):
    """Explicit-index reference for ``_wigner_nj`` (no reshape, no einsum)."""
    irrepss = [o3.Irreps(ir) for ir in irrepss]
    if len(irrepss) == 1:
        (irreps,) = irrepss
        ret = []
        eye = np.eye(irreps.dim)
        i = 0
        for mul, ir in irreps:
            for _ in range(mul):
                sl = slice(i, i + ir.dim)
                ret.append((ir, [], eye[sl]))
                i += ir.dim
        return ret

    *left_irrepss, right_irreps = irrepss
    dims_left = [irs.dim for irs in left_irrepss]
    ret = []
    for ir_left, ops_left, c_left in _reference_wigner_nj(
        left_irrepss, normalization
    ):
        i = 0
        for mul, ir in right_irreps:
            for ir_out in ir_left * ir:
                scale = 1.0
                if normalization == "component":
                    scale = ir_out.dim**0.5
                elif normalization == "norm":
                    scale = (ir_left.dim * ir.dim) ** 0.5
                w = o3.wigner_3j(ir_out.l, ir_left.l, ir.l, dtype="float64").numpy()
                w = w * scale
                c = np.zeros([ir_out.dim] + dims_left + [ir.dim])
                for i_out, j_mid, k_right in itertools.product(
                    range(ir_out.dim), range(ir_left.dim), range(ir.dim)
                ):
                    for left_idx in itertools.product(
                        *[range(d) for d in dims_left]
                    ):
                        c[(i_out,) + left_idx + (k_right,)] += (
                            w[i_out, j_mid, k_right]
                            * c_left[(j_mid,) + left_idx]
                        )
                for u in range(mul):
                    sl = slice(i + u * ir.dim, i + (u + 1) * ir.dim)
                    e = np.zeros(
                        [ir_out.dim]
                        + dims_left
                        + [right_irreps.dim]
                    )
                    e[..., sl] = c
                    ret.append(
                        (
                            ir_out,
                            [(ir_left, ir, ir_out)] + ops_left,
                            e,
                        )
                    )
            i += mul * ir.dim
    ret.sort(key=lambda item: item[0])
    return ret


@pytest.mark.parametrize(
    "irreps, normalization",
    [
        ("1x1o", "component"),
        ("1x0e+1x1o", "component"),
        ("2x0e+1x1o", "norm"),
        ("1x0e+1x1o+1x2e", "component"),
    ],
)
@pytest.mark.parametrize("correlation", [2, 3])
def test_wigner_nj_matches_explicit_reference(irreps, normalization, correlation):
    paddle.set_default_dtype("float64")
    irrepss = [o3.Irreps(irreps)] * correlation
    got = _wigner_nj(*irrepss, normalization=normalization, dtype="float64")
    want = _reference_wigner_nj(irrepss, normalization)
    assert len(got) == len(want)
    for (ir_g, path_g, e_g), (ir_w, ops_w, e_w) in zip(got, want):
        assert ir_g == ir_w
        assert list(_get_ops(path_g)) == ops_w
        np.testing.assert_allclose(e_g.numpy(), e_w, atol=1e-12, rtol=0)


def _explicit_third_order_entry(ir0, ir1, ir2, ir_mid, ir_out, offsets, idx, out_idx):
    """Value of a third-order coupling tensor at one explicit index."""
    a, b, c = idx
    j0 = a - offsets[0]
    j1 = b - offsets[1]
    j2 = c - offsets[2]
    if not (0 <= j0 < ir0.dim and 0 <= j1 < ir1.dim and 0 <= j2 < ir2.dim):
        return 0.0
    w_mid = o3.wigner_3j(
        ir_mid.l, ir0.l, ir1.l, dtype="float64"
    ).numpy() * (ir_mid.dim**0.5)
    w_out = o3.wigner_3j(
        ir_out.l, ir_mid.l, ir2.l, dtype="float64"
    ).numpy() * (ir_out.dim**0.5)
    total = 0.0
    for j in range(ir_mid.dim):
        total += w_out[out_idx, j, j2] * w_mid[j, j0, j1]
    return total


def test_u_matrix_real_medium_config():
    paddle.set_default_dtype("float64")
    coupling = "1x0e+1x1o+1x2e+1x3o"
    irrepss = [o3.Irreps(coupling)] * 3
    offsets = [0, 1, 4, 9]
    wigners = _wigner_nj(*irrepss, dtype="float64")

    for irrep_out, expected_shapes in [
        ("1x0e", {1: [16, 1], 2: [16, 16, 4], 3: [16, 16, 16, 23]}),
        ("1x1o", {1: [3, 16, 1], 2: [3, 16, 16, 6], 3: [3, 16, 16, 16, 51]}),
    ]:
        for nu in (1, 2, 3):
            u = o3.U_matrix_real(coupling, irrep_out, nu, dtype="float64")[-1]
            assert list(u.shape) == expected_shapes[nu]

    # Third order, sampled entries of the medium configuration against the
    # explicit per-index sum.
    irrep_out = o3.Irrep("1o")
    entries = [w for w in wigners if w[0] == irrep_out]
    assert len(entries) == 51
    for entry_idx in (0, 7, 23, 50):
        ir_out, path, e = entries[entry_idx]
        ops = list(_get_ops(path))
        (ir_mid, ir2, ir_out2), (ir0, ir1, ir_mid2) = ops
        assert ir_mid2 == ir_mid and ir_out2 == ir_out
        for idx in [(0, 0, 0), (1, 5, 2), (3, 12, 15)]:
            for out_idx in (0, 1, 2):
                ref = _explicit_third_order_entry(
                    ir0, ir1, ir2, ir_mid, ir_out, offsets, idx, out_idx
                )
                got = float(e[out_idx, idx[0], idx[1], idx[2]].numpy())
                np.testing.assert_allclose(got, ref, atol=1e-12, rtol=0)


def _contract_from_tables(u_by_order, w_by_order, x, y, correlation):
    """Mirror ``Contraction.forward`` for explicit U/weight tensors."""
    u = u_by_order[correlation]
    labels = _u_labels(u, correlation)
    eq = (
        "be,epf,bf"
        + labels[-2]
        + ","
        + "".join(labels)
        + "->bf"
        + "".join(labels[:-2])
    )
    out = einsum(eq, y, w_by_order[correlation], x, u)
    for nu in range(correlation - 1, 0, -1):
        u = u_by_order[nu]
        labels = _u_labels(u, nu)
        eq = "be,epf," + "".join(labels) + "->bf" + "".join(labels[:-1])
        c_tensor = einsum(eq, y, w_by_order[nu], u)
        c_tensor = c_tensor + out
        has_o = c_tensor.ndim == nu + 3
        labels = (["o"] if has_o else []) + list(L_LABELS[:nu])
        eq = (
            "bf"
            + "".join(labels)
            + ",bf"
            + labels[-1]
            + "->bf"
            + "".join(labels[:-1])
        )
        out = einsum(eq, c_tensor, x)
    return out.reshape([out.shape[0], -1])


@pytest.mark.parametrize(
    "irreps_in, irrep_out, correlation",
    [
        ("1x0e+1x1o", "1x0e", 3),
        ("1x0e+1x1o", "1x1o", 3),
        ("1x0e+1x1o+1x2e", "1x1o", 2),
    ],
)
def test_weight_migration_preserves_output_and_gradients(
    irreps_in, irrep_out, correlation
):
    paddle.set_default_dtype("float64")
    paddle.seed(0)
    layer = Contraction(
        irreps_in=irreps_in,
        irrep_out=irrep_out,
        correlation=correlation,
        num_elements=2,
        dtype="float64",
    )
    rng = np.random.default_rng(1)
    u_new = {nu: layer.U_tensors(nu).numpy() for nu in range(1, correlation + 1)}
    w_new = {correlation: layer.weights_max.numpy()}
    for i, weight in enumerate(layer.weights):
        w_new[correlation - i - 1] = weight.numpy()

    # Controlled signs and permutations on the coupling-path axis.
    u_old, w_old = {}, {}
    signs_by_order, perm_by_order = {}, {}
    for nu in range(1, correlation + 1):
        paths = u_new[nu].shape[-1]
        perm = rng.permutation(paths)
        signs = rng.choice([-1.0, 1.0], size=paths)
        signs_by_order[nu] = signs
        perm_by_order[nu] = perm
        u_old[nu] = np.empty_like(u_new[nu])
        for j in range(paths):
            # U_new[..., j] = signs[j] * U_old[..., perm[j]]
            u_old[nu][..., perm[j]] = signs[j] * u_new[nu][..., j]
        w_old[nu] = np.empty_like(w_new[nu])
        for j in range(paths):
            # W_new[:, j, :] = signs[j] * W_old[:, perm[j], :]
            w_old[nu][:, perm[j], :] = signs[j] * w_new[nu][:, j, :]

    num_features = o3.Irreps(irreps_in).count((0, 1))
    num_ell = o3.Irreps(irreps_in).dim
    x_np = rng.normal(size=(3, num_features, num_ell))
    y_np = np.eye(2)[[0, 1, 0]]

    def run(u_tables, w_tables):
        x = paddle.to_tensor(x_np)
        y = paddle.to_tensor(y_np)
        x.stop_gradient = False
        y.stop_gradient = False
        u = {
            nu: paddle.to_tensor(u_tables[nu])
            for nu in range(1, correlation + 1)
        }
        for t in u.values():
            t.stop_gradient = True
        w = {
            nu: paddle.to_tensor(w_tables[nu])
            for nu in range(1, correlation + 1)
        }
        for t in w.values():
            t.stop_gradient = False
        out = _contract_from_tables(u, w, x, y, correlation)
        loss = (out**2).sum()
        loss.backward()
        grads = {
            "x": x.grad.numpy(),
            "w": {nu: w[nu].grad.numpy() for nu in w},
        }
        return out.numpy(), grads

    out_new, grads_new = run(u_new, w_new)
    out_old, grads_old = run(u_old, w_old)
    np.testing.assert_allclose(out_new, out_old, atol=1e-10, rtol=0)
    np.testing.assert_allclose(grads_new["x"], grads_old["x"], atol=1e-10, rtol=0)
    for nu in grads_new["w"]:
        signs = signs_by_order[nu]
        perm = perm_by_order[nu]
        for j in range(len(signs)):
            # dL/dW_new[:, j, :] = signs[j] * dL/dW_old[:, perm[j], :]
            np.testing.assert_allclose(
                grads_new["w"][nu][:, j, :],
                signs[j] * grads_old["w"][nu][:, perm[j], :],
                atol=1e-10,
                rtol=0,
            )

    # The table-based helper must reproduce the real layer as well.
    x = paddle.to_tensor(x_np)
    y = paddle.to_tensor(y_np)
    with paddle.no_grad():
        layer_out = layer(x, y).numpy()
    np.testing.assert_allclose(
        out_new, layer_out, atol=1e-10, rtol=0
    )
