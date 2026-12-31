import numpy as np
import paddle
import pytest

from ppmat.models.common.e3nn.o3._einsum import einsum


@pytest.mark.parametrize(
    "equation,shapes",
    [
        ("ij,jk->ik", [(3, 4), (4, 5)]),
        ("bij,bjk->bik", [(1, 3, 4), (8, 4, 5)]),
        ("bij,bjk->bik", [(8, 3, 4), (1, 4, 5)]),
        ("abij,abjk->abik", [(2, 1, 3, 4), (1, 5, 4, 6)]),
        ("aik,kbj->abij", [(2, 3, 4), (4, 4, 6)]),
        ("ik,kj->ij", [(3, 1), (1, 5)]),
        ("ij,jk->ik", [(3, 1), (4, 5)]),
        ("ij,jk->ik", [(3, 4), (1, 5)]),
        ("abi,bic->ac", [(2, 1, 3), (1, 3, 4)]),
        ("iab,abj->ij", [(2, 2, 3), (2, 3, 4)]),
    ],
)
def test_einsum_matches_numpy(equation, shapes):
    rng = np.random.default_rng(20261231)
    arrays = [rng.normal(size=shape).astype("float64") for shape in shapes]
    actual = einsum(equation, *(paddle.to_tensor(x) for x in arrays))
    np.testing.assert_allclose(actual.numpy(), np.einsum(equation, *arrays), atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize(
    "equation,shapes,output_shape",
    [
        ("ik,kj->ij", [(3, 0), (0, 5)], (3, 5)),
        ("bik,bkj->bij", [(2, 3, 0), (2, 0, 5)], (2, 3, 5)),
        ("bij,bjk->bik", [(0, 3, 4), (0, 4, 5)], (0, 3, 5)),
        ("ik,kj->ij", [(0, 4), (4, 5)], (0, 5)),
        ("ik,kj->ij", [(3, 4), (4, 0)], (3, 0)),
        ("ik,kj->ij", [(3, 0), (1, 5)], (3, 5)),
        ("ik,kj->ij", [(3, 1), (0, 5)], (3, 5)),
        ("bij,bjk->bik", [(0, 3, 4), (1, 4, 5)], (0, 3, 5)),
    ],
)
def test_zero_dimensions(equation, shapes, output_shape, monkeypatch):
    def forbidden_bmm(*args, **kwargs):
        raise AssertionError("zero-sized einsum must not call paddle.bmm")

    monkeypatch.setattr(paddle, "bmm", forbidden_bmm)
    arrays = [paddle.ones(shape) for shape in shapes]
    actual = einsum(equation, *arrays)
    assert tuple(actual.shape) == output_shape
    assert np.array_equal(actual.numpy(), np.zeros(output_shape, dtype=actual.numpy().dtype))


def test_incompatible_shared_label_reports_label():
    with pytest.raises(ValueError, match="label 'a'.*2 and 3"):
        einsum("iab,abj->ij", paddle.ones([2, 2, 3]), paddle.ones([3, 2, 4]))


def test_implicit_output_and_permutation():
    x = np.arange(6, dtype="float64").reshape(2, 3)
    y = np.arange(12, dtype="float64").reshape(3, 4)
    cases = [
        ("ji", [x.T]),
        ("kj,ik", [y.T, np.arange(8, dtype="float64").reshape(2, 4)]),
        ("ji,jk", [x.T, x.T]),
    ]
    for equation, arrays in cases:
        operands = [paddle.to_tensor(array) for array in arrays]
        np.testing.assert_allclose(
            einsum(equation, *operands).numpy(),
            np.einsum(equation, *arrays),
        )
    a, b = paddle.to_tensor(x), paddle.to_tensor(y)
    np.testing.assert_allclose(einsum("ij,jk->ki", a, b).numpy(), np.einsum("ij,jk->ki", x, y))
    np.testing.assert_allclose(einsum("ij,ij->", a, a).numpy(), np.einsum("ij,ij->", x, x))


def test_broadcast_gradients_and_mixed_second_derivative(monkeypatch):
    def forbidden_einsum(*args, **kwargs):
        raise AssertionError("named-label broadcast must not fall back to paddle.einsum")

    monkeypatch.setattr(paddle, "einsum", forbidden_einsum)
    a = paddle.randn([1, 3, 4], dtype="float64")
    b = paddle.randn([5, 4, 2], dtype="float64")
    a.stop_gradient = False
    b.stop_gradient = False
    output = einsum("bij,bjk->bik", a, b)
    loss = paddle.sum(output**2)
    grad_a, grad_b = paddle.grad(loss, [a, b], create_graph=True)
    expanded_a = np.broadcast_to(a.numpy(), (5, 3, 4))
    ref_output = np.einsum("bij,bjk->bik", expanded_a, b.numpy())
    ref_a = 2 * np.einsum("bik,bjk->bij", ref_output, b.numpy()).sum(axis=0, keepdims=True)
    ref_b = 2 * np.einsum("bij,bik->bjk", expanded_a, ref_output)
    np.testing.assert_allclose(grad_a.numpy(), ref_a, atol=1e-9, rtol=1e-9)
    np.testing.assert_allclose(grad_b.numpy(), ref_b, atol=1e-9, rtol=1e-9)
    cross = paddle.grad(paddle.sum(grad_a**2), b)[0]
    assert np.isfinite(cross.numpy()).all()
    assert tuple(grad_a.shape) == tuple(a.shape)
    assert tuple(grad_b.shape) == tuple(b.shape)
