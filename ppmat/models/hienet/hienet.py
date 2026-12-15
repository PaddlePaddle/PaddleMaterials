# Copyright (c) 2025 PaddlePaddle Authors. All Rights Reserved.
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

# Adapted from https://github.com/divelab/AIRS (OpenMat/HIENet)

import math
from collections import OrderedDict
from numbers import Real
from typing import Callable

import numpy as np
import paddle

from ppmat.metrics.hienet_stress_metric import STRESS_VOIGT_3X3
from ppmat.metrics.hienet_stress_metric import stress_to_voigt
from ppmat.models.common.activation import ShiftedSoftPlus
from ppmat.models.common.e3nn.math import normalize2mom
from ppmat.models.common.e3nn.nn import FullyConnectedNet
from ppmat.models.common.e3nn.nn import Gate
from ppmat.models.common.e3nn.o3 import FullTensorProduct
from ppmat.models.common.e3nn.o3 import Irreps
from ppmat.models.common.e3nn.o3 import Linear
from ppmat.models.common.e3nn.o3 import SphericalHarmonics
from ppmat.models.common.e3nn.o3 import TensorProduct
from ppmat.models.common.message_passing.message_passing import MessagePassing
from ppmat.models.common.runtime import RuntimeMixin
from ppmat.models.common.runtime import runtime_boundary
from ppmat.utils.scatter import scatter

from .normalization import resolve_normalization

TO_KB = 1602.1766208  # eV/A^3 -> kbar
# Label keys accepted as the total-energy term (e.g. the raw dataset field
# name); any other key maps to itself.
_ENERGY_LABEL_ALIASES = ("energy", "uncorrected_total_energy")

# Keys of the tensor dict that the backbone layers read from and write to.
NODE_FEATURE = "x"
POS = "pos"
CELL = "cell_lattice_vectors"
CELL_SHIFT = "pbc_shift"
STRAIN = "_strain"
EDGE_VEC = "edge_vec"
EDGE_IDX = "edge_index"
BATCH = "batch"
NUM_ATOMS = "num_atoms"
EDGE_EMBEDDING = "edge_embedding"
EDGE_ATTR = "edge_attr"
ATOM_TYPE = "atom_type"
SELF_CONNECTION_TEMP = "self_cont_tmp"
SCALED_ATOMIC_ENERGY = "scaled_atomic_energy"
ATOMIC_ENERGY = "atomic_energy"
TOTAL_ENERGY = "inferred_total_energy"

# Activation named by ``act_radial``.
ACTIVATION = {
    "relu": paddle.nn.functional.relu,
    "silu": paddle.nn.functional.silu,
    "tanh": paddle.tanh,
    "abs": paddle.abs,
    "ssp": ShiftedSoftPlus,
    "sigmoid": paddle.sigmoid,
    "elu": paddle.nn.functional.elu,
}
# Activation of the scalar features / gates of each parity (``act_scalar``,
# ``act_gate``): even scalars take an even function, odd scalars an odd one.
ACTIVATION_BY_PARITY = {
    "e": {"ssp": ShiftedSoftPlus, "silu": paddle.nn.functional.silu},
    "o": {"tanh": paddle.tanh, "abs": paddle.abs},
}

_Activation = Callable[[paddle.Tensor], paddle.Tensor]

# Second-moment normalization constants of e3nn's normalize2mom for the
# activations in the released weights (torch's seed-0 CPU sample stream).
_NORMALIZATION_CST = {
    paddle.nn.functional.silu: 1.6791767923989418,
    paddle.tanh: 1.5937334472592695,
}


def _pin_normalization(module: paddle.nn.Layer) -> None:
    for layer in module.sublayers(include_self=True):
        if isinstance(layer, normalize2mom):
            cst = _NORMALIZATION_CST.get(layer.f)
            if cst is not None:
                layer.cst = cst


_AtomGraph = dict[str, paddle.Tensor]


def _infer_irreps_out(
    irreps_x: Irreps, irreps_operand: Irreps, max_l: int, parity_mode: str
) -> Irreps:
    """Irreps of the full tensor product of ``irreps_x`` and ``irreps_operand``
    limited to ``l <= max_l``; ``parity_mode="even"`` also drops the odd
    irreps."""
    irreps_out = FullTensorProduct(irreps_x, irreps_operand).irreps_out.simplify()
    kept = [
        (mul, (degree, parity))
        for mul, (degree, parity) in irreps_out
        if degree <= max_l and not (parity_mode == "even" and parity == -1)
    ]
    return Irreps(kept)


def _radial_basis(config: dict) -> tuple[paddle.nn.Layer, int]:
    """The radial basis named by ``config["radial_basis"]`` (its other entries
    are the constructor arguments) and its number of basis functions."""
    params = dict(config["radial_basis"])
    name = params.pop("radial_basis_name")
    if name == "bessel":
        params["cutoff_length"] = config["cutoff"]
        basis = BesselBasis(**params)
        return basis, basis.num_basis
    if name == "rbf":
        basis = RBFExpansion(**params)
        return basis, basis.n_bins
    if name == "orbit_rbf":
        basis = ExpNormalSmearing(**params)
        return basis, basis.num_rbf
    raise ValueError(f"Unsupported radial_basis_name {name!r}.")


def _cutoff_function(config: dict) -> paddle.nn.Layer:
    """The cutoff envelope named by ``config["cutoff_function"]``."""
    params = {"cutoff_length": config["cutoff"]}
    params.update(config["cutoff_function"])
    name = params.pop("cutoff_function_name")
    if name == "poly_cut":
        return PolynomialCutoff(**params)
    if name == "XPLOR":
        return XPLORCutoff(**params)
    raise ValueError(f"Unsupported cutoff_function_name {name!r}.")


class ManualLayerNorm(paddle.nn.Layer):
    """Layer normalization written with primitive ops so ``create_graph=True``
    paths stay differentiable."""

    def __init__(self, normalized_shape, epsilon=1e-5, *, dtype=None):
        super().__init__()
        if isinstance(normalized_shape, int):
            normalized_shape = [normalized_shape]
        self._normalized_shape = list(normalized_shape)
        self._epsilon = epsilon
        param_shape = 1
        for s in self._normalized_shape:
            param_shape *= s
        self.weight = self.create_parameter(
            shape=[param_shape],
            default_initializer=paddle.nn.initializer.Constant(1.0),
            dtype=dtype,
        )
        self.bias = self.create_parameter(
            shape=[param_shape],
            default_initializer=paddle.nn.initializer.Constant(0.0),
            is_bias=True,
            dtype=dtype,
        )

    def forward(self, x):
        axes = list(range(-len(self._normalized_shape), 0))
        mu = paddle.mean(x, axis=axes, keepdim=True)
        xc = x - mu
        var = paddle.mean(xc * xc, axis=axes, keepdim=True)
        return xc * paddle.rsqrt(var + self._epsilon) * self.weight + self.bias


class ManualDropout(paddle.nn.Layer):
    """Dropout written with primitive ops (same reason as ManualLayerNorm)."""

    def __init__(self, p=0.0):
        super().__init__()
        self.p = p

    def forward(self, x):
        if not self.training or self.p == 0.0:
            return x
        # bernoulli output carries no grad, mask stays a constant in the graph
        mask = paddle.bernoulli(paddle.full(x.shape, 1.0 - self.p, dtype=x.dtype))
        return x * mask / (1.0 - self.p)


class EdgePreprocess(paddle.nn.Layer):
    """Edge vectors under a symmetric strain. When ``data[STRAIN]`` is present
    (the HIENet class passes a differentiable leaf when stress is a property)
    the positions and cell are strained; otherwise they are used as they are."""

    def forward(self, data: _AtomGraph) -> _AtomGraph:
        cell = data[CELL].reshape(-1, 3, 3)
        # ASE pbc shifts arrive as int64; align to the cell's float dtype
        cell_shift = data[CELL_SHIFT].to(cell.dtype)
        pos = data[POS]
        batch = data[BATCH]
        if STRAIN in data:
            strain = data[STRAIN]
            sym_strain = 0.5 * (strain + strain.transpose(-1, -2))
            pos = pos + paddle.bmm(pos.unsqueeze(-2), sym_strain[batch]).squeeze(-2)
            cell = cell + paddle.bmm(cell, sym_strain)
        idx_src = data[EDGE_IDX][0]
        idx_dst = data[EDGE_IDX][1]
        edge_vec = pos[idx_dst] - pos[idx_src]
        edge_vec = edge_vec + paddle.bmm(
            cell_shift.unsqueeze(1), cell[batch[idx_src]]
        ).squeeze(1)
        data[EDGE_VEC] = edge_vec
        return data


class SphericalEncoding(paddle.nn.Layer):
    """Spherical harmonics of one vector per edge, ``(..., 3) -> (...,
    irreps_out.dim)``. With ``normalize`` the vectors are projected onto the
    unit sphere and ``|Y^l(x)|^2 = 2l + 1`` (component normalization)."""

    def __init__(self, lmax: int, parity: int, normalize: bool = True):
        super().__init__()
        self.irreps_out = Irreps.spherical_harmonics(lmax, parity)
        self.sph = SphericalHarmonics(
            self.irreps_out,
            normalize=normalize,
            normalization="component",
            irreps_in=Irreps("1x1o") if parity == -1 else Irreps("1x1e"),
        )

    def forward(self, r: paddle.Tensor) -> paddle.Tensor:
        return self.sph(r)


class BesselBasis(paddle.nn.Layer):
    """Sine radial basis on ``[0, cutoff_length]``: ``(*, 1) -> (*,
    bessel_basis_num)``."""

    def __init__(
        self,
        cutoff_length: float,
        bessel_basis_num: int = 8,
        trainable_coeff: bool = True,
    ):
        super().__init__()
        self.num_basis = bessel_basis_num
        self.prefactor = 2.0 / cutoff_length
        self.coeffs = paddle.FloatTensor(
            [(n * math.pi / cutoff_length) for n in range(1, bessel_basis_num + 1)]
        )
        if trainable_coeff:
            self.coeffs = paddle.nn.Parameter(self.coeffs)

    def forward(self, r: paddle.Tensor) -> paddle.Tensor:
        ur = r.unsqueeze(-1)
        return self.prefactor * paddle.sin(self.coeffs * ur) / ur


class PolynomialCutoff(paddle.nn.Layer):
    """Polynomial cutoff envelope (https://arxiv.org/pdf/2003.03123.pdf): 1
    at ``r = 0``, 0 with vanishing slope at ``cutoff_length``."""

    def __init__(self, cutoff_length: float, poly_cut_p_value: int = 6):
        super().__init__()
        p = poly_cut_p_value
        self.cutoff_length = cutoff_length
        self.p = p
        self.coeff_p0 = (p + 1.0) * (p + 2.0) / 2.0
        self.coeff_p1 = p * (p + 2.0)
        self.coeff_p2 = p * (p + 1.0) / 2.0

    def forward(self, r: paddle.Tensor) -> paddle.Tensor:
        r = r / self.cutoff_length
        return (
            1
            - self.coeff_p0 * paddle.pow(r, self.p)
            + self.coeff_p1 * paddle.pow(r, self.p + 1.0)
            - self.coeff_p2 * paddle.pow(r, self.p + 2.0)
        )


class XPLORCutoff(paddle.nn.Layer):
    """XPLOR cutoff
    (https://hoomd-blue.readthedocs.io/en/latest/module-md-pair.html): 1
    below ``cutoff_on``, then a smooth polynomial down to 0 at
    ``cutoff_length``."""

    def __init__(self, cutoff_length: float, cutoff_on: float):
        super().__init__()
        self.r_on = cutoff_on
        self.r_cut = cutoff_length
        if not self.r_on < self.r_cut:
            raise ValueError("cutoff_on must be smaller than cutoff_length.")

    def forward(self, r: paddle.Tensor) -> paddle.Tensor:
        r_sq = r * r
        r_on_sq = self.r_on * self.r_on
        r_cut_sq = self.r_cut * self.r_cut
        return paddle.where(
            r < self.r_on,
            1.0,
            (r_cut_sq - r_sq) ** 2
            * (r_cut_sq + 2 * r_sq - 3 * r_on_sq)
            / (r_cut_sq - r_on_sq) ** 3,
        )


class ExpNormalSmearing(paddle.nn.Layer):
    """Exponential normal smearing function.

    Distances are expanded into exponential radial basis functions. Basis
    function parameters are initialised as proposed by Unke & Meuwly 2019
    Physnet, https://arxiv.org/pdf/1902.08408.pdf.

    Args:
        cutoff_lower (float): Lower cutoff radius.
        cutoff_upper (float): Upper cutoff radius.
        num_rbf (int): Number of radial basis functions.
        trainable (bool): Whether the parameters are trainable.
    """

    def __init__(self, cutoff_lower=0.0, cutoff_upper=10.0, num_rbf=50, trainable=True):
        super().__init__()
        self.cutoff_lower = cutoff_lower
        self.cutoff_upper = cutoff_upper
        self.num_rbf = num_rbf
        self.alpha = cutoff_upper / (cutoff_upper - cutoff_lower)
        means, betas = self._initial_params()
        if trainable:
            self.register_parameter("means", paddle.nn.Parameter(means))
            self.register_parameter("betas", paddle.nn.Parameter(betas))
        else:
            self.register_buffer("means", means)
            self.register_buffer("betas", betas)

    def _initial_params(self):
        start_value = paddle.exp(
            paddle.to_tensor(
                data=-self.cutoff_upper + self.cutoff_lower, dtype=paddle.float32
            )
        )
        means = paddle.linspace(float(start_value), 1.0, self.num_rbf)
        betas = paddle.tensor(
            [(2 / self.num_rbf * (1 - start_value)) ** -2] * self.num_rbf
        )
        return means, betas

    def forward(self, dist):
        """Expand incoming distances into basis functions."""
        dist = dist.unsqueeze(-1)
        return paddle.exp(
            -self.betas
            * (paddle.exp(self.alpha * (-dist + self.cutoff_lower)) - self.means) ** 2
        )


class RBFExpansion(paddle.nn.Layer):
    """Gaussian radial basis functions of the distance, ``(*, 1) -> (*,
    n_bins)``; ``centers`` are the ``n_bins`` function centers on ``[r_min,
    r_max]``."""

    def __init__(
        self,
        r_min: float = 0,
        r_max: float = 8,
        n_bins: int = 40,
        lengthscale: float | None = None,
    ):
        super().__init__()
        self.n_bins = n_bins
        self.register_buffer("centers", paddle.linspace(r_min, r_max, n_bins))
        if lengthscale is None:
            lengthscale = np.diff(self.centers).mean()
            self.gamma = 1 / lengthscale
        else:
            self.gamma = 1 / lengthscale**2

    def forward(self, distance: paddle.Tensor) -> paddle.Tensor:
        return paddle.exp(-self.gamma * (distance.unsqueeze(1) - self.centers) ** 2)


class EdgeEmbedding(paddle.nn.Layer):
    """Edge features of the default embedding: radial basis times cutoff of
    the edge length under ``EDGE_EMBEDDING``, spherical harmonics of the edge
    vector under ``EDGE_ATTR``."""

    def __init__(
        self,
        basis_module: paddle.nn.Layer,
        cutoff_module: paddle.nn.Layer,
        spherical_module: SphericalEncoding,
    ):
        super().__init__()
        self.basis_module = basis_module
        self.cutoff_function = cutoff_module
        self.spherical = spherical_module

    def forward(self, data: _AtomGraph) -> _AtomGraph:
        rvec = data[EDGE_VEC]
        r = paddle.sqrt((data[EDGE_VEC] * data[EDGE_VEC]).sum(-1))
        cutoff = self.cutoff_function(r).unsqueeze(-1)
        data[EDGE_EMBEDDING] = self.basis_module(r) * cutoff
        data[EDGE_ATTR] = self.spherical(rvec)
        return data


class ComformerEdgeEmbedding(paddle.nn.Layer):
    """Edge features of the Comformer embedding: linear + softplus of the
    radial basis of ``-0.75 / r`` under ``EDGE_EMBEDDING``, spherical
    harmonics of the edge vector under ``EDGE_ATTR``."""

    def __init__(
        self,
        basis_module: paddle.nn.Layer,
        radial_basis_num: int,
        out_dim: int,
        spherical_module: SphericalEncoding,
    ):
        super().__init__()
        self.radial_module = paddle.nn.Sequential(
            basis_module,
            paddle.nn.Linear(radial_basis_num, out_dim),
            paddle.nn.Softplus(),
        )
        self.spherical = spherical_module

    def forward(self, data: _AtomGraph) -> _AtomGraph:
        rvec = data[EDGE_VEC]
        r = paddle.linalg.norm(data[EDGE_VEC], dim=-1)
        edge_features = -0.75 / r
        data[EDGE_EMBEDDING] = self.radial_module(edge_features)
        data[EDGE_ATTR] = self.spherical(rvec)
        return data


class OnehotEmbedding(paddle.nn.Layer):
    """One-hot species features of the species index under ``NODE_FEATURE``;
    the index itself is kept as ``ATOM_TYPE`` for the species-wise rescale."""

    def __init__(self, num_classes: int):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, data: _AtomGraph) -> _AtomGraph:
        inp = data[NODE_FEATURE]
        embd = paddle.nn.functional.one_hot(inp, self.num_classes)
        embd = embd.float()
        data[NODE_FEATURE] = embd
        data[ATOM_TYPE] = inp
        return data


class IrrepsLinear(paddle.nn.Layer):
    """e3nn ``Linear`` on the node features, written to ``data_key_out`` (the
    node features by default)."""

    def __init__(
        self,
        irreps_in: Irreps,
        irreps_out: Irreps,
        data_key_out: str | None = None,
        biases: bool = False,
    ):
        super().__init__()
        self.key_output = NODE_FEATURE if data_key_out is None else data_key_out
        self.linear = Linear(irreps_in, irreps_out, biases=biases)

    def forward(self, data: _AtomGraph) -> _AtomGraph:
        data[self.key_output] = self.linear(data[NODE_FEATURE])
        return data


class IrrepsDropoutLinear(paddle.nn.Layer):
    """e3nn ``Linear`` on the node features, followed by dropout when
    ``dropout > 0``."""

    def __init__(
        self,
        irreps_in: Irreps,
        irreps_out: Irreps,
        dropout: float = 0.0,
        biases: bool = False,
    ):
        super().__init__()
        layers = [Linear(irreps_in, irreps_out, biases=biases)]
        if dropout > 0.0:
            layers.append(ManualDropout(dropout))
        self.linear = paddle.nn.Sequential(*layers)

    def forward(self, data: _AtomGraph) -> _AtomGraph:
        data[NODE_FEATURE] = self.linear(data[NODE_FEATURE])
        return data


class AtomReduce(paddle.nn.Layer):
    """Per-graph sum of a per-atom quantity."""

    def __init__(self, data_key_in: str, data_key_out: str):
        super().__init__()
        self.key_input = data_key_in
        self.key_output = data_key_out

    def forward(self, data: _AtomGraph) -> _AtomGraph:
        data[self.key_output] = scatter(
            data[self.key_input],
            data[BATCH],
            dim=0,
            dim_size=data[NUM_ATOMS].shape[0],
            reduce="sum",
        )
        data[self.key_output] = data[self.key_output].squeeze(1)
        return data


class SelfConnectionLinearIntro(paddle.nn.Layer):
    """Linear skip connection of an interaction block: its output is stored
    and added back by ``SelfConnectionOutro``."""

    def __init__(self, irreps_x: Irreps, irreps_out: Irreps):
        super().__init__()
        self.linear = Linear(irreps_x, irreps_out)

    def forward(self, data: _AtomGraph) -> _AtomGraph:
        data[SELF_CONNECTION_TEMP] = self.linear(data[NODE_FEATURE])
        return data


class SelfConnectionOutro(paddle.nn.Layer):
    """Closes the skip connection opened by ``SelfConnectionLinearIntro``."""

    def forward(self, data: _AtomGraph) -> _AtomGraph:
        data[NODE_FEATURE] = data[NODE_FEATURE] + data[SELF_CONNECTION_TEMP]
        del data[SELF_CONNECTION_TEMP]
        return data


class IrrepsConvolution(paddle.nn.Layer):
    """Equivariant convolution (NequIP, fig. 1.d): the node features of the
    source node are multiplied (tensor product) with the spherical harmonics
    of the edge, with per-edge weights from a fully connected network on the
    edge embedding; the messages are summed over the destination nodes and
    divided by ``denominator``."""

    def __init__(
        self,
        irreps_x: Irreps,
        irreps_filter: Irreps,
        irreps_out: Irreps,
        weight_layer_input_to_hidden: list[int],
        weight_layer_act: _Activation,
        denominator: float = 1.0,
        train_denominator: bool = False,
    ):
        super().__init__()
        self.denominator = paddle.nn.Parameter(
            paddle.FloatTensor([denominator]), requires_grad=train_denominator
        )
        instructions = []
        irreps_mid = []
        for i, (mul_x, ir_x) in enumerate(irreps_x):
            for j, (_, ir_filter) in enumerate(irreps_filter):
                for ir_out in ir_x * ir_filter:
                    if ir_out in irreps_out:
                        k = len(irreps_mid)
                        irreps_mid.append((mul_x, ir_out))
                        instructions.append((i, j, k, "uvu", True))
        irreps_mid = Irreps(irreps_mid)
        irreps_mid, p, _ = irreps_mid.sort()
        instructions = [
            (i_in1, i_in2, p[i_out], mode, train)
            for i_in1, i_in2, i_out, mode, train in instructions
        ]
        self.convolution = TensorProduct(
            irreps_x,
            irreps_filter,
            irreps_mid,
            instructions,
            shared_weights=False,
            internal_weights=False,
        )
        self.weight_nn = FullyConnectedNet(
            weight_layer_input_to_hidden + [self.convolution.weight_numel],
            weight_layer_act,
        )
        _pin_normalization(self.weight_nn)

    def forward(self, data: _AtomGraph) -> _AtomGraph:
        weight = self.weight_nn(data[EDGE_EMBEDDING])
        x = data[NODE_FEATURE]
        edge_src = data[EDGE_IDX][1]
        edge_dst = data[EDGE_IDX][0]
        message = self.convolution(x[edge_src], data[EDGE_ATTR], weight)
        x = scatter(message, edge_dst, dim=0, dim_size=len(x))
        x = x.div(self.denominator)
        data[NODE_FEATURE] = x
        return data


class EquivariantGate(paddle.nn.Layer):
    """Gated nonlinearity: the scalar irreps are activated, and every
    non-scalar irrep is multiplied by an activated scalar gate. ``act_scalar``
    / ``act_gate`` map the parity letter (``"e"`` / ``"o"``) to the activation
    of the scalar features / gates of that parity."""

    def __init__(
        self,
        irreps_x: Irreps,
        act_scalar: dict[str, _Activation],
        act_gate: dict[str, _Activation],
    ):
        super().__init__()
        parity = {"e": 1, "o": -1}
        act_scalar = {parity[k]: v for k, v in act_scalar.items()}
        act_gate = {parity[k]: v for k, v in act_gate.items()}
        irreps_scalars = []
        irreps_gated = []
        for mul, irrep in irreps_x:
            if irrep.l > 0:
                irreps_gated.append((mul, irrep))
            else:
                irreps_scalars.append((mul, irrep))
        irreps_scalars = Irreps(irreps_scalars)
        irreps_gated = Irreps(irreps_gated)
        # one scalar gate per gated irrep, with the parity of the scalars
        gates_parity = 1 if "0e" in irreps_scalars else -1
        irreps_gates = Irreps([(mul, (0, gates_parity)) for mul, _ in irreps_gated])
        self.gate = Gate(
            irreps_scalars,
            [act_scalar[p] for _, (_, p) in irreps_scalars],
            irreps_gates,
            [act_gate[p] for _, (_, p) in irreps_gates],
            irreps_gated,
        )
        _pin_normalization(self.gate)

    @property
    def irreps_in(self) -> Irreps:
        """Irreps the gate consumes: scalars and gates first, gated irreps
        after them."""
        return self.gate.irreps_in

    def forward(self, data: _AtomGraph) -> _AtomGraph:
        data[NODE_FEATURE] = self.gate(data[NODE_FEATURE])
        return data


class ComformerNodeConvLayer(MessagePassing):
    """Invariant node convolution: attention over the incoming edges of each
    node, combined with a gated update."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        edge_dim: int,
        dropout_mlp: float = 0.0,
        dropout_attn: float = 0.0,
    ):
        super().__init__(aggr="add", node_dim=0)
        # Released checkpoints carry this entry; the forward does not use it.
        self.denominator = paddle.nn.Parameter(
            paddle.FloatTensor([1.0]), requires_grad=False
        )
        self.out_channels = out_channels
        self.linear_key = paddle.nn.Linear(in_channels, out_channels)
        self.linear_query = paddle.nn.Linear(in_channels, out_channels)
        self.linear_value = paddle.nn.Linear(in_channels, out_channels)
        self.linear_edge = paddle.nn.Linear(edge_dim, out_channels)
        self.linear_concate = paddle.nn.Linear(out_channels, out_channels)
        self.msg_update = paddle.nn.Sequential(
            paddle.nn.Linear(out_channels * 3, out_channels),
            paddle.nn.SiLU(),
            paddle.nn.Linear(out_channels, out_channels),
        )
        self.key_update = paddle.nn.Sequential(
            paddle.nn.Linear(out_channels * 3, out_channels),
            paddle.nn.SiLU(),
            paddle.nn.Linear(out_channels, out_channels),
        )
        self.bn = ManualLayerNorm(out_channels)
        self.bn_att = ManualLayerNorm(out_channels)
        self.sigmoid = paddle.nn.Sigmoid()
        self.softplus = paddle.nn.Softplus()
        self.linear_reset = paddle.nn.Linear(in_channels, out_channels)
        self.linear_update = paddle.nn.Linear(in_channels, out_channels)
        self.dropout_mlp = ManualDropout(dropout_mlp)
        self.dropout_attn = ManualDropout(dropout_attn)

    def forward(self, data: _AtomGraph) -> _AtomGraph:
        x = data[NODE_FEATURE]
        out = self.propagate(
            data[EDGE_IDX],
            query=self.linear_query(x),
            key=self.linear_key(x),
            value=self.linear_value(x),
            edge_attr=data[EDGE_EMBEDDING],
            size=None,
        )
        out = self.linear_concate(out)
        reset_gate = self.sigmoid(self.linear_reset(x))
        update_gate = self.sigmoid(self.linear_update(x))
        x_reset = reset_gate * x
        x = (1 - update_gate) * x + update_gate * self.softplus(self.bn(out))
        x = (1 - update_gate) * x_reset + update_gate * x
        data[NODE_FEATURE] = x
        return data

    def message(
        self,
        query_i: paddle.Tensor,
        key_i: paddle.Tensor,
        key_j: paddle.Tensor,
        value_j: paddle.Tensor,
        value_i: paddle.Tensor,
        edge_attr: paddle.Tensor,
        index,
        ptr,
        size_i,
    ) -> paddle.Tensor:
        edge_attr = self.linear_edge(edge_attr)
        edge_attr = self.dropout_mlp(edge_attr)
        key_j = self.key_update(paddle.cat((key_i, key_j, edge_attr), dim=-1))
        alpha = query_i * key_j / math.sqrt(self.out_channels)
        alpha = self.dropout_attn(alpha)
        out = self.msg_update(paddle.cat((value_i, value_j, edge_attr), dim=-1))
        out = out * self.sigmoid(self.bn_att(alpha))
        return out


class Rescale(paddle.nn.Layer):
    """``scale * scaled atomic energy + shift``."""

    def __init__(self, shift: float, scale: float, train_shift_scale: bool = False):
        super().__init__()
        self.shift = paddle.nn.Parameter(
            paddle.FloatTensor([shift]), requires_grad=train_shift_scale
        )
        self.scale = paddle.nn.Parameter(
            paddle.FloatTensor([scale]), requires_grad=train_shift_scale
        )

    def forward(self, data: _AtomGraph) -> _AtomGraph:
        data[ATOMIC_ENERGY] = data[SCALED_ATOMIC_ENERGY] * self.scale + self.shift
        return data


class SpeciesWiseRescale(paddle.nn.Layer):
    """``Rescale`` with one shift and one scale per species."""

    def __init__(
        self, shift: list[float], scale: list[float], train_shift_scale: bool = False
    ):
        super().__init__()
        self.shift = paddle.nn.Parameter(
            paddle.FloatTensor(shift), requires_grad=train_shift_scale
        )
        self.scale = paddle.nn.Parameter(
            paddle.FloatTensor(scale), requires_grad=train_shift_scale
        )

    def forward(self, data: _AtomGraph) -> _AtomGraph:
        species = data[ATOM_TYPE]
        data[ATOMIC_ENERGY] = data[SCALED_ATOMIC_ENERGY] * self.scale[species].reshape(
            -1, 1
        ) + self.shift[species].reshape(-1, 1)
        return data


class HIENet(RuntimeMixin, paddle.nn.Layer):
    """HIENet potential with embedded loss (energy/force/stress).

    ``self.backbone`` is a Sequential of named layers that pass a dict of
    tensors; it maps the batch dict to the per-graph total energy under
    ``"inferred_total_energy"`` and is instantiated from ``config`` by
    ``_build_backbone``. Force and stress are not layers: ``_runtime_forward``
    (the runtime boundary) runs the backbone and takes ``paddle.grad`` of the
    total energy with respect to the positions and to a strain leaf that
    ``_forward`` creates and the first backbone layer applies. Single samples
    get a synthesized zero batch vector, so the backbone always runs the
    batched path. The stress label transform (negate + Voigt reorder
    [xx, yy, zz, xy, yz, xz], ``ppmat.metrics.hienet_stress_metric.stress_to_voigt``)
    is applied exactly once before the loss; the converter stores the raw 3x3.

    ``vocab`` (the output of ``build_vocab``) supplies the species mapping,
    overriding the config entries. ``train_dataset`` resolves the symbolic
    ``shift``/``scale`` entries of the config; without it they fall back to
    placeholders. Explicit lists/arrays are used as they are.
    """

    def __init__(
        self,
        config: dict,
        property_names=("energy", "force", "stress"),
        loss_type: str = "huber",
        huber_loss_delta: float = 0.01,
        loss_weights_dict: dict | None = None,
        execution_backend: str = "eager",
        runtime_options: dict | None = None,
        vocab: dict | None = None,
        train_dataset=None,
    ):
        super().__init__()
        # Empty buffer read inside the runtime boundary (see _runtime_forward).
        self.register_buffer(
            "_eager_fallback_marker", paddle.zeros((0,)), persistent=False
        )
        if vocab is not None:
            # Vocabulary-backed species mapping, injected into a shallow
            # config copy; the caller's dict is not mutated. The config
            # "_type_map"/"_number_of_species" entries are not read when a
            # vocab is supplied.
            atom = vocab["atom"]
            config = dict(config)
            config["_type_map"] = dict(atom["atomic_number_to_id"])
            config["_number_of_species"] = atom["num_embeddings"]
        energy_key = next(
            (name for name in property_names if name in _ENERGY_LABEL_ALIASES),
            "energy",
        )
        config = resolve_normalization(config, train_dataset, energy_key)
        self._init_runtime(execution_backend, runtime_options)
        self.config = config
        self.cutoff = config["cutoff"]
        self.type_map = config["_type_map"]
        self.property_names = list(property_names)
        self.loss_type = loss_type
        self.huber_loss_delta = huber_loss_delta
        if loss_type in ("mse_loss", "mse"):
            self.loss_fn = paddle.nn.MSELoss()
        elif loss_type in ("huber", "smooth_l1_loss"):
            self.loss_fn = paddle.nn.HuberLoss(delta=huber_loss_delta)
        elif loss_type == "l1_loss":
            self.loss_fn = paddle.nn.L1Loss()
        else:
            raise ValueError(f"Unknown loss type {loss_type}.")
        if loss_weights_dict is None:
            loss_weights_dict = {"energy": 1.0, "force": 1.0, "stress": 0.01}
        self.loss_weights_dict = loss_weights_dict
        self.backbone = self._build_backbone()
        self._param_dtype = self.backbone.parameters()[0].dtype
        # Atomic-number -> one-hot index lookup table (built once at
        # construction; pure-tensor gather at runtime, no host round-trip).
        lut = [0] * (max(self.type_map) + 1)
        for z, idx in self.type_map.items():
            lut[z] = idx
        self._type_lut_data = lut

    def _build_backbone(self) -> paddle.nn.Sequential:
        """Instantiate the network from ``self.config``. The layer names are
        part of the released checkpoints' key set.

        Layers in order: edge preprocessing (strain, edge vectors) and edge
        embedding (radial basis x cutoff, spherical harmonics); species
        embedding; ``num_invariant_conv`` invariant node convolutions; one
        equivariant interaction block per step of ``irreps_manual``; the
        readout; the (species-wise) shift/scale and the per-graph sum.
        """
        config = self.config
        num_species = config["_number_of_species"]
        irreps_seq = config["irreps_manual"]
        use_bias = config["use_bias_in_linear"]
        lmax_edge = config["lmax_edge"] if config["lmax_edge"] >= 0 else config["lmax"]
        parity = -1 if config["is_parity"] else 1

        radial_basis, edge_dim = _radial_basis(config)
        spherical = SphericalEncoding(
            lmax_edge, parity, normalize=config["_normalize_sph"]
        )
        if config["use_comf_embedding"]:
            edge_embedding = ComformerEdgeEmbedding(
                radial_basis, edge_dim, edge_dim, spherical
            )
        else:
            edge_embedding = EdgeEmbedding(
                radial_basis, _cutoff_function(config), spherical
            )

        layers = OrderedDict()
        layers["edge_preprocess"] = EdgePreprocess()
        layers["edge_embedding"] = edge_embedding
        layers["onehot_idx_to_onehot"] = OnehotEmbedding(num_species)
        one_hot_irreps = Irreps(f"{num_species}x0e")
        layers["onehot_to_feature_x"] = IrrepsDropoutLinear(
            one_hot_irreps,
            Irreps(f"{config['inv_features'][0]}x0e"),
            dropout=config["dropout"],
            biases=use_bias,
        )

        inv_features = config["inv_features"]
        for i in range(config["num_invariant_conv"]):
            layers[f"{i}_invariant_convolution"] = ComformerNodeConvLayer(
                inv_features[i],
                inv_features[i + 1],
                edge_dim,
                dropout_mlp=config["dropout"],
                dropout_attn=config["dropout_attn"],
            )

        act_scalar = {
            parity_key: ACTIVATION_BY_PARITY[parity_key][name]
            for parity_key, name in config["act_scalar"].items()
        }
        act_gate = {
            parity_key: ACTIVATION_BY_PARITY[parity_key][name]
            for parity_key, name in config["act_gate"].items()
        }
        act_radial = ACTIVATION[config["act_radial"]]
        weight_nn_in = [edge_dim] + config["weight_nn_hidden_neurons"]
        num_blocks = len(irreps_seq) - 1
        for i in range(num_blocks):
            irreps_x = Irreps(irreps_seq[i])
            irreps_out = Irreps(irreps_seq[i + 1])
            # the last block keeps the scalar features only
            parity_mode = "even" if i == num_blocks - 1 else "full"
            irreps_out_tp = _infer_irreps_out(
                irreps_x, spherical.irreps_out, irreps_out.lmax, parity_mode
            )
            gate = EquivariantGate(irreps_out, act_scalar, act_gate)
            gate_irreps_in = gate.irreps_in
            layers[f"{i}_self_connection_intro"] = SelfConnectionLinearIntro(
                irreps_x, gate_irreps_in
            )
            layers[f"{i}_self_interaction_1"] = IrrepsLinear(
                irreps_x, irreps_x, biases=use_bias
            )
            layers[f"{i}_convolution"] = IrrepsConvolution(
                irreps_x,
                spherical.irreps_out,
                irreps_out_tp,
                weight_nn_in,
                act_radial,
                config["conv_denominator"],
                config["train_denominator"],
            )
            layers[f"{i}_self_interaction_2"] = IrrepsLinear(
                irreps_out_tp, gate_irreps_in, biases=use_bias
            )
            layers[f"{i}_self_connection_outro"] = SelfConnectionOutro()
            layers[f"{i}_equivariant_gate"] = gate

        final_irreps = Irreps(irreps_seq[-1])
        hidden_irreps = Irreps([(final_irreps.num_irreps // 2, (0, 1))])
        layers["reduce_input_to_hidden"] = IrrepsDropoutLinear(
            final_irreps,
            hidden_irreps,
            dropout=config["dropout"],
            biases=use_bias,
        )
        layers["reduce_hidden_to_energy"] = IrrepsLinear(
            hidden_irreps,
            Irreps("1x0e"),
            data_key_out=SCALED_ATOMIC_ENERGY,
            biases=use_bias,
        )

        shift = config["shift"]
        scale = config["scale"]
        if config["use_species_wise_shift_scale"]:
            # A scalar shift or scale is one value per species.
            if isinstance(shift, Real):
                shift = [shift] * num_species
            if isinstance(scale, Real):
                scale = [scale] * num_species
            rescale = SpeciesWiseRescale(shift, scale, config["train_shift_scale"])
        else:
            rescale = Rescale(shift, scale, config["train_shift_scale"])
        layers["rescale_atomic_energy"] = rescale
        layers["reduce_total_enegy"] = AtomReduce(ATOMIC_ENERGY, TOTAL_ENERGY)
        return paddle.nn.Sequential(layers)

    def forward(self, data, return_loss=True, return_prediction=True):
        """Return ``{"loss_dict", "pred_dict"}`` for a batch.

        With ``return_loss`` (how the trainer calls the model) the energy
        prediction is also exposed under its label key; ``predict()`` leaves
        it out.
        """
        if not (return_loss or return_prediction):
            raise ValueError(
                "At least one of return_loss or return_prediction must be True."
            )
        out = self._forward(data, expose_label_keys=return_loss)
        if not return_loss:
            out["loss_dict"] = {}
        if not return_prediction:
            out["pred_dict"] = {}
        return out

    def predict(self, samples):
        is_list = isinstance(samples, list)
        samples = samples if is_list else [samples]
        results = []
        for sample in samples:
            result = self.forward(
                {"graph": sample}, return_loss=False, return_prediction=True
            )
            results.append({k: v.numpy() for k, v in result["pred_dict"].items()})
        return results if is_list else results[0]

    def _forward(self, data, expose_label_keys=False):
        """Split Batch/Data into tensors + leaves, run the chain, assemble
        the embedded loss and the prediction dict.

        ``expose_label_keys`` adds the energy prediction under its label key
        (see below); ``predict()`` leaves it out and keeps the canonical keys.
        """
        graph = data["graph"]

        # paddle.to_tensor copies every input onto the current device (no
        # forced .cpu()): on GPU this keeps one pure-device numeric graph.
        cart = paddle.to_tensor(graph["cart_coords"])
        lattice = paddle.to_tensor(graph["lattice"])
        edge_index = paddle.to_tensor(graph["edge_index"]).cast("int64")
        pbc_offset = paddle.to_tensor(graph["pbc_offset"]).cast("int64")
        atom_types = paddle.to_tensor(graph["atom_types"]).cast("int64")
        num_atoms = paddle.to_tensor(graph["num_atoms"]).cast("int64")
        batch_vec = getattr(graph, "batch", None)
        if batch_vec is None:
            num_graphs = 1
            batch_idx = paddle.zeros([cart.shape[0]], dtype="int64")
        else:
            batch_idx = paddle.to_tensor(batch_vec).cast("int64")
            num_graphs = int(graph.num_graphs)

        # Float graph inputs follow the backbone parameter dtype.
        if cart.dtype != self._param_dtype:
            cart = cart.cast(self._param_dtype)
        if lattice.dtype != self._param_dtype:
            lattice = lattice.cast(self._param_dtype)

        # Differentiable leaves.
        if "force" in self.property_names:
            cart = cart.detach()
            cart.stop_gradient = False
        strain_leaf = None
        if "stress" in self.property_names:
            strain_leaf = paddle.zeros([num_graphs, 3, 3], dtype=cart.dtype)
            strain_leaf.stop_gradient = False

        # Pure-tensor one-hot index mapping.
        x_idx = paddle.gather(
            paddle.to_tensor(
                self._type_lut_data, dtype="int64", place=atom_types.place
            ),
            atom_types,
        )

        energy, force, stress = self._runtime_forward(
            cart_coords=cart,
            strain_leaf=strain_leaf,
            atom_types_onehot_idx=x_idx,
            edge_index=edge_index,
            pbc_offset=pbc_offset,
            lattice=lattice,
            batch_idx=batch_idx,
            num_graphs=num_graphs,
            num_atoms_per_graph=num_atoms,
        )
        pred_dict = {"energy": energy, "force": force, "stress": stress}
        # The trainer pairs a prediction with its label by key, so the energy
        # prediction is also exposed under its label key when the dataset
        # names the label differently (e.g. uncorrected_total_energy). MPtrj
        # stores a scalar label with one value per frame, hence the
        # (num_graphs, 1) layout its metric masks against.
        if expose_label_keys:
            for name in self.property_names:
                if name in _ENERGY_LABEL_ALIASES and name not in pred_dict:
                    pred_dict[name] = energy.reshape([num_graphs, 1])

        loss_dict = {}
        total_loss = 0.0
        for prop in self.property_names:
            label_raw = data.get(prop, None)
            if label_raw is None:
                continue
            # Dataset-side key aliases (e.g. the raw MPtrj energy field)
            # feed the standard model outputs below.
            pred_key = "energy" if prop in _ENERGY_LABEL_ALIASES else prop
            pred = pred_dict[pred_key]
            label = paddle.to_tensor(label_raw)
            if pred_key == "energy":
                # Per-atom energy: both sides divided by the atom count
                # (cast to pred dtype).
                label = label.reshape([num_graphs]).cast(pred.dtype)
                per_atom = num_atoms.cast(pred.dtype)
                pred = pred.reshape([num_graphs]) / per_atom
                label = label / per_atom
            elif pred_key == "stress":
                # Raw 3x3 label -> model convention; the single loss-side transform.
                label = stress_to_voigt(label.cast(pred.dtype))
                pred = (pred * TO_KB).reshape([-1])
                label = (label * TO_KB).reshape([-1])
            else:
                label = label.cast(pred.dtype)
                pred = pred.reshape([-1])
                label = label.reshape([-1])
            valid = ~paddle.isnan(label)
            valid_pred = pred[valid]
            valid_label = label[valid]
            if valid_label.numel() > 0:
                loss_prop = self.loss_fn(valid_pred, valid_label)
                loss_dict[pred_key] = loss_prop
                total_loss = total_loss + loss_prop * self.loss_weights_dict[pred_key]
        loss_dict["loss"] = total_loss
        return {"loss_dict": loss_dict, "pred_dict": pred_dict}

    @runtime_boundary("forward")
    def _runtime_forward(
        self,
        cart_coords,
        strain_leaf,
        atom_types_onehot_idx,
        edge_index,
        pbc_offset,
        lattice,
        batch_idx,
        num_graphs,
        num_atoms_per_graph,
    ):
        """Run the backbone numeric chain and differentiate the total energy
        w.r.t. the differentiable leaves (one numerical graph)."""
        # Read for its effect on tracing, not for its value. An empty tensor
        # in the traced values makes the SOT tracer skip compiling this call,
        # so the whole boundary runs eagerly. The force and stress gradients
        # are taken inside the boundary, so the forward and its paddle.grad
        # calls must share one eager frame; a partially compiled boundary
        # does not.
        _ = self._eager_fallback_marker
        data = {
            NODE_FEATURE: atom_types_onehot_idx,
            POS: cart_coords,
            CELL: lattice,
            CELL_SHIFT: pbc_offset,
            EDGE_IDX: edge_index,
            BATCH: batch_idx,
            NUM_ATOMS: num_atoms_per_graph,
        }
        if strain_leaf is not None:
            data[STRAIN] = strain_leaf
        data = self.backbone(data)
        energy = data[TOTAL_ENERGY]
        e_sum = paddle.sum(energy)

        # The same graph survives the force call when stress follows.
        if "force" in self.property_names:
            force = -paddle.grad(
                e_sum,
                cart_coords,
                create_graph=self.training,
                retain_graph=self.training or "stress" in self.property_names,
            )[0]
        else:
            force = paddle.zeros_like(cart_coords)

        if "stress" in self.property_names:
            # HIENet stress convention: -dE/dstrain / volume, Voigt
            # [xx,yy,zz,xy,yz,xz].
            volume = paddle.sum(
                lattice[:, 0] * paddle.cross(lattice[:, 1], lattice[:, 2], axis=-1),
                axis=-1,
            )
            sgrad = paddle.grad(
                e_sum,
                strain_leaf,
                create_graph=self.training,
                retain_graph=True,
            )[0]
            stress = paddle.neg(sgrad / volume.reshape([-1, 1, 1]))
            stress = paddle.stack(
                [stress[:, i, j] for (i, j) in STRESS_VOIGT_3X3], axis=1
            )
        else:
            stress = paddle.zeros([num_graphs, 6], dtype=energy.dtype)
        return energy, force, stress
