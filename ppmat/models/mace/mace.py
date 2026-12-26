# Copyright (c) 2024 PaddlePaddle Authors. All Rights Reserved.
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

from __future__ import annotations

from typing import Dict
from typing import List
from typing import Optional
from typing import Sequence
from typing import Tuple
from typing import Union

import numpy as np
import paddle
import paddle.nn as nn
import paddle.nn.functional as F

from ppmat.models.common.e3nn import o3
from ppmat.models.common.e3nn.nn import Activation
from ppmat.models.common.e3nn.nn import FullyConnectedNet
from ppmat.models.common.radial_basis import PolynomialEnvelope
from ppmat.models.common.radial_basis import SphericalBesselBasis
from ppmat.models.mace.symmetric_contraction import SymmetricContraction
from ppmat.utils.scatter import scatter_sum

# MACE-MP-0 covers Z=1..83 and Z=89..94, i.e. exactly num_elements=89 entries.
SUPPORTED_ATOMIC_NUMBERS = list(range(1, 84)) + list(range(89, 95))

# 1 eV/Angstrom^3 = 160.21766208 GPa, the unit used by the PaddleMaterials
# stress labels (same as the CHGNet implementation).
EV_A3_TO_GPA = 160.21766208


def det3x3(matrix: paddle.Tensor) -> paddle.Tensor:
    """Determinant of batched 3x3 matrices.

    ``paddle.linalg.det`` cannot be differentiated twice, which training needs
    when forces/stresses are themselves differentiated, so expand the cofactor
    form explicitly.
    """
    a00, a01, a02 = matrix[:, 0, 0], matrix[:, 0, 1], matrix[:, 0, 2]
    a10, a11, a12 = matrix[:, 1, 0], matrix[:, 1, 1], matrix[:, 1, 2]
    a20, a21, a22 = matrix[:, 2, 0], matrix[:, 2, 1], matrix[:, 2, 2]
    return (
        a00 * (a11 * a22 - a12 * a21)
        - a01 * (a10 * a22 - a12 * a20)
        + a02 * (a10 * a21 - a11 * a20)
    )


def get_edge_vectors_and_lengths(
    positions: paddle.Tensor,  # [n_nodes, 3]
    edge_index: paddle.Tensor,  # [2, n_edges]
    shifts: paddle.Tensor,  # [n_edges, 3]
    normalize: bool = False,
    eps: float = 1e-9,
) -> Tuple[paddle.Tensor, paddle.Tensor]:
    sender = edge_index[0]
    receiver = edge_index[1]
    vectors = positions[receiver] - positions[sender] + shifts  # [n_edges, 3]
    # sqrt(sum(r^2)) instead of paddle.linalg.norm: the norm gradient has no
    # second-order implementation. Clipping the squared length keeps sqrt
    # differentiable; zero-length edges do not occur (self edges are excluded).
    lengths = paddle.sqrt(
        paddle.clip(paddle.sum(vectors * vectors, axis=-1, keepdim=True), min=eps)
    )  # [n_edges, 1]
    if normalize:
        vectors = vectors / lengths
    return vectors, lengths


def get_symmetric_displacement(
    positions: paddle.Tensor,  # [n_nodes, 3]
    unit_shifts: paddle.Tensor,  # [n_edges, 3]
    cell: Optional[paddle.Tensor],  # [n_graphs, 3, 3]
    edge_index: paddle.Tensor,  # [2, n_edges]
    num_graphs: int,
    batch: paddle.Tensor,  # [n_nodes]
    displacement: Optional[paddle.Tensor] = None,  # [n_graphs, 3, 3]
) -> Tuple[paddle.Tensor, paddle.Tensor, paddle.Tensor]:
    if cell is None:
        cell = paddle.zeros([num_graphs * 3, 3], dtype=positions.dtype)
    sender = edge_index[0]
    if displacement is None:
        displacement = paddle.zeros([num_graphs, 3, 3], dtype=positions.dtype)
        # Keep displacement connected to the autograd graph of positions so the
        # virial is always defined, exactly like the official implementation.
        displacement = displacement + positions.sum() * 0.0
    symmetric_displacement = 0.5 * (
        displacement + displacement.transpose([0, 2, 1])
    )  # [n_graphs, 3, 3]
    # r' = r + r @ eps, written with bmm because Paddle's einsum gradient has no
    # second-order implementation.
    positions = positions + paddle.bmm(
        positions.unsqueeze(-2), symmetric_displacement[batch]
    ).squeeze(-2)
    cell = cell.reshape([-1, 3, 3])
    cell = cell + paddle.matmul(cell, symmetric_displacement)
    shifts = paddle.bmm(unit_shifts.unsqueeze(-2), cell[batch[sender]]).squeeze(-2)
    return positions, shifts, displacement


def compute_forces(
    energy: paddle.Tensor, positions: paddle.Tensor, training: bool = True
) -> paddle.Tensor:
    grad_outputs = [paddle.ones_like(energy)]
    gradient = paddle.grad(
        outputs=[energy],
        inputs=[positions],
        grad_outputs=grad_outputs,
        retain_graph=training,
        create_graph=training,
        allow_unused=True,
    )[0]
    if gradient is None:
        return paddle.zeros_like(positions)
    return -1 * gradient


def compute_forces_virials(
    energy: paddle.Tensor,
    positions: paddle.Tensor,
    displacement: paddle.Tensor,
    cell: paddle.Tensor,
    training: bool = True,
    compute_stress: bool = False,
) -> Tuple[paddle.Tensor, paddle.Tensor, Optional[paddle.Tensor]]:
    grad_outputs = [paddle.ones_like(energy)]
    forces, virials = paddle.grad(
        outputs=[energy],
        inputs=[positions, displacement],
        grad_outputs=grad_outputs,
        retain_graph=training,
        create_graph=training,
        allow_unused=True,
    )
    stress = paddle.zeros_like(displacement)
    if compute_stress and virials is not None:
        cell = cell.reshape([-1, 3, 3])
        volume = paddle.abs(det3x3(cell)).unsqueeze(-1)  # [n_graphs, 1]
        stress = virials / volume.reshape([-1, 1, 1])
        stress = paddle.where(
            paddle.abs(stress) < 1e10, stress, paddle.zeros_like(stress)
        )
    if forces is None:
        forces = paddle.zeros_like(positions)
    if virials is None:
        virials = paddle.zeros([1, 3, 3], dtype=positions.dtype)
    return -1 * forces, -1 * virials, stress


def silu(x: paddle.Tensor) -> paddle.Tensor:
    """Numerically stable SiLU.

    ``paddle.nn.functional.silu`` produces ``nan`` gradients for the large
    pre-activations the MACE radial MLP reaches with real weights, so build it
    from the (stable) sigmoid instead. Mathematically identical to SiLU.

    The ``e3nn_cst`` attribute pins ``normalize2mom`` to the exact constant
    e3nn uses, so the converted MACE-MP-0 weights reproduce the PyTorch model.
    Without the attribute the public e3nn package keeps its Monte-Carlo
    estimate, which is what the other models (InfGCN, SphereNet) were trained
    with.
    """
    return x * F.sigmoid(x)


silu.e3nn_cst = 1.6791767923989418


def tp_out_irreps_with_instructions(irreps1, irreps2, target_irreps):
    """Enumerate the ``"uvu"`` tensor product paths that end up in
    ``target_irreps``.

    Returns the sorted output irreps and the corresponding instruction list.
    """
    irreps1 = o3.Irreps(irreps1)
    irreps2 = o3.Irreps(irreps2)
    target_irreps = o3.Irreps(target_irreps)

    trainable = True
    irreps_out_list = []
    instructions = []
    for i, (mul, ir_in) in enumerate(irreps1):
        for j, (_, ir_edge) in enumerate(irreps2):
            for ir_out in ir_in * ir_edge:
                if ir_out in target_irreps:
                    k = len(irreps_out_list)
                    irreps_out_list.append((mul, ir_out))
                    instructions.append((i, j, k, "uvu", trainable))

    irreps_out = o3.Irreps(irreps_out_list)
    irreps_out, permut, _ = irreps_out.sort()

    instructions = [
        (i1, i2, permut[i_out], mode, train)
        for i1, i2, i_out, mode, train in instructions
    ]

    instructions = sorted(instructions, key=lambda x: x[2])
    return irreps_out, instructions


class reshape_irreps(nn.Layer):
    """Reshape ``[batch, irreps.dim]`` into ``[batch, mul * irreps.dim]`` blocks.

    Mirrors ``mace.modules.irreps_tools.reshape_irreps`` (the ``mul_ir``
    layout); the module has no parameters, so it does not appear in the
    checkpoint.
    """

    def __init__(self, irreps) -> None:
        super().__init__()
        self.irreps = o3.Irreps(irreps)
        self.dims = []
        self.muls = []
        for mul, ir in self.irreps:
            self.dims.append(ir.dim)
            self.muls.append(mul)

    def forward(self, tensor: paddle.Tensor) -> paddle.Tensor:
        ix = 0
        out = []
        batch = tensor.shape[0]
        for mul, d in zip(self.muls, self.dims):
            field = tensor[:, ix : ix + mul * d]
            ix += mul * d
            out.append(field.reshape([batch, mul, d]))
        return paddle.concat(out, axis=-1)

    def __repr__(self):
        return f"{self.__class__.__name__}({self.irreps})"


class EquivariantProductBasisBlock(nn.Layer):
    def __init__(
        self,
        node_feats_irreps: Union[str, o3.Irreps],
        target_irreps: Union[str, o3.Irreps],
        correlation: int,
        use_sc: bool = True,
        num_elements: Optional[int] = None,
        use_agnostic_product: bool = False,
        dtype=None,
    ) -> None:
        super().__init__()

        self.use_sc = use_sc
        self.use_agnostic_product = use_agnostic_product
        if self.use_agnostic_product:
            num_elements = 1

        self.symmetric_contractions = SymmetricContraction(
            irreps_in=node_feats_irreps,
            irreps_out=target_irreps,
            correlation=correlation,
            num_elements=num_elements,
            dtype=dtype,
        )
        self.linear = o3.Linear(
            target_irreps,
            target_irreps,
            internal_weights=True,
            shared_weights=True,
        )

    def forward(
        self,
        node_feats: paddle.Tensor,
        sc: Optional[paddle.Tensor],
        node_attrs: paddle.Tensor,
    ) -> paddle.Tensor:
        if self.use_agnostic_product:
            node_attrs = paddle.ones([node_feats.shape[0], 1], dtype=node_feats.dtype)
        node_feats = self.symmetric_contractions(node_feats, node_attrs)
        if self.use_sc and sc is not None:
            return self.linear(node_feats) + sc
        return self.linear(node_feats)


class RealAgnosticResidualInteractionBlock(nn.Layer):
    def __init__(
        self,
        node_attrs_irreps: Union[str, o3.Irreps],
        node_feats_irreps: Union[str, o3.Irreps],
        edge_attrs_irreps: Union[str, o3.Irreps],
        edge_feats_irreps: Union[str, o3.Irreps],
        target_irreps: Union[str, o3.Irreps],
        hidden_irreps: Union[str, o3.Irreps],
        avg_num_neighbors: float,
        edge_irreps: Optional[Union[str, o3.Irreps]] = None,
        radial_MLP: Optional[List[int]] = None,
    ) -> None:
        super().__init__()

        self.node_attrs_irreps = o3.Irreps(node_attrs_irreps)
        self.node_feats_irreps = o3.Irreps(node_feats_irreps)
        self.edge_attrs_irreps = o3.Irreps(edge_attrs_irreps)
        self.edge_feats_irreps = o3.Irreps(edge_feats_irreps)
        self.target_irreps = o3.Irreps(target_irreps)
        self.hidden_irreps = o3.Irreps(hidden_irreps)
        self.register_buffer(
            "avg_num_neighbors",
            paddle.to_tensor(
                float(avg_num_neighbors), dtype=paddle.get_default_dtype()
            ),
        )
        if radial_MLP is None:
            radial_MLP = [64, 64, 64]
        self.radial_MLP = radial_MLP
        if edge_irreps is None:
            edge_irreps = self.node_feats_irreps
        self.edge_irreps = o3.Irreps(edge_irreps)

        # First linear
        self.linear_up = o3.Linear(
            self.node_feats_irreps,
            self.edge_irreps,
            internal_weights=True,
            shared_weights=True,
        )
        # TensorProduct
        irreps_mid, instructions = tp_out_irreps_with_instructions(
            self.edge_irreps,
            self.edge_attrs_irreps,
            self.target_irreps,
        )
        self.conv_tp = o3.TensorProduct(
            self.edge_irreps,
            self.edge_attrs_irreps,
            irreps_mid,
            instructions=instructions,
            shared_weights=False,
            internal_weights=False,
        )
        self.irreps_mid = irreps_mid

        # Convolution weights
        input_dim = self.edge_feats_irreps.num_irreps
        self.conv_tp_weights = FullyConnectedNet(
            [input_dim] + self.radial_MLP + [self.conv_tp.weight_numel],
            silu,
        )

        # Linear
        self.irreps_out = self.target_irreps
        self.linear = o3.Linear(
            irreps_mid,
            self.irreps_out,
            internal_weights=True,
            shared_weights=True,
        )

        # Selector TensorProduct
        self.skip_tp = o3.FullyConnectedTensorProduct(
            self.node_feats_irreps,
            self.node_attrs_irreps,
            self.hidden_irreps,
            internal_weights=True,
            shared_weights=True,
        )
        self.reshape = reshape_irreps(self.irreps_out)

    def forward(
        self,
        node_attrs: paddle.Tensor,
        node_feats: paddle.Tensor,
        edge_attrs: paddle.Tensor,
        edge_feats: paddle.Tensor,
        edge_index: paddle.Tensor,
        cutoff: Optional[paddle.Tensor] = None,
    ) -> Tuple[paddle.Tensor, paddle.Tensor]:
        sc = self.skip_tp(node_feats, node_attrs)
        node_feats = self.linear_up(node_feats)
        tp_weights = self.conv_tp_weights(edge_feats)
        if cutoff is not None:
            tp_weights = tp_weights * cutoff
        mji = self.conv_tp(node_feats[edge_index[0]], edge_attrs, tp_weights)
        message = scatter_sum(
            src=mji, index=edge_index[1], dim=0, dim_size=node_feats.shape[0]
        )
        message = self.linear(message) / self.avg_num_neighbors
        return self.reshape(message), sc


class LinearNodeEmbeddingBlock(nn.Layer):
    def __init__(
        self,
        irreps_in: Union[str, o3.Irreps],
        irreps_out: Union[str, o3.Irreps],
    ) -> None:
        super().__init__()
        self.linear = o3.Linear(
            irreps_in=irreps_in,
            irreps_out=irreps_out,
            internal_weights=True,
            shared_weights=True,
        )

    def forward(self, node_attrs: paddle.Tensor) -> paddle.Tensor:
        return self.linear(node_attrs)


class LinearReadoutBlock(nn.Layer):
    def __init__(
        self,
        irreps_in: Union[str, o3.Irreps],
        irrep_out: Union[str, o3.Irreps] = "1x0e",
    ) -> None:
        super().__init__()
        self.linear = o3.Linear(
            irreps_in=irreps_in,
            irreps_out=irrep_out,
            internal_weights=True,
            shared_weights=True,
        )

    def forward(
        self, x: paddle.Tensor, heads: Optional[paddle.Tensor] = None
    ) -> paddle.Tensor:
        del heads
        return self.linear(x)


class NonLinearReadoutBlock(nn.Layer):
    def __init__(
        self,
        irreps_in: Union[str, o3.Irreps],
        MLP_irreps: Union[str, o3.Irreps],
        gate,
        irrep_out: Union[str, o3.Irreps] = "1x0e",
        num_heads: int = 1,
    ) -> None:
        super().__init__()
        self.hidden_irreps = MLP_irreps
        self.num_heads = num_heads
        self.linear_1 = o3.Linear(
            irreps_in=irreps_in,
            irreps_out=self.hidden_irreps,
            internal_weights=True,
            shared_weights=True,
        )
        self.non_linearity = Activation(irreps_in=self.hidden_irreps, acts=[gate])
        self.linear_2 = o3.Linear(
            irreps_in=self.hidden_irreps,
            irreps_out=irrep_out,
            internal_weights=True,
            shared_weights=True,
        )

    def forward(
        self, x: paddle.Tensor, heads: Optional[paddle.Tensor] = None
    ) -> paddle.Tensor:
        del heads
        x = self.non_linearity(self.linear_1(x))
        return self.linear_2(x)


class AtomicEnergiesBlock(nn.Layer):
    def __init__(self, atomic_energies) -> None:
        super().__init__()
        energies = paddle.to_tensor(
            np.asarray(atomic_energies, dtype=np.float64),
            dtype=paddle.get_default_dtype(),
        )
        self.register_buffer("atomic_energies", energies)  # [n_elements, n_heads]

    def forward(self, x: paddle.Tensor) -> paddle.Tensor:
        # The checkpoint stores a 1-D [n_elements] tensor, i.e. a single head.
        energies = self.atomic_energies.reshape([-1, 1]).astype(x.dtype)
        return paddle.matmul(x, energies)


class ScaleShiftBlock(nn.Layer):
    def __init__(self, scale: float, shift: float) -> None:
        super().__init__()
        dtype = paddle.get_default_dtype()
        self.register_buffer("scale", paddle.to_tensor(float(scale), dtype=dtype))
        self.register_buffer("shift", paddle.to_tensor(float(shift), dtype=dtype))

    def forward(self, x: paddle.Tensor, head: paddle.Tensor) -> paddle.Tensor:
        scale = self.scale
        shift = self.shift
        if scale.ndim == 0:
            scale = scale.reshape([1])
        if shift.ndim == 0:
            shift = shift.reshape([1])
        return scale[head] * x + shift[head]


class MaceBesselBasis(SphericalBesselBasis):
    """`SphericalBesselBasis` in the layout used by MACE checkpoints.

    The common basis stores ``frequencies = pi * n`` and evaluates
    ``sin(frequencies * d / r_max) / (d / r_max)``. MACE stores
    ``bessel_weights = pi * n / r_max`` and evaluates ``sin(bessel_weights * d) / d``
    on the raw distance, which is the same basis with a different
    parameterisation. The MACE layout is kept so that the official and released
    checkpoints load without rescaling the frequencies.
    """

    def __init__(self, num_radial: int, cutoff: float) -> None:
        super().__init__(num_radial=num_radial, cutoff=cutoff)
        dtype = paddle.get_default_dtype()
        self.bessel_weights = self.create_parameter(
            shape=[num_radial],
            dtype=dtype,
            default_initializer=nn.initializer.Assign(self.frequencies / cutoff),
        )
        del self.frequencies
        # sqrt(2 / r_max**3) * r_max == sqrt(2 / r_max), as in MACE
        self.prefactor = float(self.norm_const) * cutoff

    def forward(self, edge_lengths: paddle.Tensor) -> paddle.Tensor:  # [n_edges, 1]
        return (
            self.prefactor
            * paddle.sin(self.bessel_weights * edge_lengths)
            / (edge_lengths)
        )


class RadialEmbeddingBlock(nn.Layer):
    """Bessel radial basis with a polynomial cutoff."""

    def __init__(
        self,
        r_max: float,
        num_bessel: int,
        num_polynomial_cutoff: int,
        radial_type: str = "bessel",
        apply_cutoff: bool = True,
    ):
        super().__init__()
        if radial_type != "bessel":
            raise NotImplementedError(
                f"MACE-MP-0 only uses the Bessel basis, got radial_type={radial_type}."
            )
        self.bessel_fn = MaceBesselBasis(num_radial=num_bessel, cutoff=r_max)
        self.cutoff_fn = PolynomialEnvelope(exponent=num_polynomial_cutoff)
        self.inv_r_max = 1.0 / r_max
        self.out_dim = num_bessel
        self.apply_cutoff = apply_cutoff

    def forward(
        self,
        edge_lengths: paddle.Tensor,  # [n_edges, 1]
        node_attrs=None,
        edge_index=None,
        atomic_numbers=None,
    ):
        lengths = edge_lengths.reshape([-1])
        cutoff = self.cutoff_fn(lengths * self.inv_r_max).reshape([-1, 1])
        radial = self.bessel_fn(edge_lengths)
        if not self.apply_cutoff:
            return radial, cutoff
        # The cutoff is folded into the radial features, so the interaction
        # block receives ``cutoff=None`` and must not apply it a second time.
        return radial * cutoff, None


class MACE(nn.Layer):
    """MACE interatomic potential.

    Exposes the ``forward`` / ``predict`` interface used by the
    PaddleMaterials Trainer and Predictor and returns ``energy_per_atom``,
    ``force`` and ``stress``.

    Args:
        r_max: Cutoff radius in Angstrom.
        num_bessel: Number of Bessel radial basis functions.
        num_polynomial_cutoff: Polynomial cutoff exponent.
        max_ell: Maximum spherical harmonic degree of the edge attributes.
        num_interactions: Number of message passing layers.
        num_elements: Number of atomic-number one-hot entries.
        hidden_irreps: Hidden node feature irreps.
        MLP_irreps: Irreps of the non-linear readout MLP.
        correlation: Correlation order of the symmetric contractions.
        radial_MLP: Hidden widths of the radial (convolution weight) MLP.
        avg_num_neighbors: Average number of neighbors used to normalize the
            aggregated messages.
        atomic_numbers: Atomic numbers of the ``num_elements`` one-hot
            entries, in the order used by the checkpoint.
        atomic_energies: Reference (isolated atom) energies, one per element.
        atomic_inter_scale: Scale of the ``ScaleShiftBlock``.
        atomic_inter_shift: Shift of the ``ScaleShiftBlock``.
        apply_cutoff: Fold the polynomial cutoff into the radial features.
        keep_last_layer_irreps: Keep the full hidden irreps in the last layer.
        use_last_readout_only: Only use the final (non-linear) readout.
    """

    def __init__(
        self,
        r_max: float = 6.0,
        num_bessel: int = 8,
        num_polynomial_cutoff: int = 5,
        max_ell: int = 3,
        num_interactions: int = 2,
        num_elements: int = 89,
        hidden_irreps: Union[str, o3.Irreps] = "128x0e",
        MLP_irreps: Union[str, o3.Irreps] = "16x0e",
        correlation: Union[int, Sequence[int]] = 3,
        radial_MLP: Optional[Sequence[int]] = None,
        avg_num_neighbors: float = 1.0,
        atomic_numbers: Optional[Sequence[int]] = None,
        atomic_energies=None,
        atomic_inter_scale: float = 1.0,
        atomic_inter_shift: float = 0.0,
        apply_cutoff: bool = True,
        keep_last_layer_irreps: bool = False,
        use_last_readout_only: bool = False,
        property_names: Optional[Sequence[str]] = None,
        loss_type: str = "smooth_l1_loss",
        huber_loss_delta: float = 0.1,
        loss_weights_dict: Optional[Dict[str, float]] = None,
    ):
        super().__init__()

        self.num_elements = num_elements

        self.property_names = list(
            property_names or ["energy_per_atom", "force", "stress"]
        )
        self.loss_weights_dict = loss_weights_dict or {
            "energy_per_atom": 1.0,
            "force": 1.0,
            "stress": 0.1,
        }

        if loss_type == "mse_loss":
            self.loss_fn = nn.MSELoss()
        elif loss_type in ("smooth_l1_loss", "huber_loss"):
            self.loss_fn = nn.SmoothL1Loss(delta=huber_loss_delta)
        elif loss_type == "l1_loss":
            self.loss_fn = nn.L1Loss()
        else:
            raise ValueError(f"Unknown loss_type: {loss_type}")

        # Buffers shared with the official checkpoint.
        if atomic_numbers is None:
            atomic_numbers = SUPPORTED_ATOMIC_NUMBERS
        atomic_numbers = np.asarray(atomic_numbers, dtype=np.int64).reshape([-1])
        self.register_buffer(
            "atomic_numbers", paddle.to_tensor(atomic_numbers, dtype="int64")
        )
        self.register_buffer(
            "r_max",
            paddle.to_tensor(float(r_max), dtype=paddle.get_default_dtype()),
        )
        self.register_buffer(
            "num_interactions", paddle.to_tensor(int(num_interactions), dtype="int64")
        )

        hidden_irreps = o3.Irreps(hidden_irreps)
        MLP_irreps = o3.Irreps(MLP_irreps)
        if isinstance(correlation, int):
            correlation = [correlation] * num_interactions

        # Embedding
        node_attr_irreps = o3.Irreps([(num_elements, (0, 1))])
        node_feats_irreps = o3.Irreps([(hidden_irreps.count(o3.Irrep(0, 1)), (0, 1))])
        self.node_embedding = LinearNodeEmbeddingBlock(
            irreps_in=node_attr_irreps,
            irreps_out=node_feats_irreps,
        )
        self.radial_embedding = RadialEmbeddingBlock(
            r_max=r_max,
            num_bessel=num_bessel,
            num_polynomial_cutoff=num_polynomial_cutoff,
            apply_cutoff=apply_cutoff,
        )
        edge_feats_irreps = o3.Irreps(f"{self.radial_embedding.out_dim}x0e")

        sh_irreps = o3.Irreps.spherical_harmonics(max_ell)
        num_features = hidden_irreps.count(o3.Irrep(0, 1))
        interaction_irreps = (sh_irreps * num_features).sort()[0].simplify()
        interaction_irreps_first = (sh_irreps * num_features).sort()[0].simplify()

        self.spherical_harmonics = o3.SphericalHarmonics(
            sh_irreps, normalize=True, normalization="component"
        )
        if radial_MLP is None:
            radial_MLP = [64, 64, 64]
        if atomic_energies is None:
            atomic_energies = np.zeros([num_elements], dtype=np.float64)
        self.atomic_energies_fn = AtomicEnergiesBlock(atomic_energies)

        # Interactions and readout
        if num_interactions == 1:
            hidden_irreps_out = str(hidden_irreps[0])
        else:
            hidden_irreps_out = hidden_irreps
        inter = RealAgnosticResidualInteractionBlock(
            node_attrs_irreps=node_attr_irreps,
            node_feats_irreps=node_feats_irreps,
            edge_attrs_irreps=sh_irreps,
            edge_feats_irreps=edge_feats_irreps,
            target_irreps=interaction_irreps_first,
            hidden_irreps=hidden_irreps_out,
            avg_num_neighbors=avg_num_neighbors,
            radial_MLP=radial_MLP,
        )
        self.interactions = nn.LayerList([inter])

        # The residual interaction block always provides the self connection at
        # the first layer (its name contains "Residual").
        node_feats_irreps_out = inter.target_irreps
        prod = EquivariantProductBasisBlock(
            node_feats_irreps=node_feats_irreps_out,
            target_irreps=hidden_irreps_out,
            correlation=correlation[0],
            num_elements=num_elements,
            use_sc=True,
        )
        self.products = nn.LayerList([prod])

        self.readouts = nn.LayerList()
        if not use_last_readout_only:
            self.readouts.append(LinearReadoutBlock(hidden_irreps_out, "1x0e"))

        for i in range(num_interactions - 1):
            if i == num_interactions - 2 and not keep_last_layer_irreps:
                # Select only scalars for the last layer.
                hidden_irreps_out = str(hidden_irreps[0])
            else:
                hidden_irreps_out = hidden_irreps
            inter = RealAgnosticResidualInteractionBlock(
                node_attrs_irreps=node_attr_irreps,
                node_feats_irreps=hidden_irreps,
                edge_attrs_irreps=sh_irreps,
                edge_feats_irreps=edge_feats_irreps,
                target_irreps=interaction_irreps,
                hidden_irreps=hidden_irreps_out,
                avg_num_neighbors=avg_num_neighbors,
                radial_MLP=radial_MLP,
            )
            self.interactions.append(inter)
            prod = EquivariantProductBasisBlock(
                node_feats_irreps=interaction_irreps,
                target_irreps=hidden_irreps_out,
                correlation=correlation[i + 1],
                num_elements=num_elements,
                use_sc=True,
            )
            self.products.append(prod)
            if i == num_interactions - 2:
                self.readouts.append(
                    NonLinearReadoutBlock(
                        irreps_in=hidden_irreps_out,
                        MLP_irreps=(MLP_irreps * 1).simplify(),
                        gate=silu,
                        irrep_out="1x0e",
                        num_heads=1,
                    )
                )
            elif not use_last_readout_only:
                self.readouts.append(LinearReadoutBlock(hidden_irreps, "1x0e"))

        self.scale_shift = ScaleShiftBlock(
            scale=atomic_inter_scale, shift=atomic_inter_shift
        )

    def _node_attrs(self, atom_types, dtype):
        """One-hot atomic-number descriptors ``[n_nodes, num_elements]``."""
        return paddle.cast(
            atom_types.reshape([-1, 1]) == self.atomic_numbers.reshape([1, -1]),
            dtype,
        )

    def _forward(self, data):
        """Compute standardized predictions from a batched PGL graph."""
        # Trainer passes {"graph": batched_graph, ...labels}; Predictor passes
        # the pgl.Graph directly.
        graph = data["graph"] if isinstance(data, dict) else data
        graph = graph.tensor()
        dtype = self.node_embedding.linear.weight.dtype

        need_force = "force" in self.property_names
        need_stress = "stress" in self.property_names

        atom_types = graph.node_feat["atom_types"].astype("int64")
        num_atoms = graph.node_feat["num_atoms"].astype(dtype)
        node_attrs = self._node_attrs(atom_types, dtype)

        num_atoms_arange = paddle.arange(atom_types.shape[0], dtype="int64")
        node_heads = paddle.zeros([atom_types.shape[0]], dtype="int64")

        # Edge vectors and lengths. The virial needs the symmetric displacement
        # of positions and cell, exactly as in the official implementation.
        positions = graph.node_feat["cart_coords"].astype(dtype)
        positions.stop_gradient = False
        cell = graph.node_feat.get("lattice", None)
        if cell is not None:
            cell = cell.astype(dtype).reshape([-1, 3, 3])
        edge_index = paddle.transpose(graph.edges, [1, 0]).astype("int64")
        unit_shifts = graph.edge_feat.get("pbc_offset", None)
        if unit_shifts is None:
            unit_shifts = paddle.zeros([edge_index.shape[1], 3], dtype=dtype)
        else:
            unit_shifts = unit_shifts.astype(dtype).reshape([-1, 3])
        batch = graph.graph_node_id.reshape([-1]).astype("int64")
        num_graphs = int(graph.num_graph)

        displacement = None
        if need_stress:
            positions, shifts, displacement = get_symmetric_displacement(
                positions=positions,
                unit_shifts=unit_shifts,
                cell=cell,
                edge_index=edge_index,
                num_graphs=num_graphs,
                batch=batch,
            )
        elif cell is None:
            shifts = paddle.zeros_like(unit_shifts)
        else:
            shifts = paddle.bmm(
                unit_shifts.unsqueeze(-2), cell[batch[edge_index[0]]]
            ).squeeze(-2)
        vectors, lengths = get_edge_vectors_and_lengths(
            positions=positions,
            edge_index=edge_index,
            shifts=shifts,
        )

        # Atomic (reference) energies, one head per element.
        node_e0 = paddle.gather_nd(
            self.atomic_energies_fn(node_attrs),
            paddle.stack([num_atoms_arange, node_heads], axis=1),
        )
        e0 = scatter_sum(src=node_e0, index=batch, dim=0, dim_size=num_graphs).astype(
            vectors.dtype
        )

        # Embeddings
        node_feats = self.node_embedding(node_attrs)
        edge_attrs = self.spherical_harmonics(vectors)
        edge_feats, cutoff = self.radial_embedding(
            lengths, node_attrs, edge_index, self.atomic_numbers
        )
        pair_node_energy = paddle.zeros_like(node_e0)

        # Interactions
        node_es_list = [pair_node_energy]
        node_feats_list = []
        for interaction, product in zip(self.interactions, self.products):
            node_feats, sc = interaction(
                node_attrs=node_attrs,
                node_feats=node_feats,
                edge_attrs=edge_attrs,
                edge_feats=edge_feats,
                edge_index=edge_index,
                cutoff=cutoff,
            )
            node_feats = product(node_feats=node_feats, sc=sc, node_attrs=node_attrs)
            node_feats_list.append(node_feats)

        for i, readout in enumerate(self.readouts):
            feat_idx = -1 if len(self.readouts) == 1 else i
            node_es_list.append(
                paddle.gather_nd(
                    readout(node_feats_list[feat_idx], node_heads),
                    paddle.stack([num_atoms_arange, node_heads], axis=1),
                )
            )

        node_inter_es = paddle.sum(paddle.stack(node_es_list, axis=0), axis=0)
        node_inter_es = self.scale_shift(node_inter_es, node_heads)
        inter_e = scatter_sum(
            src=node_inter_es,
            index=batch,
            dim=-1,
            dim_size=num_graphs,
        )

        total_energy = e0 + inter_e

        forces = None
        stress = None
        if need_stress:
            forces, _, stress = compute_forces_virials(
                energy=inter_e,
                positions=positions,
                displacement=displacement,
                cell=cell,
                training=self.training,
                compute_stress=True,
            )
        elif need_force:
            forces = compute_forces(
                energy=inter_e,
                positions=positions,
                training=self.training,
            )
        if stress is not None:
            stress = stress * EV_A3_TO_GPA

        # Keep the per-graph shape [num_graphs, 1] used by the dataset labels and
        # by the other interatomic potentials, so metrics can compare directly.
        energy_per_atom = (total_energy / paddle.clip(num_atoms, min=1.0)).reshape(
            [num_graphs, 1]
        )

        pred_dict = {}
        if "energy_per_atom" in self.property_names:
            pred_dict["energy_per_atom"] = energy_per_atom
        if "force" in self.property_names and forces is not None:
            pred_dict["force"] = forces
        if "stress" in self.property_names and stress is not None:
            pred_dict["stress"] = stress
        return pred_dict

    def forward(self, data, return_loss=True, return_prediction=True):
        """Return standardized predictions and optional training losses."""
        pred_dict = self._forward(data)

        loss_dict = {}
        if return_loss:
            loss = paddle.to_tensor(0.0, dtype="float32")
            for property_name, pred in pred_dict.items():
                label = data[property_name]
                pred_flat = pred.reshape([-1])
                if not isinstance(label, paddle.Tensor):
                    label = paddle.to_tensor(label, dtype=pred_flat.dtype)
                label_flat = label.astype(pred_flat.dtype).reshape([-1])
                valid = ~paddle.isnan(label_flat)
                if int(valid.astype("int64").sum()) == 0:
                    continue
                loss_property = self.loss_fn(pred_flat[valid], label_flat[valid])
                loss_dict[property_name] = loss_property
                loss = loss + loss_property * self.loss_weights_dict[property_name]
            loss_dict["loss"] = loss

        prediction = pred_dict if return_prediction else {}
        return {"loss_dict": loss_dict, "pred_dict": prediction}

    def predict(self, data):
        """Return standardized predictions for Predictor."""
        pred = self.forward(
            data,
            return_loss=False,
            return_prediction=True,
        )["pred_dict"]
        return {
            key: value.numpy() if isinstance(value, paddle.Tensor) else value
            for key, value in pred.items()
        }
