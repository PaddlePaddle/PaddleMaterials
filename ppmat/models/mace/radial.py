# Copyright (c) 2025 PaddlePaddle Authors. All Rights Reserved.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Radial embedding used by MACE-MP-0.

The Bessel basis and the polynomial envelope are taken from
``ppmat.models.common.radial_basis``. Only the combination MACE expects is
implemented here: the basis multiplied by the cutoff, or the two returned
separately when the interaction block applies the cutoff itself.
"""

import paddle
from paddle import nn

from ppmat.models.common.radial_basis import PolynomialEnvelope
from ppmat.models.common.radial_basis import SphericalBesselBasis

__all__ = ["RadialEmbeddingBlock"]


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
        self.bessel_fn = SphericalBesselBasis(num_radial=num_bessel, cutoff=r_max)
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
        distances = edge_lengths.reshape([-1]) * self.inv_r_max
        cutoff = self.cutoff_fn(distances).reshape([-1, 1])
        radial = self.bessel_fn(distances)
        if not self.apply_cutoff:
            return radial, cutoff
        # The cutoff is folded into the radial features, so the interaction
        # block receives ``cutoff=None`` and must not apply it a second time.
        return radial * cutoff, None
