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

"""Symmetric contraction layers.

Tensor layout convention:
    x : node features, shape ``(num_nodes, num_features, num_ell)``
    y : one-hot node attributes, shape ``(num_nodes, num_elements)``
    output : shape ``(num_nodes, irreps_out.dim)``
"""

from typing import Union

import paddle
from paddle import nn

from ppmat.models.common.e3nn.o3 import Irreps
from ppmat.models.common.e3nn.o3 import U_matrix_real
from ppmat.models.common.e3nn.o3._einsum import einsum

# Angular-momentum labels for the contraction equations.  ``b`` node, ``e``
# element, ``f`` feature, ``p`` coupling path, ``o`` output irrep.
_L_LABELS = "kmnqrstuvw"


def _u_labels(u_matrix, correlation):
    has_irrep_out = u_matrix.ndim == correlation + 2
    return (["o"] if has_irrep_out else []) + list(_L_LABELS[:correlation]) + ["p"]


class Contraction(nn.Layer):
    def __init__(
        self,
        irreps_in: Union[str, Irreps],
        irrep_out: Union[str, Irreps],
        correlation: int,
        num_elements: int,
        dtype=None,
    ) -> None:
        super().__init__()

        self.irreps_in = Irreps(irreps_in)
        self.irrep_out = Irreps(irrep_out)
        self.num_features = self.irreps_in.count((0, 1))
        self.coupling_irreps = Irreps([irrep.ir for irrep in self.irreps_in])
        self.correlation = correlation

        for nu in range(1, correlation + 1):
            u_matrix = U_matrix_real(
                irreps_in=self.coupling_irreps,
                irreps_out=self.irrep_out,
                correlation=nu,
                dtype=dtype,
            )[-1]
            self.register_buffer(f"U_matrix_{nu}", u_matrix)

        self.weights = nn.ParameterList()
        for i in range(correlation, 0, -1):
            num_params = self.U_tensors(i).shape[-1]
            w = paddle.randn(
                [num_elements, num_params, self.num_features], dtype=dtype
            ) / num_params
            # ``paddle.nn.Parameter`` only exists from Paddle 3.2 onwards, while
            # the repository still supports Paddle 3.1. ``create_parameter`` is
            # available in every supported version and registers the tensor under
            # the same attribute name, so the state-dict layout is unchanged.
            param = self.create_parameter(
                shape=w.shape,
                dtype=w.dtype,
                default_initializer=nn.initializer.Assign(w),
            )
            if i == correlation:
                self.weights_max = param
            else:
                self.weights.append(param)

    def U_tensors(self, nu: int):
        return getattr(self, f"U_matrix_{nu}")

    def forward(self, x: paddle.Tensor, y: paddle.Tensor):
        out = self._main(self.U_tensors(self.correlation), self.weights_max, x, y)
        for i, weight in enumerate(self.weights):
            nu = self.correlation - i - 1
            c_tensor = self._weighting(self.U_tensors(nu), weight, y, nu)
            c_tensor = c_tensor + out
            out = self._features(c_tensor, x, nu)
        return out.reshape([out.shape[0], -1])

    def _main(self, u_matrix, weight, feats, attrs):
        """``be,epf,bfL,o l0..l_{c-1} p -> bf o l0..l_{c-2}``.

        ``L`` is the last angular-momentum axis of ``feats`` and is contracted
        together with the coupling-path axis ``p``.
        """
        labels = _u_labels(u_matrix, self.correlation)
        equation = (
            "be,epf,bf"
            + labels[-2]
            + ","
            + "".join(labels)
            + "->bf"
            + "".join(labels[:-2])
        )
        return einsum(equation, attrs, weight, feats, u_matrix)

    def _weighting(self, u_matrix, weight, attrs, correlation):
        """``be,epf,o l0..l_{c-1} p -> bf o l0..l_{c-1}``."""
        labels = _u_labels(u_matrix, correlation)
        equation = (
            "be,epf," + "".join(labels) + "->bf" + "".join(labels[:-1])
        )
        return einsum(equation, attrs, weight, u_matrix)

    def _features(self, c_tensor, feats, correlation):
        """``bf o l0..l_{c-2} L,bfL -> bf o l0..l_{c-2}``."""
        has_irrep_out = c_tensor.ndim == correlation + 3
        labels = (["o"] if has_irrep_out else []) + list(_L_LABELS[:correlation])
        equation = (
            "bf"
            + "".join(labels)
            + ",bf"
            + labels[-1]
            + "->bf"
            + "".join(labels[:-1])
        )
        return einsum(equation, c_tensor, feats)


class SymmetricContraction(nn.Layer):
    def __init__(
        self,
        irreps_in: Union[str, Irreps],
        irreps_out: Union[str, Irreps],
        correlation: Union[int, dict],
        num_elements: int,
        dtype=None,
    ) -> None:
        super().__init__()

        self.irreps_in = Irreps(irreps_in)
        self.irreps_out = Irreps(irreps_out)

        if not isinstance(correlation, dict):
            correlation = {irrep_out: correlation for irrep_out in self.irreps_out}

        self.contractions = nn.LayerList()
        for irrep_out in self.irreps_out:
            self.contractions.append(
                Contraction(
                    irreps_in=self.irreps_in,
                    irrep_out=Irreps(str(irrep_out.ir)),
                    correlation=correlation[irrep_out],
                    num_elements=num_elements,
                    dtype=dtype,
                )
            )

    def forward(self, x: paddle.Tensor, y: paddle.Tensor):
        outs = [contraction(x, y) for contraction in self.contractions]
        return paddle.concat(outs, axis=-1)
