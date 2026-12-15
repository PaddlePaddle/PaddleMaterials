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

"""Stress label convention for HIENet.

The HIENet contract forward returns stress in Voigt layout ``[B, 6]``
(``[xx, yy, zz, xy, yz, xz]``) while the dataset label keeps the raw 3x3
stress tensor. :func:`stress_to_voigt` is the single label transform (negate +
Voigt reorder); the model loss and :class:`HIENetStressVoigtMetric` both
apply it. :class:`HIENetStressVoigtMetric` is an ``IgnoreNanMetricWrapper``
around ``paddle.nn.L1Loss`` that only casts and converts the label; the NaN
masking and the MAE are the wrapper's.
"""

import paddle

from ppmat.metrics import IgnoreNanMetricWrapper

STRESS_VOIGT_3X3 = ((0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2))


def stress_to_voigt(label):
    """Map a raw ``[B, 3, 3]`` stress label to the negated ``[B, 6]`` Voigt
    layout; a ``[B, 6]`` label is returned unchanged.

    Args:
        label (Tensor): raw 3x3 stress tensor ``[B, 3, 3]`` or an already
            converted ``[B, 6]`` label.

    Returns:
        Tensor: stress in Voigt layout, shape [B, 6].
    """
    if label.ndim == 3 and label.shape[-1] == 3:
        return -paddle.stack([label[:, i, j] for (i, j) in STRESS_VOIGT_3X3], axis=1)
    return label


class HIENetStressVoigtMetric(IgnoreNanMetricWrapper):
    """MAE between Voigt [B, 6] stress predictions and raw 3x3 labels."""

    def __init__(self):
        super().__init__(__class_name__="paddle.nn.L1Loss", __init_params__={})

    def __call__(self, pred, label):
        """NaN-masked L1 between ``pred`` and the converted ``label``.

        Args:
            pred (Tensor): stress in Voigt layout, shape [B, 6].
            label (Tensor): raw 3x3 stress tensor, shape [B, 3, 3] (an
                already Voigt [B, 6] label passes through unchanged).

        Returns:
            Tensor: scalar MAE, or NaN when every label entry is NaN.
        """
        if not isinstance(pred, paddle.Tensor):
            pred = paddle.to_tensor(pred)
        if not isinstance(label, paddle.Tensor):
            label = paddle.to_tensor(label)
        return super().__call__(pred, stress_to_voigt(label.cast(pred.dtype)))
