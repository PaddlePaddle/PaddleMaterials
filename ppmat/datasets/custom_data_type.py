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

import numpy as np


class ConcatData(object):
    """This class is used to concatenate numpy data when grouping batches

    Args:
        data (np.ndarray): Data to be concatenated with other data.
        as_tensor (bool): Convert the concatenated batch to a Paddle tensor.
            Suite metrics such as ``paddle.nn.MSELoss`` require tensors, while
            structural fields keep their numpy layout by default.
    """

    def __init__(self, data: np.ndarray, as_tensor: bool = False) -> None:

        self.data = data
        self.as_tensor = bool(as_tensor)

    @staticmethod
    def batch(data_list):
        as_tensor = getattr(data_list[0], "as_tensor", False)
        data = np.concatenate([item.data for item in data_list], axis=0)
        if as_tensor:
            import paddle

            return paddle.to_tensor(data)
        return data

    def __str__(self):
        return str(self.__dict__)

    def __repr__(self):
        return str(self.__dict__)


class ConcatNumpyWarper(np.ndarray):
    """This class is used to wrap numpy data when grouping batches."""

    def __new__(cls, input_array, *args, **kwargs):
        obj = np.asarray(input_array).view(cls)
        return obj
