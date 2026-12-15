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

"""Convert an official MACE checkpoint (PyTorch) to PaddlePaddle `.pdparams`.

The Paddle model keeps the MACE parameter and buffer names, so every tensor the
model uses is copied one to one. The official checkpoint also stores constant
entries that the Paddle model derives from the configuration, such as
`interactions.<i>.avg_num_neighbors` or the cutoff radius; those are ignored and
reported. The model is built from the given configuration and the result is
loaded back into it, so the saved file is known to match exactly.

PyTorch and MACE are needed for this step only; training and prediction run on
PaddlePaddle alone.
"""

import argparse
import os

import paddle
from omegaconf import OmegaConf

from ppmat.models import build_model


def convert(config_path, input_path, output_path, dtype="float32"):
    # `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD` is only a safety knob for the deprecated
    # default of `torch.load`; `weights_only=False` is passed explicitly below.
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    import torch

    config = OmegaConf.to_container(OmegaConf.load(config_path), resolve=True)
    model = build_model(config["Model"])
    model_keys = list(model.state_dict())

    module = torch.load(input_path, map_location="cpu", weights_only=False)
    official = module.state_dict() if hasattr(module, "state_dict") else module
    if not isinstance(official, dict):
        raise TypeError(f"Cannot read a state dict from {input_path}")

    converted = {}
    for name, value in official.items():
        if name not in model_keys:
            continue
        tensor = value.detach().cpu()
        if tensor.is_floating_point():
            tensor = tensor.to(getattr(torch, dtype))
        converted[name] = paddle.to_tensor(tensor.numpy())

    missing = [name for name in model_keys if name not in converted]
    if missing:
        raise RuntimeError(f"The official checkpoint has no value for: {missing}")

    model.set_state_dict(converted)
    paddle.save(model.state_dict(), output_path)
    ignored = [name for name in official if name not in converted]
    print(f"Converted {len(converted)} tensors -> {output_path}")
    print(f"Ignored {len(ignored)} tensors the model derives from the config:")
    for name in ignored:
        print(f"  {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Convert an official MACE (PyTorch) checkpoint to .pdparams"
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Model configuration, e.g. the fine-tuning yaml of the same size",
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Official checkpoint, e.g. 2023-12-03-mace-128-L1_epoch-199.model",
    )
    parser.add_argument(
        "--output", required=True, help="Output path, e.g. mace_mp0_medium.pdparams"
    )
    parser.add_argument(
        "--dtype",
        default="float32",
        choices=["float32", "float64"],
        help="Parameter dtype used by the Paddle model. Defaults to float32.",
    )
    args = parser.parse_args()
    convert(args.config, args.input, args.output, args.dtype)
