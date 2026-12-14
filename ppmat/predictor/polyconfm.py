# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Sample a trained Paddle PolyConFM checkpoint on a numeric polymer record."""

import argparse
from pathlib import Path

import paddle

from ppmat.sampler import PolymerSampler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--num-atoms", type=int, help="Requested graph size for design")
    parser.add_argument(
        "--geometry", type=Path, help="Conformation sampling NPZ for this same polymer"
    )
    parser.add_argument(
        "--condition",
        nargs="+",
        type=float,
        help="Override design conditions in training order",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        help="Design metadata with active_atoms; export decoded SMILES",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    paddle.seed(args.seed)
    sampler = PolymerSampler(config_path=args.config, checkpoint_path=args.checkpoint)
    sampler.sample_file(
        args.input,
        args.output,
        geometry=args.geometry,
        condition=args.condition,
        num_atoms=args.num_atoms,
        metadata=args.metadata,
        seed=None,
    )


if __name__ == "__main__":
    main()
