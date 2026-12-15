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

"""Predict periodic Hamiltonian blocks from a CIF or processed DFT directory."""

import argparse
from pathlib import Path

from ppmat.predictor import HamiltonianPredictor
from ppmat.utils.hamiltonian import write_blocks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--model_name")
    source.add_argument("--config_path")
    parser.add_argument("--checkpoint_path")
    parser.add_argument("--weights_name")
    parser.add_argument("--device", default="gpu:0")
    parser.add_argument("--input_path", required=True)
    parser.add_argument("--input_format", choices=["cif", "processed"], required=True)
    parser.add_argument(
        "--orbital_counts",
        help="Per-site basis sizes for CIF input, separated by commas.",
    )
    parser.add_argument("--output_path", default="rh_pred.npz")
    args = parser.parse_args()
    predictor = HamiltonianPredictor(
        model_name=args.model_name,
        config_path=args.config_path,
        checkpoint_path=args.checkpoint_path,
        weights_name=args.weights_name,
        device=args.device,
    )
    if args.input_format == "processed":
        predictor.predict_hamiltonian(args.input_path, args.output_path)
    else:
        if args.orbital_counts is None:
            parser.error(
                "CIF files lack local basis metadata; supply --orbital_counts."
            )
        blocks = predictor.from_cif_file(
            args.input_path, list(map(int, args.orbital_counts.split(",")))
        )
        Path(args.output_path).parent.mkdir(parents=True, exist_ok=True)
        write_blocks(args.output_path, blocks)


if __name__ == "__main__":
    main()
