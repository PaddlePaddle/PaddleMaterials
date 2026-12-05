# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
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

# This code is ported from https://github.com/learningmatter-mit/liflow
#
# Copyright (c) 2024 Learning Matter @ MIT
# Licensed under the MIT License:
#     https://github.com/learningmatter-mit/liflow/blob/main/LICENSE

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ppmat.predictor.integrator_predictor import IntegratorPredictor


def _structure_from_npz(path: str):
    data = np.load(path)
    return (
        np.asarray(data["atomic_numbers"], dtype=np.int64),
        np.asarray(data["lattice"], dtype=np.float64),
    )


def build_parser():
    parser = argparse.ArgumentParser(description="LiFlow trajectory metrics")
    parser.add_argument("--prediction", type=str, required=True)
    parser.add_argument("--reference", type=str, required=True)
    parser.add_argument("--structure", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    atomic_numbers, lattice = _structure_from_npz(args.structure)
    metrics = IntegratorPredictor.evaluate_trajectory(
        np.load(args.prediction),
        np.load(args.reference),
        atomic_numbers,
        lattice,
    )
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as handle:
        json.dump(metrics, handle, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
