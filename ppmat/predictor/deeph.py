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


from __future__ import annotations

import os
import os.path as osp

import numpy as np

from ppmat.datasets.collate_fn import DeepHCollator
from ppmat.datasets.hamiltonian_dataset import HamiltonianDataset
from ppmat.predictor.base import BasePredictor


class DeepHPredictor(BasePredictor):
    """Run the shared dataset pipeline and export Hamiltonian matrix blocks."""

    def modify_model_config(self, interface_type, model_config):
        if interface_type == "deeph_dft":
            return model_config
        return super().modify_model_config(interface_type, model_config)

    def predict_hamiltonian(
        self,
        processed_dir,
        output_path,
        orbital,
        species,
        num_l,
        build_graph_cfg,
        build_structure_cfg=None,
    ):
        """Predict one structure without loading Hamiltonian labels."""
        output_path = osp.abspath(output_path)
        dataset = HamiltonianDataset(
            path=processed_dir,
            build_graph_cfg=build_graph_cfg,
            build_structure_cfg=build_structure_cfg,
            species=species,
            num_l=num_l,
            orbital=orbital,
            include_hamiltonian=False,
            cache_path=osp.join(osp.dirname(output_path), "graph_cache"),
        )
        if len(dataset) != 1:
            raise ValueError("Hamiltonian export expects a single processed structure.")
        batch = DeepHCollator()([dataset[0]])
        prediction = self._run_model(batch)[self.model.target_name]
        blocks = dataset.restore_hamiltonian(prediction, batch, orbital)
        os.makedirs(osp.dirname(output_path), exist_ok=True)
        np.savez(output_path, **blocks)
        return output_path
