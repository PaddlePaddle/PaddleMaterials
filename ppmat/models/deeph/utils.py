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

"""Adapt an already constructed LCMP graph to DeepH's tensor input layout."""

import numpy as np

from ppmat.datasets.geometric_data_type.data import Data


def graph_to_data(graph):
    """Share single-structure model input assembly between training and predict."""
    nodes, edges = graph.node_feat, graph.edge_feat
    return Data(
        num_nodes=graph.num_nodes,
        x=nodes["atom_types"],
        edge_index=graph.edges.T,
        edge_attr=edges["edge_attr"],
        pbc_offset=edges["pbc_offset"],
        pos=nodes["cart_coords"],
        sub_atom_idx=edges["subgraph_atom_idx"],
        sub_edge_idx=edges["subgraph_edge_idx"],
        sub_edge_ang=edges["subgraph_edge_ang"],
        sub_index=edges["subgraph_index"],
        structure_lattice=np.asarray(nodes["lattice"]).reshape(1, 3, 3),
        structure_frac_coords=nodes["frac_coords"],
        structure_atomic_numbers=nodes["atom_types"],
    )
