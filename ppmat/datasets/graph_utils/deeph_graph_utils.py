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

"""DeepH-specific Hamiltonian graph features.

Generic periodic neighbor discovery is delegated to PaddleMaterials graph
converters. This module only adapts those edges to DeepH's Hamiltonian layout
without loading files, selecting labels, or computing model features.
"""

from types import SimpleNamespace

import numpy as np


def periodic_image_ranges(frac_coords, lattice, radius):
    """Return periodic translations that can intersect a radius neighborhood."""
    reciprocal_lattice = np.linalg.inv(lattice).T * 2 * np.pi
    reciprocal_lengths = np.linalg.norm(reciprocal_lattice, axis=1)
    max_images = np.ceil((radius + 0.15) * reciprocal_lengths / (2 * np.pi))
    minimum = np.floor(np.min(frac_coords, axis=0)) - max_images
    maximum = np.ceil(np.max(frac_coords, axis=0)) + max_images
    return [
        np.arange(start, stop, dtype=np.int64) for start, stop in zip(minimum, maximum)
    ]


def _build_edges_from_converter_graph(converter_graph, default_dtype):
    edge_idx = np.asarray(converter_graph.edges, dtype=np.int64).T
    cart_coords = np.asarray(
        converter_graph.node_feat["cart_coords"],
        dtype=default_dtype,
    )
    lattice = np.asarray(
        converter_graph.node_feat["lattice"],
        dtype=default_dtype,
    ).reshape(3, 3)
    pbc_offset = np.asarray(
        converter_graph.edge_feat["pbc_offset"],
        dtype=default_dtype,
    )
    edge_dist = np.asarray(
        converter_graph.edge_feat["bond_dist"],
        dtype=default_dtype,
    ).reshape(-1, 1)
    src, dst = edge_idx
    dst_cart_periodic = cart_coords[dst] + pbc_offset @ lattice
    edge_fea = np.concatenate(
        [
            edge_dist,
            cart_coords[src],
            dst_cart_periodic,
            cart_coords[dst],
        ],
        axis=-1,
    ).astype(default_dtype)
    onsite_src = np.arange(cart_coords.shape[0], dtype=np.int64)
    onsite_edge_idx = np.stack([onsite_src, onsite_src])
    onsite_edge_fea = np.concatenate(
        [
            np.zeros((cart_coords.shape[0], 1), dtype=default_dtype),
            cart_coords,
            cart_coords,
            cart_coords,
        ],
        axis=-1,
    )
    edge_idx = np.concatenate([edge_idx, onsite_edge_idx], axis=1)
    edge_fea = np.concatenate([edge_fea, onsite_edge_fea], axis=0)
    src, dst = edge_idx

    num_atom = cart_coords.shape[0]
    atom_idx_connect, edge_idx_connect = [], []
    for atom_idx in range(num_atom):
        outgoing_edge_idx = np.where(src == atom_idx)[0]
        edge_idx_connect.append(outgoing_edge_idx)
        atom_idx_connect.append(dst[outgoing_edge_idx])
    return edge_idx, edge_fea, atom_idx_connect, edge_idx_connect


def _build_edges_from_rotation_keys(
    cart_coords,
    lattice,
    local_rotation_dict,
    default_dtype,
):
    edge_keys = list(local_rotation_dict)
    if not edge_keys:
        raise ValueError("DeepH local-coordinate file does not contain any edges.")

    edge_idx = np.asarray([[key[3], key[4]] for key in edge_keys], dtype=np.int64).T
    lattice_shifts = np.asarray([key[:3] for key in edge_keys], dtype=default_dtype)
    src, dst = edge_idx
    dst_cart_periodic = cart_coords[dst] + lattice_shifts @ lattice
    edge_dist = np.linalg.norm(
        dst_cart_periodic - cart_coords[src], axis=1, keepdims=True
    )
    edge_fea = np.concatenate(
        [
            edge_dist,
            cart_coords[src],
            dst_cart_periodic,
            cart_coords[dst],
        ],
        axis=-1,
    ).astype(default_dtype)

    atom_idx_connect = []
    edge_idx_connect = []
    for atom_idx in range(cart_coords.shape[0]):
        outgoing_edge_idx = np.where(src == atom_idx)[0]
        if outgoing_edge_idx.size == 0:
            raise ValueError(f"Atom {atom_idx} has no overlap-derived DeepH edges.")
        edge_idx_connect.append(outgoing_edge_idx)
        atom_idx_connect.append(dst[outgoing_edge_idx])

    local_rotation = np.stack(
        [local_rotation_dict[key] for key in edge_keys], axis=0
    ).astype(default_dtype)
    return (
        edge_idx,
        edge_fea,
        atom_idx_connect,
        edge_idx_connect,
        local_rotation,
    )


def build_deeph_graph(
    cart_coords,
    numbers,
    lattice,
    default_dtype,
    local_rotation_dict,
    create_from_DFT=False,
    converter_graph=None,
):
    """Adapt existing periodic edges to the Hamiltonian edge/frame convention."""
    cart_coords = np.asarray(cart_coords, dtype=default_dtype)
    numbers = np.asarray(numbers, dtype=np.int64)
    lattice = np.asarray(lattice, dtype=default_dtype)
    if create_from_DFT:
        edge_idx, edge_fea, atoms, edges, rotations = _build_edges_from_rotation_keys(
            cart_coords, lattice, local_rotation_dict, default_dtype
        )
    else:
        if converter_graph is None:
            raise ValueError("Radius graphs require the common neighbor converter.")
        edge_idx, edge_fea, atoms, edges = _build_edges_from_converter_graph(
            converter_graph, default_dtype
        )
        shifts = np.rint(
            (edge_fea[:, 4:7] - edge_fea[:, 7:10]) @ np.linalg.inv(lattice)
        ).astype(int)
        keys = [
            (*shift, int(atom_i), int(atom_j))
            for shift, (atom_i, atom_j) in zip(shifts, edge_idx.T)
        ]
        missing = set(keys) - set(local_rotation_dict)
        if missing:
            raise ValueError("Graph contains edges without local rotation matrices.")
        rotations = np.stack([local_rotation_dict[key] for key in keys]).astype(
            default_dtype
        )
    return SimpleNamespace(
        x=numbers,
        edge_index=edge_idx,
        edge_attr=edge_fea,
        local_rotations=rotations,
        connected_atoms=atoms,
        connected_edges=edges,
    )
