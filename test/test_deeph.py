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

import json
import os
import tempfile
import unittest
from unittest import mock

import numpy as np
import paddle
from ase import Atoms
from omegaconf import OmegaConf

from ppmat.datasets.collate_fn import DeepHCollator
from ppmat.datasets.geometric_data_type.data import Data
from ppmat.datasets.hamiltonian_dataset import HamiltonianDataset
from ppmat.models.common.graph_converter import DeepHGraphConverter
from ppmat.models.deeph import DeepHHamiltonian
from ppmat.models.deeph.lcmp import build_lcmp_subgraph
from ppmat.predictor.hamiltonian_predictor import HamiltonianPredictor
from ppmat.utils.hamiltonian import build_orbital_mapping
from ppmat.utils.hamiltonian import encode_hamiltonian
from ppmat.utils.hamiltonian import read_blocks
from ppmat.utils.hamiltonian import restore_hamiltonian
from ppmat.utils.hamiltonian import write_blocks


class TestDeepH(unittest.TestCase):
    def test_lcmp_real_harmonics_follow_deeph_axis_convention(self):
        edges = np.asarray([[0, 1, 2], [0, 1, 2]], dtype=np.int64)
        features = np.zeros((3, 10), dtype=np.float32)
        features[:, 1:4] = np.eye(3)
        result = build_lcmp_subgraph(
            edges,
            features,
            np.tile(np.eye(3), (3, 1, 1)),
            [[0], [1], [2]],
            [[0], [1], [2]],
            2,
        )
        c0 = np.sqrt(1 / (4 * np.pi))
        c1 = np.sqrt(3 / (4 * np.pi))
        expected = np.asarray([[c0, 0, c1, 0], [c0, 0, 0, -c1], [c0, -c1, 0, 0]])
        np.testing.assert_allclose(
            result["subgraph_edge_ang"], np.repeat(expected, 2, axis=0), atol=1e-6
        )

    def test_deeph_config_can_be_loaded(self):
        config_path = os.path.join(
            "electronic_structure",
            "configs",
            "deeph",
            "deeph_graphene.yaml",
        )
        config = OmegaConf.to_container(OmegaConf.load(config_path), resolve=True)

        self.assertEqual(config["Model"]["__class_name__"], "DeepHHamiltonian")
        self.assertEqual(
            config["Dataset"]["train"]["dataset"]["__class_name__"],
            "HamiltonianDataset",
        )
        init_params = config["Dataset"]["train"]["dataset"]["__init_params__"]
        self.assertNotIn("DeepH", config)
        self.assertNotIn("config", init_params)
        self.assertEqual(
            init_params["hamiltonian_cfg"], {"basis_counts": {6: 13}, "orbital": None}
        )
        self.assertEqual(
            config["Predict"]["graph_converter"], init_params["build_graph_cfg"]
        )
        self.assertNotIn("species", init_params)
        self.assertEqual(
            init_params["build_graph_cfg"]["__init_params__"]["num_l"],
            config["Model"]["__init_params__"]["num_l"],
        )
        self.assertEqual(init_params["split_file"], "graphene_split.json")
        for split in ("train", "val", "test"):
            self.assertEqual(
                config["Dataset"][split]["dataset"]["__init_params__"]["split"], split
            )

    def test_deeph_forward(self):
        paddle.seed(42)
        model = DeepHHamiltonian(
            num_species=1,
            in_atom_fea_len=16,
            in_edge_fea_len=32,
            num_orbital=9,
            num_l=3,
            gauss_stop=6.0,
            if_exp=True,
            normalization="LayerNorm",
            target_name="label",
        )

        num_nodes = 3
        num_edges = 4
        num_sub_edges = 8
        batch = {
            "x": paddle.zeros([num_nodes], dtype="int64"),
            "edge_index": paddle.to_tensor([[0, 1, 1, 2], [1, 0, 2, 1]], dtype="int64"),
            "edge_attr": paddle.ones([num_edges, 1], dtype="float32"),
            "batch": paddle.zeros([num_nodes], dtype="int64"),
            "sub_atom_idx": paddle.to_tensor(
                [
                    [0, 1],
                    [1, 0],
                    [1, 2],
                    [2, 1],
                    [0, 1],
                    [1, 0],
                    [1, 2],
                    [2, 1],
                ],
                dtype="int64",
            ),
            "sub_edge_idx": paddle.to_tensor([0, 1, 2, 3, 0, 1, 2, 3], dtype="int64"),
            "sub_edge_ang": paddle.zeros([num_sub_edges, 9], dtype="float32"),
            "sub_index": paddle.to_tensor([0, 1, 2, 3, 4, 5, 6, 7], dtype="int64"),
            "label": paddle.zeros([num_edges, 9], dtype="float32"),
            "mask": paddle.ones([num_edges, 9], dtype="bool"),
        }

        output = model(batch)

        self.assertIn("loss", output["loss_dict"])
        self.assertIn("label", output["pred_dict"])
        self.assertEqual(list(output["pred_dict"]["label"].shape), [num_edges, 9])
        model.eval()
        label_free = {
            key: value for key, value in batch.items() if key not in {"label", "mask"}
        }
        np.testing.assert_allclose(
            model(label_free, return_loss=False)["pred_dict"]["label"].numpy(),
            model.predict(label_free)["label"].numpy(),
            rtol=1e-6,
            atol=1e-6,
        )
        reference = model.predict(label_free)["label"].numpy()
        model.species = [6]
        label_free["structure_atomic_numbers"] = paddle.full(
            [num_nodes], 6, dtype="int64"
        )
        np.testing.assert_array_equal(
            model.predict(label_free)["label"].numpy(), reference
        )
        label_free["structure_atomic_numbers"][0] = 8
        with self.assertRaisesRegex(ValueError, "species missing"):
            model.predict(label_free)

    def test_deeph_data_batches_through_paddle_loader(self):
        def sample(num_nodes, edge_index, sub_atom_idx, sub_edge_idx, sub_index):
            num_edges = edge_index.shape[1]
            return Data(
                num_nodes=num_nodes,
                x=np.zeros([num_nodes], dtype=np.int64),
                edge_index=edge_index,
                edge_attr=np.ones([num_edges, 1], dtype=np.float32),
                label=np.zeros([num_edges, 9], dtype=np.float32),
                mask=np.ones([num_edges, 9], dtype=bool),
                sub_atom_idx=sub_atom_idx,
                sub_edge_idx=sub_edge_idx,
                sub_edge_ang=np.zeros([len(sub_edge_idx), 9], dtype=np.float32),
                sub_index=sub_index,
            )

        first = sample(
            2,
            np.asarray([[0, 1], [1, 0]], dtype=np.int64),
            np.asarray([[0, 1], [1, 0]], dtype=np.int64),
            np.asarray([0, 1], dtype=np.int64),
            np.asarray([0, 1], dtype=np.int64),
        )
        second = sample(
            3,
            np.asarray([[0, 1, 2], [1, 2, 0]], dtype=np.int64),
            np.asarray([[0, 1], [1, 2], [2, 0]], dtype=np.int64),
            np.asarray([0, 1, 2], dtype=np.int64),
            np.asarray([0, 2, 5], dtype=np.int64),
        )

        # Exercise the actual Paddle reader, which cannot transport an opaque
        # geometric Batch even though calling the collator directly succeeds.
        loader = paddle.io.DataLoader(
            [first, second],
            batch_size=2,
            collate_fn=DeepHCollator(),
            num_workers=0,
            use_shared_memory=False,
        )
        batches = list(loader)
        self.assertEqual(len(batches), 1)
        collated = batches[0]
        self.assertIsInstance(collated, dict)

        self.assertEqual(collated["batch"].tolist(), [0, 0, 1, 1, 1])
        self.assertEqual(
            collated["edge_index"].tolist(), [[0, 1, 2, 3, 4], [1, 0, 3, 4, 2]]
        )
        self.assertEqual(
            collated["sub_atom_idx"].tolist(),
            [[0, 1], [1, 0], [2, 3], [3, 4], [4, 2]],
        )
        self.assertEqual(collated["sub_edge_idx"].tolist(), [0, 1, 2, 3, 4])
        self.assertEqual(collated["sub_index"].tolist(), [0, 1, 4, 6, 9])
        self.assertIs(type(first), Data)
        self.assertEqual(second["sub_index"].tolist(), [0, 2, 5])
        np.testing.assert_array_equal(
            DeepHCollator()([first, second])["sub_index"],
            collated["sub_index"].numpy(),
        )

        model = DeepHHamiltonian(
            num_species=1,
            in_atom_fea_len=16,
            in_edge_fea_len=32,
            num_orbital=9,
            num_l=3,
        )
        output = model(collated)
        self.assertEqual(output["pred_dict"]["label"].shape, [5, 9])
        output["loss_dict"]["loss"].backward()
        self.assertIsNotNone(model.embed.weight.grad)

    def test_deeph_prediction_can_export_hamiltonian_npz(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with open(os.path.join(tmpdir, "orbital_types.dat"), "w") as f:
                f.write("0 1\n")
                f.write("0 1\n")

            batch = {
                "edge_index": np.asarray([[0], [1]], dtype=np.int64),
                "edge_attr": np.asarray(
                    [[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0]],
                    dtype=np.float32,
                ),
                "structure_lattice": np.eye(3, dtype=np.float32).reshape(1, 3, 3),
                "structure_atomic_numbers": np.asarray([6, 6], dtype=np.int64),
                "structure_folder": tmpdir,
                "orbital_counts": np.asarray([4, 4], dtype=np.int64),
            }
            pred = np.asarray([[0.25]], dtype=np.float32)
            orbital = [{"6 6": [0, 1]}]
            hamiltonian = restore_hamiltonian(
                pred,
                batch["structure_atomic_numbers"],
                batch["edge_index"].T,
                np.zeros((1, 3), dtype=int),
                batch["orbital_counts"],
                orbital,
            )

            self.assertEqual(list(hamiltonian.keys()), [(0, 0, 0, 0, 1)])
            self.assertEqual(hamiltonian[(0, 0, 0, 0, 1)].shape, (4, 4))
            self.assertAlmostEqual(
                float(hamiltonian[(0, 0, 0, 0, 1)][0, 1]),
                0.25,
                places=6,
            )

            output_path = os.path.join(tmpdir, "rh_pred.npz")
            write_blocks(output_path, hamiltonian)
            loaded = np.load(output_path)
            self.assertIn("[0, 0, 0, 1, 2]", loaded.files)
            self.assertAlmostEqual(
                float(loaded["[0, 0, 0, 1, 2]"][0, 1]),
                0.25,
                places=6,
            )

    def test_deeph_graph_converter_accepts_ase_atoms(self):
        atoms = Atoms(
            symbols=["C", "C"],
            positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            cell=np.eye(3) * 4.0,
            pbc=True,
        )
        converter = DeepHGraphConverter(radius=2.0)
        images = converter(atoms, only_periodic_images=True)
        self.assertEqual(images.shape[1], 3)
        for item in converter([atoms, atoms], only_periodic_images=True):
            np.testing.assert_array_equal(item, images)

    def test_hamiltonian_roundtrip_with_periodic_mixed_bases(self):
        numbers, counts = np.array([1, 6, 1]), np.array([1, 2, 1])
        pairs = np.array([[0, 1], [1, 0], [2, 2]])
        shifts = np.array([[1, -1, 0], [-1, 1, 0], [0, 0, 0]])
        blocks = {
            (1, -1, 0, 0, 1): np.array([[1.0, 2.0]]),
            (-1, 1, 0, 1, 0): np.array([[3.0], [4.0]]),
            (0, 0, 0, 2, 2): np.array([[5.0]]),
        }
        orbital = build_orbital_mapping({1: 1, 6: 2})
        encoded = encode_hamiltonian(blocks, numbers, pairs, shifts, orbital)
        restored = restore_hamiltonian(
            encoded["label"], numbers, pairs, shifts, counts, orbital
        )
        self.assertEqual(encoded["mask"].sum(), 5)
        for key in blocks:
            np.testing.assert_array_equal(restored[key], blocks[key])
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "rh.npz")
            write_blocks(path, restored)
            for key, value in read_blocks(path).items():
                np.testing.assert_array_equal(value, blocks[key])

    def test_deeph_graph_converter_returns_periodic_image_ranges(self):
        atoms = Atoms(
            symbols=["C"],
            positions=[[0.0, 0.0, 0.0]],
            cell=np.eye(3) * 2.0,
            pbc=True,
        )
        converter = DeepHGraphConverter(
            radius=2.1,
            max_num_nbr=0,
            default_dtype=np.float32,
        )

        images = converter(atoms, None, only_periodic_images=True)

        self.assertIn((0, 0, 0), images)
        self.assertIn((1, 0, 0), images)
        self.assertIn((-1, 0, 0), images)

    def test_deeph_graph_converter_builds_topology_without_file_io(self):
        atoms = Atoms(
            symbols=["C", "C"],
            positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            cell=np.eye(3) * 4.0,
            pbc=True,
        )
        rotations = {
            (0, 0, 0, 0, 1): np.eye(3, dtype=np.float32),
            (0, 0, 0, 1, 0): np.eye(3, dtype=np.float32),
        }
        converter = DeepHGraphConverter(radius=6.0, create_from_DFT=True)
        with mock.patch(
            "numpy.load", side_effect=AssertionError("Graph must not read files")
        ):
            graph = converter(atoms, rotations)
        self.assertEqual(graph.edges.T.tolist(), [[0, 1], [1, 0]])
        np.testing.assert_array_equal(
            graph.edge_feat["local_rotations"], list(rotations.values())
        )
        self.assertFalse(hasattr(graph, "label"))
        self.assertFalse(hasattr(graph, "subgraph_dict"))
        graphs = converter([atoms, atoms], [rotations, rotations])
        self.assertEqual([item.num_edges for item in graphs], [2, 2])

    def test_deeph_dataset_builds_and_reuses_cache(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            sample_dir = os.path.join(tmpdir, "raw", "sample")
            os.makedirs(sample_dir)
            raw_lattice = np.asarray(
                [[4.0, 0.2, 0.0], [0.0, 5.0, 0.3], [0.0, 0.0, 6.0]]
            )
            raw_positions = np.asarray([[0.0, 1.0], [0.0, 0.2], [0.0, 0.3]])
            np.savetxt(os.path.join(sample_dir, "lat.dat"), raw_lattice)
            np.savetxt(
                os.path.join(sample_dir, "site_positions.dat"),
                raw_positions,
            )
            np.savetxt(os.path.join(sample_dir, "element.dat"), [6, 6], fmt="%d")
            with open(os.path.join(sample_dir, "orbital_types.dat"), "w") as file:
                file.write("0\n0\n")
            rotations = {
                "[0, 0, 0, 1, 2]": np.eye(3, dtype=np.float32),
                "[0, 0, 0, 2, 1]": np.eye(3, dtype=np.float32),
            }
            np.savez(os.path.join(sample_dir, "rc.npz"), **rotations)
            np.savez(
                os.path.join(sample_dir, "rh.npz"),
                **{
                    key: np.asarray([[index]], dtype=np.float32)
                    for index, key in enumerate(rotations, start=1)
                },
            )
            config = {
                "path": os.path.join(tmpdir, "raw"),
                "cache_path": os.path.join(tmpdir, "cache"),
                "build_structure_cfg": {
                    "format": "ase_atoms",
                    "primitive": False,
                    "niggli": False,
                    "canocial": False,
                    "num_cpus": 1,
                },
                "hamiltonian_cfg": {},
                "build_graph_cfg": {
                    "__class_name__": "DeepHGraphConverter",
                    "__init_params__": {
                        "radius": 6.0,
                        "num_l": 2,
                        "max_num_nbr": 0,
                        "default_dtype": "float32",
                        "create_from_DFT": True,
                    },
                },
            }

            dataset = HamiltonianDataset(**config)
            with mock.patch(
                "ppmat.datasets.hamiltonian_dataset.BuildStructure"
            ) as builder:
                cached_dataset = HamiltonianDataset(**config)
                builder.assert_not_called()

            self.assertEqual(len(dataset), 1)
            self.assertEqual(
                DeepHCollator._graph_to_data(dataset[0])["label"].shape, (2, 1)
            )
            retargeted = HamiltonianDataset(
                **{**config, "hamiltonian_cfg": {"orbital": [{"6 6": [0, 0]}]}}
            )
            np.testing.assert_array_equal(
                DeepHCollator._graph_to_data(retargeted[0])["label"],
                DeepHCollator._graph_to_data(dataset[0])["label"],
            )
            np.testing.assert_allclose(
                DeepHCollator._graph_to_data(dataset[0])["structure_lattice"],
                raw_lattice.T[None],
            )
            np.testing.assert_allclose(
                DeepHCollator._graph_to_data(dataset[0])["pos"], raw_positions.T
            )
            self.assertEqual(len(cached_dataset), 1)
            split_file = os.path.join(tmpdir, "split.json")
            with open(split_file, "w") as file:
                json.dump({"train": ["sample"], "val": [], "test": []}, file)
            split_dataset = HamiltonianDataset(
                **config, split="train", split_file=split_file
            )
            self.assertEqual(len(split_dataset), 1)
            self.assertEqual(
                len(HamiltonianDataset(**config, split="test", split_file=split_file)),
                0,
            )
            with open(split_file, "w") as file:
                json.dump({"train": ["sample"], "val": [], "test": []}, file)
            relative = HamiltonianDataset(
                **config, split="train", split_file="split.json"
            )
            self.assertEqual(len(relative), 1)
            downloaded_root = os.path.join(tmpdir, "downloaded", "graphene")
            os.makedirs(downloaded_root)
            os.symlink(config["path"], os.path.join(downloaded_root, "processed"))
            with open(os.path.join(downloaded_root, "split.json"), "w") as file:
                json.dump({"train": ["sample"], "val": [], "test": []}, file)
            with mock.patch(
                "ppmat.datasets.hamiltonian_dataset.download.get_datasets_path_from_url",
                return_value=os.path.join(tmpdir, "downloaded", "graphene_split"),
            ) as downloader:
                downloaded = HamiltonianDataset(
                    **{**config, "path": os.path.join(tmpdir, "missing", "processed")},
                    split="train",
                    split_file="split.json",
                )
                downloader.assert_called_once_with(
                    HamiltonianDataset.url, HamiltonianDataset.md5
                )
            self.assertEqual(len(downloaded), 1)
            self.assertEqual(
                downloaded.path, os.path.join(downloaded_root, "processed")
            )
            np.testing.assert_array_equal(
                DeepHCollator._graph_to_data(downloaded[0])["label"],
                DeepHCollator._graph_to_data(dataset[0])["label"],
            )
            with mock.patch.object(
                HamiltonianDataset,
                "read_property_data",
                side_effect=AssertionError("Inference must not read labels"),
            ):
                label_free = HamiltonianDataset(
                    **{**config, "cache_path": os.path.join(tmpdir, "inference_cache")},
                    include_hamiltonian=False,
                )[0]
            label_free = DeepHCollator._graph_to_data(label_free)
            self.assertNotIn("label", label_free)
            self.assertNotIn("mask", label_free)
            np.testing.assert_array_equal(
                label_free["x"], DeepHCollator._graph_to_data(dataset[0])["x"]
            )
            config["build_graph_cfg"]["__init_params__"]["num_l"] = 3
            # Inference may rebuild graphs while leaving old label caches intact.
            HamiltonianDataset(**config, include_hamiltonian=False)
            with mock.patch.object(
                HamiltonianDataset,
                "read_property_data",
                autospec=True,
                side_effect=HamiltonianDataset.read_property_data,
            ) as property_reader:
                rebuilt_dataset = HamiltonianDataset(**config)
                property_reader.assert_called_once()
            self.assertEqual(
                DeepHCollator._graph_to_data(rebuilt_dataset[0])["sub_edge_ang"].shape[
                    -1
                ],
                9,
            )
            original_edges = DeepHCollator._graph_to_data(rebuilt_dataset[0])[
                "edge_attr"
            ].copy()
            # Raw-data edits explicitly rebuild the cache, as in other datasets.
            positions_path = os.path.join(sample_dir, "site_positions.dat")
            stat = os.stat(positions_path)
            moved_positions = raw_positions.copy()
            moved_positions[0, 1] = 1.5
            np.savetxt(positions_path, moved_positions)
            os.utime(positions_path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
            moved = HamiltonianDataset(**config, overwrite=True)
            np.testing.assert_allclose(
                DeepHCollator._graph_to_data(moved[0])["pos"], moved_positions.T
            )
            self.assertFalse(
                np.array_equal(
                    DeepHCollator._graph_to_data(moved[0])["edge_attr"], original_edges
                )
            )
            old_angles = DeepHCollator._graph_to_data(moved[0])["sub_edge_ang"].copy()
            rotation = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.float32)
            np.savez(
                os.path.join(sample_dir, "rc.npz"),
                **{key: rotation for key in rotations},
            )
            rotated = HamiltonianDataset(**config, overwrite=True)
            self.assertFalse(
                np.array_equal(
                    DeepHCollator._graph_to_data(rotated[0])["sub_edge_ang"], old_angles
                )
            )
            labels_path = os.path.join(sample_dir, "rh.npz")
            np.savez(
                labels_path,
                **{
                    key: np.array([[index + 10]], dtype=np.float32)
                    for index, key in enumerate(rotations, start=1)
                },
            )
            relabeled = HamiltonianDataset(**config, overwrite=True)
            np.testing.assert_array_equal(
                DeepHCollator._graph_to_data(relabeled[0])["label"],
                np.array([[11], [12]], dtype=np.float32),
            )
            config["build_structure_cfg"]["niggli"] = True
            with self.assertRaisesRegex(ValueError, "preserve the original"):
                HamiltonianDataset(**config)

    def test_deeph_predictor_accepts_dft_interface(self):
        predictor = HamiltonianPredictor()
        model_config = {"__class_name__": "DeepHHamiltonian"}

        self.assertIs(
            predictor.modify_model_config("openmx", model_config), model_config
        )


if __name__ == "__main__":
    unittest.main()
