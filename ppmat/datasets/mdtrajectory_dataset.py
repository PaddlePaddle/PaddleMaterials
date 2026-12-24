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

from __future__ import annotations

import os
import os.path as osp
import pickle
from pathlib import Path
from typing import Dict
from typing import Optional

import numpy as np
import paddle.distributed as dist
import pandas as pd
from ase import data as ase_data
from paddle.io import Dataset
from tqdm import tqdm

from ppmat.datasets.build_trajectory import BuildTrajectory
from ppmat.datasets.custom_data_type import ConcatData
from ppmat.models.common.graph_converter import LiFlowGraphConverter
from ppmat.models.liflow.prior import AdaptiveMaxwellBoltzmannPrior
from ppmat.models.liflow.prior import MaxwellBoltzmannPrior
from ppmat.models.liflow.prior import Prior
from ppmat.models.liflow.prior import UniformScaleNormalPrior
from ppmat.schedulers.scheduling_flow_matching import FlowMatchingScheduler
from ppmat.utils import download
from ppmat.utils import logger
from ppmat.utils.misc import is_equal


class MDTrajectoryDataset(Dataset):
    """Universal molecular dynamics trajectories for crystalline lithium materials.

    **Dataset Overview**
    The default archive is the Universal release used to train LiFlow. It
    contains molecular-dynamics trajectories for 4,186 crystalline lithium
    conductors at 600, 800, 1000 and 1200 K. Each CSV row selects one
    trajectory window ``[t_start, t_end)`` at temperature ``temp``. The dataset
    samples a frame pair ``(start, end)`` with a ``time_delay_steps`` gap, adds
    a temperature-dependent prior to ``start`` and trains the propagator to
    predict ``end - (start + prior)``.

    **Data Format**
    The dataset directory contains ``train.csv``, ``val.csv`` and ``test.csv``
    with the columns ``name``, ``temp``, ``t_start``, ``t_end``, ``prior_Li``,
    ``prior_frame`` and optional ``comp``, ``msd_t_Li`` and ``msd_t_frame``,
    the trajectory files ``positions_<temp>K.npz`` (or one
    ``{name}/{name}.npz`` per sample), and the static lookup tables
    ``atomic_numbers.npy`` and ``lattice.npy``. The ``element_index.npy`` table
    of the reference release is optional and ignored: element encoding is
    driven by the vocabulary passed to the graph converter.

    Each trajectory stores ``name -> float32 [num_frames, num_atoms, 3]``
    positions in Angstrom. ``atomic_numbers.npy`` and ``lattice.npy`` are
    pickled dictionaries keyed by ``name``; a lattice is a ``float32 [3, 3]``
    matrix in Angstrom. ``element_index.npy`` is an ``int64 [max(Z) + 1]``
    table mapping an atomic number to its element-embedding row.

    Trajectories are built once into ``{path}_cache/{split}`` (or
    ``cache_path``) and reused afterwards. Flow times, priors and noise are
    still sampled on every access.

    Args:
        path (str): Dataset directory. When it does not exist the prepared
            archive is downloaded.
        split (str): One of ``"train"``, ``"val"`` or ``"test"``.
        vocab (dict): Element vocabulary. Its ``atom.atomic_number_to_id``
            mapping is used to encode atomic numbers for the graph converter.
        time_delay_steps (int): Frame gap between ``start`` and ``end``.
        cutoff (float): Neighbour-list cutoff in Angstrom.
        periodic (bool): Whether to use periodic boundary conditions.
        neighbor_list_both_ends (bool): Build neighbours from both frames.
        seed (int): Seed for the deterministic validation draw.
        num_validation_times (int): Flow times evaluated per validation sample.
        prior (Optional[Prior]): Optional prior override.
        build_trajectory_cfg (Optional[Dict]): Configuration for
            :class:`BuildTrajectory`.
        cache_path (Optional[str]): Directory used for the trajectory cache.
        overwrite (bool): Rebuild the cache when it already exists.
        url (Optional[str]): Optional override of the archive URL.
        md5 (Optional[str]): Optional checksum for a custom archive.
    """

    name = "LiMDTrajectory"
    url = (
        "https://paddle-org.bj.bcebos.com/paddlematerials/datasets/"
        "MDTrajectory/LiMDTrajectory.zip"
    )
    # The BCE object does not publish an MD5 checksum.
    md5 = None

    def __init__(
        self,
        path: str,
        split: str = "train",
        *,
        vocab: Optional[dict] = None,
        time_delay_steps: int = 100,
        cutoff: float = 5.0,
        periodic: bool = True,
        neighbor_list_both_ends: bool = False,
        seed: int = 42,
        num_validation_times: int = 11,
        prior: Prior | None = None,
        build_trajectory_cfg: Optional[Dict] = None,
        cache_path: Optional[str] = None,
        overwrite: bool = False,
        url: Optional[str] = None,
        md5: Optional[str] = None,
        **kwargs,
    ):
        super().__init__()

        if not osp.exists(path):
            logger.message("The dataset is not found. Will download it now.")
            if url is None:
                download_url = self.url
                download_md5 = self.md5 if md5 is None else md5
            else:
                download_url = url
                download_md5 = md5
            path = self._resolve_dataset_root(
                download.get_datasets_path_from_url(download_url, download_md5),
                split,
            )

        self.path = path
        self.split = split
        self.vocab = vocab
        self.time_delay_steps = int(time_delay_steps)
        self.cutoff = float(cutoff)
        self.periodic = bool(periodic)
        self.neighbor_list_both_ends = bool(neighbor_list_both_ends)
        self.seed = int(seed)
        self.num_validation_times = int(num_validation_times)
        self.validation_times = np.linspace(
            0.0, 1.0, self.num_validation_times, dtype=np.float32
        )
        self.atomic_masses = ase_data.atomic_masses
        self.scheduler = FlowMatchingScheduler(
            prior=prior if prior is not None else self._default_prior()
        )
        self.graph_converter = LiFlowGraphConverter(
            vocab=vocab,
            cutoff=self.cutoff,
            periodic=self.periodic,
            neighbor_list_both_ends=self.neighbor_list_both_ends,
        )

        if build_trajectory_cfg is None:
            build_trajectory_cfg = {"format": "npz", "num_cpus": 1}
            logger.message(
                "The build_trajectory_cfg is not set, will use the default "
                f"configs: {build_trajectory_cfg}"
            )
        self.build_trajectory_cfg = build_trajectory_cfg

        if cache_path is not None:
            self.cache_path = cache_path
        else:
            self.cache_path = osp.join(f"{path}_cache", split)
        logger.info(f"Cache path: {self.cache_path}")

        self.overwrite = overwrite
        self.cache_exists = osp.exists(self.cache_path)
        self.row_data, self.num_samples = self.read_data(
            osp.join(self.path, f"{self.split}.csv")
        )
        logger.info(f"Load {self.num_samples} samples from {self.path}")
        self._load_static_data()

        cache_cfg_path = osp.join(self.cache_path, "dataset_cfg.pkl")
        cache_cfg = {
            "build_trajectory_cfg": build_trajectory_cfg,
            "cutoff": self.cutoff,
            "periodic": self.periodic,
        }
        if self.cache_exists and not overwrite:
            try:
                if not is_equal(self.load_from_cache(cache_cfg_path), cache_cfg):
                    logger.warning(
                        "Cached MD trajectories were built with different "
                        "settings. Rebuilding the cache."
                    )
                    overwrite = True
            except FileNotFoundError:
                overwrite = True

        trajectory_cache_path = osp.join(self.cache_path, "trajectories")
        if (
            self.cache_exists
            and not overwrite
            and not osp.exists(trajectory_cache_path)
        ):
            logger.warning("The MD trajectory cache is incomplete. Rebuilding it.")
            overwrite = True
        if overwrite or not self.cache_exists:
            if dist.get_rank() == 0:
                os.makedirs(self.cache_path, exist_ok=True)
                self.save_to_cache(cache_cfg_path, cache_cfg)
                self.save_to_cache(
                    osp.join(self.cache_path, "build_trajectory_cfg.pkl"),
                    build_trajectory_cfg,
                )
                trajectories = BuildTrajectory(**build_trajectory_cfg)(
                    *self._trajectory_sources()
                )
                os.makedirs(trajectory_cache_path, exist_ok=True)
                for i, trajectory in enumerate(
                    tqdm(trajectories, desc="Saving trajectories")
                ):
                    self.save_to_cache(
                        osp.join(trajectory_cache_path, f"{i:010d}.pkl"),
                        trajectory,
                    )
                logger.info(
                    f"Save {self.num_samples} trajectories to {self.cache_path}"
                )
            if dist.is_initialized():
                dist.barrier()

        self.trajectories = [
            osp.join(trajectory_cache_path, f"{i:010d}.pkl")
            for i in range(self.num_samples)
        ]
        assert (
            len(self.trajectories) == self.num_samples
        ), "The number of trajectories must be equal to the number of samples."

    @classmethod
    def _resolve_dataset_root(cls, root: str, split: str) -> str:
        """Return the directory that contains the split index."""

        root = Path(root)
        candidates = (root / cls.name, root)
        for candidate in candidates:
            if (candidate / f"{split}.csv").exists():
                return str(candidate)
        checked = ", ".join(str(candidate) for candidate in candidates)
        raise FileNotFoundError(
            f"Downloaded archive at {str(root)!r} does not contain "
            f"`{split}.csv`; checked {checked}."
        )

    def _default_prior(self) -> Prior:
        return AdaptiveMaxwellBoltzmannPrior()

    def read_data(self, path: str):
        """Read the split index into a dictionary of columns."""
        data = pd.read_csv(path)
        logger.info(f"Read {len(data)} trajectory windows from {path}")
        data = {key: data[key].tolist() for key in data if "Unnamed" not in key}
        num_samples = 0
        for key in data:
            num_samples = max(num_samples, len(data[key]))
        return data, num_samples

    def _load_static_data(self) -> None:
        """Load the optional per-sample atomic-number and lattice lookups."""

        def _load_lookup(name: str) -> dict:
            lookup_path = osp.join(self.path, name)
            if not osp.exists(lookup_path):
                return {}
            with open(lookup_path, "rb") as handle:
                return np.load(handle, allow_pickle=True).item()

        self._atomic_numbers = _load_lookup("atomic_numbers.npy")
        self._lattice = _load_lookup("lattice.npy")

    def _trajectory_sources(self):
        position_files, atomic_numbers, lattices = [], [], []
        for i in range(self.num_samples):
            name = str(self.row_data["name"][i])
            temp = float(self.row_data["temp"][i])
            sample_path = osp.join(self.path, name, f"{name}.npz")
            if osp.exists(sample_path):
                position_files.append(sample_path)
            else:
                position_files.append(
                    osp.join(self.path, f"positions_{int(temp)}K.npz")
                )
            atomic_numbers.append(self._atomic_numbers.get(name))
            lattices.append(self._lattice.get(name))
        return position_files, self.row_data["name"], atomic_numbers, lattices

    @staticmethod
    def save_to_cache(cache_path: str, data) -> None:
        with open(cache_path, "wb") as handle:
            pickle.dump(data, handle)

    @staticmethod
    def load_from_cache(cache_path: str):
        with open(cache_path, "rb") as handle:
            return pickle.load(handle)

    def __len__(self) -> int:
        if self.split == "val":
            return self.num_samples * self.num_validation_times
        return self.num_samples

    def __getitem__(self, idx: int) -> Dict:
        idx = int(idx)
        if idx < 0:
            idx += len(self)

        if self.split == "val":
            row_idx = idx // self.num_validation_times
            time_idx = idx % self.num_validation_times
            rng = np.random.default_rng(self.seed + row_idx)
            flow_time = float(self.validation_times[time_idx])
        else:
            row_idx = idx
            rng = np.random.default_rng(np.random.randint(0, 2**31 - 1))
            flow_time = float(rng.uniform(0.0, 1.0))

        trajectory = self.load_from_cache(self.trajectories[row_idx])
        trajectory_positions = np.asarray(trajectory["positions"], dtype=np.float32)
        lattice = np.asarray(trajectory["lattice"], dtype=np.float32)
        atomic_numbers = np.asarray(trajectory["atomic_numbers"], dtype=np.int64)
        masses = self.atomic_masses[atomic_numbers]
        temperature = float(self.row_data["temp"][row_idx])

        pair = self._build_pair(
            name=str(self.row_data["name"][row_idx]),
            row_idx=row_idx,
            trajectory=trajectory["positions"],
            atomic_numbers=atomic_numbers,
            masses=masses,
            temperature=temperature,
            rng=rng,
        )

        start_positions = pair["start_positions"]
        end_positions = pair["end_positions"]
        prior = pair["prior"]
        neighbor_positions = pair.get("neighbor_positions")
        if neighbor_positions is None:
            neighbor_positions = [
                trajectory_positions[frame] for frame in pair["graph_frames"]
            ]
        velocity = (end_positions - (start_positions + prior)).astype(np.float32)
        num_nodes = int(atomic_numbers.shape[0])
        node_features = {
            "start_positions": start_positions,
            "end_positions": end_positions,
            "prior": prior,
            "velocity": velocity,
            "atomic_numbers": atomic_numbers,
            "temperature": np.full([num_nodes], temperature, dtype=np.float32),
            "flow_time": np.full([num_nodes], flow_time, dtype=np.float32),
        }
        graph = self.graph_converter.build_graph(
            node_features, lattice, neighbor_positions
        )
        return {
            "graph": graph,
            # The suite metric reads this top-level label. ``ConcatData`` keeps
            # the per-sample node order, which matches ``pgl.Graph.batch``.
            "velocity": ConcatData(velocity, as_tensor=True),
        }

    def _build_pair(
        self,
        *,
        name: str,
        row_idx: int,
        trajectory,
        atomic_numbers: np.ndarray,
        masses: np.ndarray,
        temperature: float,
        rng: np.random.Generator,
    ) -> dict:
        t_start = int(self.row_data["t_start"][row_idx])
        t_end = min(int(self.row_data["t_end"][row_idx]), trajectory.shape[0])
        start_time = int(rng.integers(t_start, t_end - self.time_delay_steps))
        end_time = start_time + self.time_delay_steps
        start_positions = np.asarray(trajectory[start_time], dtype=np.float32)
        end_positions = np.asarray(trajectory[end_time], dtype=np.float32)
        prior = self.scheduler.sample_prior(
            shape=start_positions.shape,
            atomic_numbers=atomic_numbers,
            masses=masses,
            temperature=temperature,
            scale_Li_index=int(self.row_data["prior_Li"][row_idx]),
            scale_frame_index=int(self.row_data["prior_frame"][row_idx]),
            rng=rng,
        )
        graph_frames = (
            [start_time, end_time] if self.neighbor_list_both_ends else [start_time]
        )
        return {
            "start_positions": start_positions,
            "end_positions": end_positions,
            "prior": np.asarray(prior, dtype=np.float32),
            "graph_frames": graph_frames,
        }


class NoisedFrameDataset(MDTrajectoryDataset):
    """Corrector dataset built from one clean frame plus sampled noise.

    A trajectory frame is selected at least ``time_delay_steps`` after the
    start of its CSV window. That clean frame is the target, while the input
    frame is formed by adding sampled ``noise``.

    Args:
        path (str): Dataset directory.
        split (str): One of ``"train"``, ``"val"`` or ``"test"``.
        vocab (dict): Element vocabulary forwarded to the graph converter.
        time_delay_steps (int): Minimum offset from the window start.
        cutoff (float): Neighbour-list cutoff in Angstrom.
        periodic (bool): Whether to use periodic boundary conditions.
        seed (int): Seed for the deterministic validation draw.
        num_validation_times (int): Flow times per validation sample.
        prior (Optional[Prior]): Optional prior override.
        noise (Optional[Prior]): Optional noise override.
        build_trajectory_cfg (Optional[Dict]): Configuration for
            :class:`BuildTrajectory`.
        cache_path (Optional[str]): Directory used for the trajectory cache.
        overwrite (bool): Rebuild the cache when it already exists.
        url (Optional[str]): Optional override of the archive URL.
        md5 (Optional[str]): Optional override of the archive checksum.
    """

    def __init__(
        self,
        path: str,
        split: str = "train",
        *,
        vocab: Optional[dict] = None,
        time_delay_steps: int = 100,
        cutoff: float = 5.0,
        periodic: bool = True,
        seed: int = 42,
        num_validation_times: int = 11,
        prior: Prior | None = None,
        noise: Prior | None = None,
        build_trajectory_cfg: Optional[Dict] = None,
        cache_path: Optional[str] = None,
        overwrite: bool = False,
        url: Optional[str] = None,
        md5: Optional[str] = None,
        **kwargs,
    ):
        self.noise = noise if noise is not None else UniformScaleNormalPrior(scale=0.25)
        super().__init__(
            path=path,
            split=split,
            vocab=vocab,
            time_delay_steps=time_delay_steps,
            cutoff=cutoff,
            periodic=periodic,
            neighbor_list_both_ends=False,
            seed=seed,
            num_validation_times=num_validation_times,
            prior=prior,
            build_trajectory_cfg=build_trajectory_cfg,
            cache_path=cache_path,
            overwrite=overwrite,
            url=url,
            md5=md5,
        )

    def _default_prior(self) -> Prior:
        return MaxwellBoltzmannPrior(scale=0.1)

    def _build_pair(
        self,
        *,
        name: str,
        row_idx: int,
        trajectory,
        atomic_numbers: np.ndarray,
        masses: np.ndarray,
        temperature: float,
        rng: np.random.Generator,
    ) -> dict:
        t_start = int(self.row_data["t_start"][row_idx])
        t_end = min(int(self.row_data["t_end"][row_idx]), trajectory.shape[0])
        time = int(rng.integers(t_start + self.time_delay_steps, t_end))
        clean_positions = np.asarray(trajectory[time], dtype=np.float32)
        noise = self.noise.sample(shape=clean_positions.shape, rng=rng)
        start_positions = clean_positions + np.asarray(noise, dtype=np.float32)
        prior = self.scheduler.sample_prior(
            shape=start_positions.shape,
            atomic_numbers=atomic_numbers,
            masses=masses,
            temperature=temperature,
            rng=rng,
        )
        return {
            "start_positions": start_positions,
            "end_positions": clean_positions,
            "prior": np.asarray(prior, dtype=np.float32),
            "graph_frames": [time],
            "neighbor_positions": [start_positions],
        }
