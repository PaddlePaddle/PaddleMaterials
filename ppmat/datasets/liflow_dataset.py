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

import numpy as np
import paddle
import pandas as pd
from ase import data as ase_data
from paddle.io import Dataset

from ppmat.datasets.geometric_data_type.data import Data
from ppmat.models.liflow.geometry import get_neighbor_list_batch
from ppmat.models.liflow.prior import AdaptiveMaxwellBoltzmannPrior
from ppmat.models.liflow.prior import MaxwellBoltzmannPrior
from ppmat.models.liflow.prior import Prior
from ppmat.models.liflow.prior import UniformScaleNormalPrior
from ppmat.utils import download
from ppmat.utils import logger

# This dataset follows https://github.com/learningmatter-mit/liflow.
# Copyright (c) 2024 Learning Matter @ MIT, under the MIT License.

__all__ = ["LiFlowDataset", "NoisedFrameDataset", "VALIDATION_TIMES"]

_INDEX_COLUMNS = {
    "name",
    "temp",
    "t_start",
    "t_end",
    "prior_Li",
    "prior_frame",
    "comp",
}

# Fixed flow-time grid used by the reference ``validation_step``
# (``torch.linspace(0, 1, 11)``).
VALIDATION_TIMES = np.linspace(0.0, 1.0, 11, dtype=np.float32)


class LiFlowDataset(Dataset):
    """LiFlow propagator dataset.

    The dataset root contains ``train.csv``, ``val.csv`` and ``test.csv``. Each
    CSV has columns ``name``, ``temp``, ``t_start``, ``t_end``, ``prior_Li``,
    ``prior_frame`` and ``comp``. ``element_index.npy`` is an integer lookup
    table. ``atomic_numbers.npy`` and ``lattice.npy`` are pickled dictionaries
    saved with NumPy, keyed by sample name, containing respectively an integer
    array and a ``[3, 3]`` float array. Trajectories are either stored per sample
    at ``{root}/{name}/{name}.npz`` or in ``positions_{temp}K.npz`` keyed by
    sample name. Position arrays have shape ``[n_frames, n_atoms, 3]``. A
    per-sample NPZ may also provide ``atomic_numbers`` (or ``z``) and
    ``lattice``. A split CSV path may be passed in place of the dataset root.

    The CSV index and static data are cached as ``dataset.pkl`` under
    ``{root}_cache/{split}`` by default, or under ``cache_path`` when supplied.
    Time windows, flow times, priors and noise are sampled dynamically and are
    never cached as training samples.

    Validation draws are deterministic per row. All configured flow times for
    a row share the same sampled frame pair and prior.

    Args:
        path: Dataset directory containing the split CSV and data files.
        split: One of ``"train"``, ``"val"`` or ``"test"``.
        time_delay_steps: Frame gap between ``start`` and ``end``.
        cutoff: Neighbour-list cutoff in Angstrom.
        periodic: Whether to use periodic boundary conditions.
        neighbor_list_both_ends: Build neighbours from both frames.
        seed: Seed for the deterministic validation draw.
        in_memory: Load trajectory arrays into memory.
        num_validation_times: Flow times evaluated per validation sample.
        prior: Optional prior override.
        cache_path: Directory used to cache the CSV index and static data.
        overwrite: Rebuild the dataset cache when it exists.
        url: Optional override of the default archive URL.
        md5: Optional override of the default archive checksum.
    """

    name = "liflow"
    url = (
        "https://paddle-org.bj.bcebos.com/paddlematerials/datasets/"
        "liflow/liflow_lgps_1400k.zip"
    )
    md5 = "1d2ca909fcd5c9e8a86a74ea4ede03fb"

    def __init__(
        self,
        path: str,
        split: str = "train",
        *,
        time_delay_steps: int = 100,
        cutoff: float = 5.0,
        periodic: bool = True,
        neighbor_list_both_ends: bool = False,
        seed: int = 42,
        in_memory: bool = False,
        num_validation_times: int = 11,
        prior: Prior | None = None,
        cache_path: str | None = None,
        overwrite: bool = False,
        url: str | None = None,
        md5: str | None = None,
    ):
        super().__init__()
        if split not in {"train", "val", "test"}:
            raise ValueError(f"split must be 'train', 'val' or 'test', got {split!r}.")
        if time_delay_steps <= 0:
            raise ValueError("time_delay_steps must be positive.")
        if num_validation_times <= 0:
            raise ValueError("num_validation_times must be positive.")

        self.split = split
        self.time_delay_steps = int(time_delay_steps)
        self.cutoff = float(cutoff)
        self.periodic = bool(periodic)
        self.neighbor_list_both_ends = bool(neighbor_list_both_ends)
        self.seed = int(seed)
        self.in_memory = bool(in_memory)
        self.num_validation_times = int(num_validation_times)
        self.validation_times = np.linspace(
            0.0, 1.0, self.num_validation_times, dtype=np.float32
        )
        self.atomic_masses = ase_data.atomic_masses
        self.prior = prior if prior is not None else self._default_prior()

        self.path = self._resolve_path(
            path,
            url if url is not None else self.url,
            md5 if md5 is not None else self.md5,
        )
        if cache_path is None:
            cache_path = osp.join(
                str(self.path) + "_cache", split
            )
        self.cache_path = Path(cache_path)
        cache_file = self.cache_path / "dataset.pkl"
        if cache_file.exists() and not overwrite:
            data = self.load_from_cache(cache_file)
        else:
            data = self.read_data()
            os.makedirs(self.cache_path, exist_ok=True)
            self.save_to_cache(cache_file, data)

        self._df = data["df"]
        self.sample_ids = [str(name) for name in self._df["name"]]
        self.element_index = data["element_index"]
        self._atomic_numbers = data["atomic_numbers"]
        self._lattice = data["lattice"]
        self._row_position_files = data["row_position_files"]
        self._position_files = data["position_files"]
        self._positions: dict[str, object] = {}
        if self.in_memory:
            for name, position_path in self._row_position_files.items():
                self._positions[name] = dict(np.load(position_path))
            for temp, position_path in self._position_files.items():
                self._positions[str(temp)] = dict(np.load(position_path))

    def _default_prior(self) -> Prior:
        return AdaptiveMaxwellBoltzmannPrior()

    @classmethod
    def _resolve_path(cls, path: str, url: str | None, md5: str | None) -> Path:
        if osp.exists(path):
            return Path(path)
        if url is None:
            raise FileNotFoundError(
                f"LiFlow data directory {path!r} does not exist and no download "
                "URL was provided. Download the trajectory archive from the "
                "original LiFlow release and point `path` at the extracted "
                "directory, or pass `url` and `md5` explicitly."
            )
        if md5 is None:
            raise ValueError("`md5` is required when `url` is provided.")
        logger.message(f"LiFlow data not found at {path!r}; downloading from {url}.")
        root = Path(download.get_datasets_path_from_url(url, md5))
        # Archives with a top-level ``liflow`` directory are extracted into the
        # parent directory, while flat archives return the dataset root itself.
        for candidate in (root / cls.name, root):
            if (candidate / "element_index.npy").exists():
                return candidate
        raise FileNotFoundError(
            f"Downloaded archive at {str(root)!r} does not contain "
            "`element_index.npy`."
        )

    def read_data(self) -> dict:
        csv_path = self.path / f"{self.split}.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing split index: {csv_path}")
        df = pd.read_csv(csv_path)
        missing = _INDEX_COLUMNS - set(df.columns)
        if missing:
            raise ValueError(f"{csv_path} is missing index columns: {sorted(missing)}")
        df = df.reset_index(drop=True)

        element_index = np.load(self.path / "element_index.npy")
        atomic_numbers_path = self.path / "atomic_numbers.npy"
        lattice_path = self.path / "lattice.npy"
        atomic_numbers = {}
        lattice = {}
        if atomic_numbers_path.exists():
            with open(atomic_numbers_path, "rb") as handle:
                atomic_numbers = np.load(handle, allow_pickle=True).item()
        if lattice_path.exists():
            with open(lattice_path, "rb") as handle:
                lattice = np.load(handle, allow_pickle=True).item()

        row_position_files = {}
        position_files = {}
        for row in df.itertuples(index=False):
            name = str(row.name)
            sample_path = self.path / name / f"{name}.npz"
            if sample_path.exists():
                row_position_files[name] = sample_path
            else:
                temp = float(row.temp)
                position_path = self.path / f"positions_{int(temp)}K.npz"
                if not position_path.exists():
                    raise FileNotFoundError(f"Missing trajectory file: {sample_path}")
                position_files[temp] = position_path

        return {
            "df": df,
            "element_index": element_index,
            "atomic_numbers": atomic_numbers,
            "lattice": lattice,
            "row_position_files": row_position_files,
            "position_files": position_files,
        }

    @staticmethod
    def save_to_cache(cache_path: str | Path, data) -> None:
        with open(cache_path, "wb") as handle:
            pickle.dump(data, handle)

    @staticmethod
    def load_from_cache(cache_path: str | Path):
        with open(cache_path, "rb") as handle:
            return pickle.load(handle)

    def _get_positions(self, name: str, temp: float):
        if name in self._row_position_files:
            key = name
            position_path = self._row_position_files[name]
        else:
            key = str(float(temp))
            position_path = self._position_files[float(temp)]
        if key not in self._positions:
            self._positions[key] = np.load(position_path)
        return self._positions[key]

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        if not self.in_memory:
            state["_positions"] = {}
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)

    def __len__(self) -> int:
        if self.split == "val":
            return len(self._df) * self.num_validation_times
        return len(self._df)

    def __getitem__(self, idx: int) -> Data:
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

        row = self._df.iloc[row_idx]
        name = str(row["name"])
        temp = float(row["temp"])
        position_data = self._get_positions(name, temp)
        if name in position_data:
            trajectory = position_data[name]
        elif "positions" in position_data:
            trajectory = position_data["positions"]
        else:
            trajectory = position_data["R"]
        atomic_numbers = self._atomic_numbers.get(name)
        if atomic_numbers is None:
            atomic_numbers = position_data.get("atomic_numbers", position_data.get("z"))
        atomic_numbers = np.asarray(atomic_numbers, dtype=np.int64)
        elements = np.asarray(self.element_index[atomic_numbers], dtype=np.int64)
        masses = self.atomic_masses[atomic_numbers]
        lattice = self._lattice.get(name)
        if lattice is None:
            lattice = position_data["lattice"]
        lattice = np.asarray(lattice, dtype=np.float64)
        pair = self._build_pair(
            name=name,
            row=row,
            trajectory=trajectory,
            atomic_numbers=atomic_numbers,
            masses=masses,
            temperature=temp,
            rng=rng,
        )

        start_positions = pair["start_positions"]
        end_positions = pair["end_positions"]
        prior = pair["prior"]
        edge_index, shifts = get_neighbor_list_batch(
            positions_batch=pair["neighbor_positions"],
            lattice=lattice,
            cutoff=self.cutoff,
            periodic=self.periodic,
        )
        velocity = (end_positions - (start_positions + prior)).astype(np.float32)

        return Data(
            num_nodes=int(elements.shape[0]),
            start_positions=paddle.to_tensor(start_positions, dtype="float32"),
            end_positions=paddle.to_tensor(end_positions, dtype="float32"),
            prior=paddle.to_tensor(prior, dtype="float32"),
            velocity=paddle.to_tensor(velocity, dtype="float32"),
            elements=paddle.to_tensor(elements, dtype="int64"),
            atomic_numbers=paddle.to_tensor(atomic_numbers, dtype="int64"),
            edge_index=paddle.to_tensor(edge_index, dtype="int64"),
            shifts=paddle.to_tensor(shifts, dtype="float32"),
            temperature=paddle.to_tensor(temp, dtype="float32"),
            flow_time=paddle.to_tensor(flow_time, dtype="float32"),
            name=name,
        )

    def _build_pair(
        self,
        *,
        name: str,
        row,
        trajectory,
        atomic_numbers: np.ndarray,
        masses: np.ndarray,
        temperature: float,
        rng: np.random.Generator,
    ) -> dict:
        t_start = int(row["t_start"])
        t_end = int(row["t_end"])
        if t_end - t_start <= self.time_delay_steps:
            raise ValueError(
                f"{row['name']}: trajectory window [{t_start}, {t_end}) is shorter "
                f"than time_delay_steps={self.time_delay_steps}."
            )
        start_time = int(rng.integers(t_start, t_end - self.time_delay_steps))
        end_time = start_time + self.time_delay_steps
        start_positions = np.asarray(trajectory[start_time], dtype=np.float32)
        end_positions = np.asarray(trajectory[end_time], dtype=np.float32)
        neighbor_positions = (
            [start_positions, end_positions]
            if self.neighbor_list_both_ends
            else [start_positions]
        )
        prior = self.prior.sample(
            temperature=temperature,
            atomic_numbers=atomic_numbers,
            masses=masses,
            scale_Li_index=int(row["prior_Li"]),
            scale_frame_index=int(row["prior_frame"]),
            shape=start_positions.shape,
            rng=rng,
        )
        return {
            "start_positions": start_positions,
            "end_positions": end_positions,
            "prior": np.asarray(prior, dtype=np.float32),
            "neighbor_positions": neighbor_positions,
        }


class NoisedFrameDataset(LiFlowDataset):
    """Corrector dataset using one clean trajectory frame plus sampled noise.

    **Data Format**
    The dataset root contains ``train.csv``, ``val.csv`` and ``test.csv``. Each
    split CSV has the columns ``name``, ``temp``, ``t_start``, ``t_end``,
    ``prior_Li``, ``prior_frame`` and ``comp``. ``element_index.npy`` maps atomic
    numbers to model element indices. Optional ``atomic_numbers.npy`` and
    ``lattice.npy`` files contain NumPy-pickled dictionaries keyed by sample
    name. Trajectories are stored either in per-sample files at
    ``{root}/{name}/{name}.npz`` or in ``positions_{temp}K.npz`` files keyed by
    sample name. A trajectory NPZ provides positions, atomic numbers (``z`` is
    also accepted) and lattice data when those values are not in the root files.

    The CSV index and static data are cached as ``dataset.pkl`` under
    ``{root}_cache/{split}`` by default, or under ``cache_path`` when supplied.
    With ``in_memory=True``, trajectory arrays are loaded during initialization;
    otherwise they are loaded on demand and released from worker state when the
    dataset is serialized.

    For each sample, a trajectory frame is selected at least
    ``time_delay_steps`` after the start of its CSV window. That clean frame is
    the target, while the input frame is formed by adding sampled noise.

    Args:
        path: Dataset directory containing the split CSV and data files.
        split: One of ``"train"``, ``"val"`` or ``"test"``.
        time_delay_steps: Minimum offset from the window start for frame sampling.
        cutoff: Neighbour-list cutoff in Angstrom.
        periodic: Whether to use periodic boundary conditions.
        seed: Seed for the deterministic validation draw.
        in_memory: Load trajectory arrays into memory.
        num_validation_times: Flow times per validation sample.
        prior: Optional prior override.
        noise: Optional noise override.
        cache_path: Directory used to cache the CSV index and static data.
        overwrite: Rebuild the dataset cache when it exists.
        url: Optional override of the default archive URL.
        md5: Optional override of the default archive checksum.
    """

    def __init__(
        self,
        path: str,
        split: str = "train",
        *,
        time_delay_steps: int = 100,
        cutoff: float = 5.0,
        periodic: bool = True,
        seed: int = 42,
        in_memory: bool = False,
        num_validation_times: int = 11,
        prior: Prior | None = None,
        noise: Prior | None = None,
        cache_path: str | None = None,
        overwrite: bool = False,
        url: str | None = None,
        md5: str | None = None,
    ):
        self.noise = noise if noise is not None else UniformScaleNormalPrior(scale=0.25)
        super().__init__(
            path=path,
            split=split,
            time_delay_steps=time_delay_steps,
            cutoff=cutoff,
            periodic=periodic,
            seed=seed,
            in_memory=in_memory,
            num_validation_times=num_validation_times,
            prior=prior,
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
        row,
        trajectory,
        atomic_numbers: np.ndarray,
        masses: np.ndarray,
        temperature: float,
        rng: np.random.Generator,
    ) -> dict:
        t_start = int(row["t_start"])
        t_end = int(row["t_end"])
        if t_end - t_start <= self.time_delay_steps:
            raise ValueError(
                f"{name}: trajectory window [{t_start}, {t_end}) is shorter "
                f"than time_delay_steps={self.time_delay_steps}."
            )
        time = int(rng.integers(t_start + self.time_delay_steps, t_end))
        clean_positions = np.asarray(trajectory[time], dtype=np.float32)
        noise = self.noise.sample(shape=clean_positions.shape, rng=rng)
        start_positions = clean_positions + np.asarray(noise, dtype=np.float32)
        end_positions = clean_positions
        prior = self.prior.sample(
            temperature=temperature,
            masses=masses,
            shape=start_positions.shape,
            rng=rng,
        )
        return {
            "start_positions": start_positions,
            "end_positions": end_positions,
            "prior": np.asarray(prior, dtype=np.float32),
            "neighbor_positions": [start_positions],
        }
