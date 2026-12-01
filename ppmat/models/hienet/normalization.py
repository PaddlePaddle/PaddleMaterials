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

# Adapted from https://github.com/divelab/AIRS (OpenMat/HIENet)

"""Normalization statistics of HIENet resolved from the training set.

The symbolic ``shift``/``scale`` config entries name statistics of the
training set, with the same recipe as the AIRS training entry:

- ``elemwise_reference_energies``: ridge regression (alpha 0.1, no intercept)
  of the total energy on the per-frame element counts; elements absent from
  every frame get 0.
- ``force_rms``: root mean square over every force component.

Sample items follow the dataset layout: ``item["graph"].atom_types`` holds
the atomic numbers and the labels sit under their property keys.
"""

import math

import numpy as np

from ppmat.utils import logger

from . import _keys as KEY

RIDGE_ALPHA = 0.1
ELEMWISE_REFERENCE_ENERGIES = "elemwise_reference_energies"
FORCE_RMS = "force_rms"
FORCE_KEY = "force"


def _species_counts(atomic_numbers, type_map, num_species):
    """Per-species atom counts of one frame."""
    numbers = np.asarray(atomic_numbers, dtype=np.int64).reshape(-1)
    unknown = sorted(set(numbers.tolist()) - set(type_map))
    if unknown:
        raise ValueError(f"Atomic numbers {unknown} are not in the species map.")
    species = np.fromiter(
        (type_map[z] for z in numbers.tolist()), dtype=np.int64, count=numbers.size
    )
    return np.bincount(species, minlength=num_species)


class _FrameStatistics:
    """Sufficient statistics accumulated over sample items, so that one pass
    over the training set serves every symbolic entry."""

    def __init__(self, type_map=None, num_species=0, energy_key="energy"):
        self._type_map = {} if type_map is None else dict(type_map)
        self._num_species = num_species
        self._energy_key = energy_key
        self._gram = np.zeros((num_species, num_species), dtype=np.float64)
        self._cross = np.zeros(num_species, dtype=np.float64)
        self._present = np.zeros(num_species, dtype=bool)
        self.frames = 0
        self._force_square_sum = 0.0
        self.force_components = 0

    def add_frame(self, item):
        """Accumulate one frame into the ridge fit. Frames with a non-finite
        energy are skipped; atomic numbers outside the species map raise."""
        graph = item.get("graph")
        if graph is None:
            raise ValueError(
                "Sample item carries no graph; the graphs are needed to fit "
                f"{ELEMWISE_REFERENCE_ENERGIES}."
            )
        counts = _species_counts(graph.atom_types, self._type_map, self._num_species)
        energy = np.asarray(item[self._energy_key], dtype=np.float64).item()
        if not math.isfinite(energy):
            return
        self._gram += np.outer(counts, counts)
        self._cross += counts * energy
        self._present |= counts > 0
        self.frames += 1

    def add_forces(self, item):
        """Accumulate the finite force components of one frame; items
        without a force label contribute nothing."""
        if item.get(FORCE_KEY) is None:
            return
        forces = np.asarray(item[FORCE_KEY], dtype=np.float64).reshape(-1)
        forces = forces[np.isfinite(forces)]
        self._force_square_sum += float(forces @ forces)
        self.force_components += forces.size

    def reference_energies(self):
        """Ridge coefficient per species, 0 for the absent ones."""
        if self.frames == 0:
            raise ValueError(
                f"No frame with a finite {self._energy_key!r} label: "
                f"{ELEMWISE_REFERENCE_ENERGIES} cannot be fitted."
            )
        present = self._present
        gram = self._gram[np.ix_(present, present)]
        gram[np.diag_indices_from(gram)] += RIDGE_ALPHA
        coef = np.zeros(self._num_species)
        coef[present] = np.linalg.solve(gram, self._cross[present])
        return coef.tolist()

    def force_rms(self):
        if self.force_components == 0:
            raise ValueError(
                f"No finite {FORCE_KEY!r} component: {FORCE_RMS} cannot be computed."
            )
        return math.sqrt(self._force_square_sum / self.force_components)


def elemwise_reference_energies(samples, type_map, num_species, energy_key="energy"):
    """Reference energy per species: ridge regression (alpha 0.1, no
    intercept) of the total energy on the per-frame element counts, 0 for the
    species absent from every frame."""
    stats = _FrameStatistics(type_map, num_species, energy_key)
    for item in samples:
        stats.add_frame(item)
    return stats.reference_energies()


def force_rms(samples):
    """Root mean square over every finite force component."""
    stats = _FrameStatistics()
    for item in samples:
        stats.add_forces(item)
    return stats.force_rms()


def resolve_normalization(config, train_dataset, energy_key="energy"):
    """Resolve the symbolic ``shift``/``scale`` entries of ``config``.

    Lists, arrays and numbers are kept as they are. The symbolic entries are
    computed from ``train_dataset`` in a single pass when it is given, else
    replaced by placeholders (zeros for the shift, ones for the scale). With
    the species-wise rescale they are vectors of the species count length;
    without it ``force_rms`` is a single number and the per-species
    ``elemwise_reference_energies`` is rejected. ``config`` itself is returned
    when there is nothing to resolve, otherwise a shallow copy; the caller's
    dict is never modified. Other strings raise ``ValueError``.
    """
    shift = config[KEY.SHIFT]
    scale = config[KEY.SCALE]
    need_shift = isinstance(shift, str)
    need_scale = isinstance(scale, str)
    if need_shift and shift != ELEMWISE_REFERENCE_ENERGIES:
        raise ValueError(
            f"Unsupported shift entry {shift!r}: expected a list, an array or "
            f"{ELEMWISE_REFERENCE_ENERGIES!r}."
        )
    if need_scale and scale != FORCE_RMS:
        raise ValueError(
            f"Unsupported scale entry {scale!r}: expected a number, a list, an "
            f"array or {FORCE_RMS!r}."
        )
    if not (need_shift or need_scale):
        return config

    num_species = config[KEY.NUM_SPECIES]
    species_wise = config[KEY.USE_SPECIES_WISE_SHIFT_SCALE]
    if need_shift and not species_wise:
        raise ValueError(
            f"{ELEMWISE_REFERENCE_ENERGIES} is a per-species vector and needs "
            f"{KEY.USE_SPECIES_WISE_SHIFT_SCALE} to be true."
        )
    stats = None
    if train_dataset is not None:
        stats = _FrameStatistics(config[KEY.TYPE_MAP], num_species, energy_key)
        for item in train_dataset:
            if need_shift:
                stats.add_frame(item)
            if need_scale:
                stats.add_forces(item)

    resolved = dict(config)
    notes = []
    if need_shift:
        if stats is None:
            resolved[KEY.SHIFT] = [0.0] * num_species
            notes.append(
                f"shift: {ELEMWISE_REFERENCE_ENERGIES} -> zero placeholder "
                "(no training set)"
            )
        else:
            resolved[KEY.SHIFT] = stats.reference_energies()
            notes.append(
                f"shift: {ELEMWISE_REFERENCE_ENERGIES} fitted on {stats.frames} frames"
            )
        notes.append(f"shift = {resolved[KEY.SHIFT]}")
    if need_scale:
        if stats is None:
            resolved[KEY.SCALE] = [1.0] * num_species if species_wise else 1.0
            notes.append(f"scale: {FORCE_RMS} -> one placeholder (no training set)")
        else:
            rms = stats.force_rms()
            resolved[KEY.SCALE] = [rms] * num_species if species_wise else rms
            notes.append(
                f"scale: {FORCE_RMS} = {rms:.6g} over {stats.force_components} "
                "components"
            )
        notes.append(f"scale = {resolved[KEY.SCALE]}")
    logger.info("Normalization statistics: " + "; ".join(notes))
    return resolved
