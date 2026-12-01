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

from __future__ import annotations

import os
from typing import Any
from typing import Optional

import numpy as np
from ase import units
from ase.calculators.calculator import Calculator
from ase.calculators.calculator import all_changes
from ase.filters import ExpCellFilter
from ase.optimize import FIRE
from ase.stress import full_3x3_to_voigt_6_stress
from pymatgen.io.ase import AseAtomsAdaptor
from tqdm import tqdm

from ppmat.datasets.build_structure import BuildStructure
from ppmat.metrics.generation_utils import ReferenceDataset
from ppmat.metrics.generation_utils import build_structure_matcher
from ppmat.metrics.generation_utils import compute_rmsd_angstrom
from ppmat.metrics.generation_utils import get_computed_entry
from ppmat.metrics.generation_utils import get_energy_above_hull
from ppmat.metrics.generation_utils import get_novel_mask
from ppmat.metrics.generation_utils import get_unique_mask
from ppmat.metrics.generation_utils import supported_elements
from ppmat.utils import logger


class MatterSimCalculator(Calculator):
    """ASE calculator for the total energy, forces and stress of MatterSim."""

    implemented_properties = ["energy", "free_energy", "forces", "stress"]

    def __init__(self, model, graph_converter, **kwargs):
        super().__init__(**kwargs)
        self.model = model
        self.graph_converter = graph_converter

    @classmethod
    def from_name(cls, model_name, weights_name=None):
        from ppmat.models import build_graph_converter
        from ppmat.models import build_model_from_name

        def predict_stress(model_config):
            model_config["__init_params__"]["stress_key"] = "stress"
            return model_config

        model, config = build_model_from_name(
            model_name, weights_name, model_config_modifier=predict_stress
        )
        model.eval()
        graph_converter = build_graph_converter(config["Predict"]["graph_converter"])
        return cls(model, graph_converter)

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        structure = AseAtomsAdaptor.get_structure(self.atoms)
        prediction = self.model.predict(self.graph_converter(structure).tensor())
        num_atoms = len(self.atoms)
        # MatterSim predicts the energy per atom and the stress in GPa.
        energy = float(np.asarray(prediction["energy"]).reshape(-1)[0]) * num_atoms
        forces = np.asarray(prediction["force"], dtype=float).reshape(num_atoms, 3)
        stress = np.asarray(prediction["stress"], dtype=float).reshape(3, 3)
        if not (np.isfinite(energy) and np.isfinite(forces).all()):
            raise FloatingPointError("MatterSim returned non-finite energy or forces.")
        if not np.isfinite(stress).all():
            raise FloatingPointError("MatterSim returned non-finite stress.")
        self.results = {
            "energy": energy,
            "free_energy": energy,
            "forces": forces,
            "stress": full_3x3_to_voigt_6_stress(stress) * units.GPa,
        }


class GenerationMetric:
    """Stable, unique and novel (S.U.N.) metrics of generated crystals.

    The metric follows the MatterGen benchmark: each structure is relaxed with
    MatterSim (FIRE with ExpCellFilter until the largest force is below ``fmax``),
    its MP2020-corrected energy is compared with the convex hull of the reference
    dataset, and the relaxed structures are compared with each other (uniqueness)
    and with reference structures of the same reduced formula (novelty).

    Structures containing elements without a terminal phase in the reference
    dataset are not evaluated, because their energy above hull is undefined;
    ``num_unsupported`` reports them. Structures that cannot be built, relaxed or
    corrected count as failed: they are included in the denominator of
    ``stable_rate`` and ``sun_rate`` as not stable.

    Args:
        reference_path (str): Path to the MatterGen reference dataset with MP2020
            corrections, ``reference_MP2020correction.gz``. A decompressed LMDB
            file can also be used, which avoids decompressing it on every run.
            The file contains pickles, so only use trusted files.
        potential_name (str, optional): Registered MatterSim model used for
            relaxation. Defaults to "mattersim_5M".
        potential_weights_name (Optional[str], optional): Weights file of the
            registered model. Defaults to None, which uses the weights file in the
            model package.
        fmax (float, optional): Force convergence criterion in eV/Angstrom.
            Defaults to 0.05.
        max_steps (Optional[int], optional): Maximum number of relaxation steps.
            Defaults to None, which relaxes until convergence like the MatterGen
            evaluator.
        stability_threshold (float, optional): Largest energy above hull, in
            eV/atom, of a stable structure. Defaults to 0.1.
        structure_matcher (str, optional): "disordered", which also matches
            ordered approximations of alloys as in the MatterGen benchmark, or
            "ordered". Defaults to "disordered".

    Returns a dict with ``sun_rate``, ``stable_rate``, ``unique_rate`` and
    ``novel_rate`` (fractions), ``relaxation_rmsd`` (the root-mean-square atomic
    displacement during relaxation in Angstrom, averaged over structures) and the
    numbers of generated, evaluated, failed and unsupported structures.
    """

    def __init__(
        self,
        reference_path: str,
        potential_name: str = "mattersim_5M",
        potential_weights_name: Optional[str] = None,
        fmax: float = 0.05,
        max_steps: Optional[int] = None,
        stability_threshold: float = 0.1,
        structure_matcher: str = "disordered",
    ):
        from pymatgen.entries.compatibility import MaterialsProject2020Compatibility

        if not os.path.isfile(reference_path):
            raise FileNotFoundError(
                f"Reference dataset {reference_path} not found. Download "
                "reference_MP2020correction.gz from https://huggingface.co/microsoft/"
                "mattergen/tree/main/data-release/alex-mp."
            )
        self.reference_path = reference_path
        self.potential_name = potential_name
        self.potential_weights_name = potential_weights_name
        self.fmax = fmax
        self.max_steps = max_steps
        self.stability_threshold = stability_threshold
        self.structure_matcher = build_structure_matcher(structure_matcher)
        self.energy_correction_scheme = MaterialsProject2020Compatibility()
        self.reference = None
        self.calculator = None

    def __call__(self, pred_data, gt_data=None) -> Any:
        self._load_reference()
        if self.calculator is None:
            self.calculator = MatterSimCalculator.from_name(
                self.potential_name, self.potential_weights_name
            )

        structures = []
        num_failed = 0
        for data in pred_data:
            try:
                structures.append(
                    BuildStructure.build_one(data, format="array", niggli=False)
                )
            except Exception as exc:
                logger.warning(f"Cannot build generated structure: {exc}")
                num_failed += 1

        elements = {
            str(element)
            for structure in structures
            for element in structure.composition.elements
        }
        supported = supported_elements(self.reference, elements)
        candidates = [
            structure
            for structure in structures
            if {str(element) for element in structure.composition.elements} <= supported
        ]
        num_unsupported = len(structures) - len(candidates)
        if num_unsupported:
            logger.info(
                f"{num_unsupported} structures contain elements without reference "
                f"terminal phases ({sorted(elements - supported)}) and are not "
                "evaluated."
            )

        originals, entries = [], []
        for structure in tqdm(candidates, desc="Relaxing structures"):
            try:
                relaxed_structure, energy = self.relax(structure)
                entry = get_computed_entry(
                    relaxed_structure, energy, self.energy_correction_scheme
                )
            except Exception as exc:
                logger.warning(f"Evaluation of {structure.formula} failed: {exc}")
                num_failed += 1
                continue
            originals.append(structure)
            entries.append(entry)

        metrics = self.compute_metrics(originals, entries, num_failed=num_failed)
        metrics.update(
            num_generated=len(pred_data),
            num_evaluated=len(entries),
            num_failed=num_failed,
            num_unsupported=num_unsupported,
        )
        return metrics

    def relax(self, structure):
        """Relax a structure and return it with its total energy in eV."""
        atoms = AseAtomsAdaptor.get_atoms(structure)
        atoms.calc = self.calculator
        optimizer = FIRE(ExpCellFilter(atoms), logfile=None)
        if self.max_steps is None:
            optimizer.run(fmax=self.fmax)
        else:
            optimizer.run(fmax=self.fmax, steps=self.max_steps)
        energy = atoms.get_potential_energy()
        return AseAtomsAdaptor.get_structure(atoms.copy()), energy

    def compute_metrics(self, structures, entries, num_failed=0):
        """Compute the metrics of relaxed structures.

        Args:
            structures (list[Structure]): Generated structures before relaxation.
            entries (list[ComputedStructureEntry]): Corrected entries of the relaxed
                structures, in the same order.
            num_failed (int, optional): Structures that could not be evaluated.
        """
        if not entries:
            raise ValueError("No generated structure could be evaluated.")
        self._load_reference()
        relaxed_structures = [entry.structure for entry in entries]
        energy_above_hull = get_energy_above_hull(entries, self.reference)
        stable = energy_above_hull <= self.stability_threshold
        unique = get_unique_mask(relaxed_structures, self.structure_matcher)
        novel = get_novel_mask(
            relaxed_structures, self.reference, self.structure_matcher
        )
        rmsd = [
            self._relaxation_rmsd(relaxed_structure, structure)
            for relaxed_structure, structure in zip(relaxed_structures, structures)
        ]
        num_jobs = len(entries) + num_failed
        return {
            "sun_rate": float((stable & unique & novel).sum() / num_jobs),
            "stable_rate": float(stable.sum() / num_jobs),
            "unique_rate": float(unique.mean()),
            "novel_rate": float(novel.mean()),
            "relaxation_rmsd": float(np.nanmean(rmsd)),
        }

    def _load_reference(self):
        if self.reference is not None:
            return
        self.reference = ReferenceDataset(self.reference_path)
        if "TRI2024" in str(self.reference.name):
            raise ValueError(
                "GenerationMetric applies MP2020 corrections; use the MP2020 "
                "reference dataset."
            )

    @staticmethod
    def _relaxation_rmsd(relaxed_structure, structure):
        try:
            return compute_rmsd_angstrom(relaxed_structure, structure)
        except Exception as exc:
            logger.warning(f"Cannot align {structure.formula} after relaxation: {exc}")
            return np.nan
