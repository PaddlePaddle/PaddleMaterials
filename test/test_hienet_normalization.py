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

"""Normalization statistics of HIENet resolved on synthetic sample items.

Each item has the dataset shape: a ``graph`` carrying ``atom_types`` (atomic
numbers), an energy scalar under the model's energy label key and a
``[num_atoms, 3]`` force array.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml
from ase.build import bulk
from sklearn.linear_model import Ridge

from ppmat.datasets.geometric_data_type import Data
from ppmat.models.hienet import normalization
from ppmat.models.hienet.hienet import HIENet
from ppmat.models.hienet.hienet_graph_converter import HIENetGraphConverter

ENERGY_KEY = "uncorrected_total_energy"
TYPE_MAP = {1: 0, 8: 1, 13: 2, 26: 3}
NUM_SPECIES = len(TYPE_MAP)
YAML = (
    Path(__file__).resolve().parents[1]
    / "interatomic_potentials"
    / "configs"
    / "hienet"
    / "hienet_mptrj.yaml"
)
# The shape build_vocab() gives the atom role of an element vocabulary.
VOCAB = {
    "atom": {
        "tokens": ["H", "O", "Al", "Fe"],
        "atomic_number_to_id": TYPE_MAP,
        "num_embeddings": NUM_SPECIES,
    }
}

# Frames as per-species atom counts; energies follow known reference values
# so the fit is well posed. Species 3 is absent from every frame.
_FRAME_COUNTS = [
    np.bincount(np.array(species), minlength=NUM_SPECIES)
    for species in ([0, 0, 1], [0, 1, 2], [1, 2, 2], [0, 0, 0, 1], [2, 2, 1, 0])
]
_REFERENCE = np.array([-3.0, -5.5, -2.0, -7.0])


def _atomic_numbers(counts):
    numbers = [z for z, _ in sorted(TYPE_MAP.items(), key=lambda kv: kv[1])]
    return np.repeat(numbers, counts)


def _item(counts, energy, forces=None):
    item = {
        "graph": Data(atom_types=_atomic_numbers(counts)),
        ENERGY_KEY: np.array([energy], dtype=np.float32),
        "id": 0,
    }
    if forces is not None:
        item["force"] = np.asarray(forces, dtype=np.float32)
    return item


def _frames():
    return [_item(counts, counts @ _REFERENCE) for counts in _FRAME_COUNTS]


def _ridge_fit(design, target):
    present = design.sum(axis=0) > 0
    coef = np.zeros(NUM_SPECIES)
    coef[present] = (
        Ridge(alpha=0.1, fit_intercept=False).fit(design[:, present], target).coef_
    )
    return coef


def test_reference_energies_match_ridge_fit():
    stats = normalization.elemwise_reference_energies(
        _frames(), TYPE_MAP, NUM_SPECIES, ENERGY_KEY
    )

    design = np.stack(_FRAME_COUNTS)
    target = np.array([counts @ _REFERENCE for counts in _FRAME_COUNTS])
    np.testing.assert_allclose(
        stats, _ridge_fit(design, target), rtol=1e-10, atol=1e-12
    )
    # Absent species keep a zero coefficient.
    assert stats[3] == 0.0


def test_reference_energies_skip_frames_with_non_finite_energy():
    frames = _frames()
    frames[1][ENERGY_KEY] = np.array([np.nan])
    frames[2][ENERGY_KEY] = np.array([np.inf])
    kept = [i for i in range(len(frames)) if i not in (1, 2)]
    design = np.stack([_FRAME_COUNTS[i] for i in kept])
    target = np.array([_FRAME_COUNTS[i] @ _REFERENCE for i in kept])

    stats = normalization.elemwise_reference_energies(
        frames, TYPE_MAP, NUM_SPECIES, ENERGY_KEY
    )

    np.testing.assert_allclose(
        stats, _ridge_fit(design, target), rtol=1e-10, atol=1e-12
    )


def test_reference_energies_reject_atomic_number_outside_the_species_map():
    frames = _frames()
    frames[0]["graph"].atom_types = np.array([1, 92])
    with pytest.raises(ValueError, match="92"):
        normalization.elemwise_reference_energies(
            frames, TYPE_MAP, NUM_SPECIES, ENERGY_KEY
        )


def test_reference_energies_require_a_frame_with_finite_energy():
    frames = [_item(counts, np.nan) for counts in _FRAME_COUNTS]
    with pytest.raises(ValueError, match=ENERGY_KEY):
        normalization.elemwise_reference_energies(
            frames, TYPE_MAP, NUM_SPECIES, ENERGY_KEY
        )


def test_force_rms_covers_every_finite_component():
    rng = np.random.default_rng(0)
    forces = [
        rng.normal(size=(counts.sum(), 3)).astype(np.float32)
        for counts in _FRAME_COUNTS
    ]
    forces[1][0, 0] = np.nan
    forces[2][1, 2] = np.inf
    frames = [_item(counts, 0.0, f) for counts, f in zip(_FRAME_COUNTS, forces)]

    finite = np.concatenate([f[np.isfinite(f)] for f in forces]).astype(np.float64)
    np.testing.assert_allclose(
        normalization.force_rms(frames), np.sqrt(np.mean(finite**2)), rtol=1e-12
    )

    with pytest.raises(ValueError, match="force"):
        normalization.force_rms(_frames())


def _config(shift, scale):
    return {
        "_type_map": TYPE_MAP,
        "_number_of_species": NUM_SPECIES,
        "shift": shift,
        "scale": scale,
        "use_species_wise_shift_scale": True,
    }


def _frames_with_forces():
    rng = np.random.default_rng(0)
    forces = [
        rng.normal(size=(counts.sum(), 3)).astype(np.float32)
        for counts in _FRAME_COUNTS
    ]
    frames = [
        _item(counts, counts @ _REFERENCE, f)
        for counts, f in zip(_FRAME_COUNTS, forces)
    ]
    finite = np.concatenate([f[np.isfinite(f)] for f in forces]).astype(np.float64)
    return frames, np.sqrt(np.mean(finite**2))


def test_symbolic_entries_without_training_set_fall_back_to_placeholders():
    config = _config("elemwise_reference_energies", "force_rms")

    resolved = normalization.resolve_normalization(config, None, ENERGY_KEY)

    assert resolved is not config
    assert resolved["shift"] == [0.0] * NUM_SPECIES
    assert resolved["scale"] == [1.0] * NUM_SPECIES
    assert config["shift"] == "elemwise_reference_energies"
    assert config["scale"] == "force_rms"


def test_symbolic_entries_are_resolved_from_the_training_set():
    frames, rms = _frames_with_forces()
    design = np.stack(_FRAME_COUNTS)
    target = np.array([counts @ _REFERENCE for counts in _FRAME_COUNTS])
    config = _config("elemwise_reference_energies", "force_rms")

    # A one-shot iterable: the entries are resolved in a single pass.
    resolved = normalization.resolve_normalization(config, iter(frames), ENERGY_KEY)

    assert resolved is not config
    np.testing.assert_allclose(
        resolved["shift"], _ridge_fit(design, target), rtol=1e-10
    )
    np.testing.assert_allclose(resolved["scale"], [rms] * NUM_SPECIES, rtol=1e-12)
    assert config["shift"] == "elemwise_reference_energies"
    assert config["scale"] == "force_rms"


def test_explicit_lists_and_arrays_pass_through_unchanged():
    shift = _REFERENCE.tolist()
    scale = np.full(NUM_SPECIES, 0.799)
    for scale_value in (scale, 0.799):
        config = _config(shift, scale_value)

        assert (
            normalization.resolve_normalization(config, _frames(), ENERGY_KEY) is config
        )
        assert config["shift"] is shift
        assert config["scale"] is scale_value

    config = _config(np.array(shift), scale)
    assert normalization.resolve_normalization(config, _frames(), ENERGY_KEY) is config


@pytest.mark.parametrize(
    "entry, value",
    [
        ("shift", "per_atom_energy_mean"),
        ("scale", "per_atom_energy_std"),
        ("scale", "elemwise_force_rms"),
        ("shift", "bogus"),
    ],
)
def test_other_symbolic_entries_are_rejected(entry, value):
    config = _config("elemwise_reference_energies", "force_rms")
    config[entry] = value
    with pytest.raises(ValueError, match=value):
        normalization.resolve_normalization(config, None, ENERGY_KEY)


def _model_config(**overrides):
    """The released config with a small backbone, so construction is fast."""
    with open(YAML) as f:
        config = dict(yaml.safe_load(f)["Model"]["__init_params__"]["config"])
    config.update(
        irreps_manual=["16x0e", "16x0e+8x1e", "16x0e"],
        inv_features=[16, 16],
        _type_map=TYPE_MAP,
        _number_of_species=NUM_SPECIES,
        shift=_REFERENCE.tolist(),
        scale=[0.799] * NUM_SPECIES,
    )
    config.update(overrides)
    return config


def _rescale(model):
    module = model.backbone.rescale_atomic_energy
    return module.shift.numpy(), module.scale.numpy()


def test_hienet_reads_the_species_map_from_the_vocabulary():
    config = _model_config(
        _type_map={1: 3, 8: 2, 13: 1, 26: 0},
        shift="elemwise_reference_energies",
        scale="force_rms",
    )

    model = HIENet(config, property_names=(ENERGY_KEY, "force"), vocab=VOCAB)

    assert model.type_map == TYPE_MAP
    shift, scale = _rescale(model)
    np.testing.assert_array_equal(shift, np.zeros(NUM_SPECIES, dtype=np.float32))
    np.testing.assert_array_equal(scale, np.ones(NUM_SPECIES, dtype=np.float32))
    assert config["_type_map"] == {1: 3, 8: 2, 13: 1, 26: 0}
    assert config["shift"] == "elemwise_reference_energies"


def test_hienet_resolves_symbolic_entries_from_the_training_set():
    frames, rms = _frames_with_forces()
    design = np.stack(_FRAME_COUNTS)
    target = np.array([counts @ _REFERENCE for counts in _FRAME_COUNTS])
    config = _model_config(shift="elemwise_reference_energies", scale="force_rms")

    model = HIENet(config, property_names=(ENERGY_KEY, "force"), train_dataset=frames)

    shift, scale = _rescale(model)
    np.testing.assert_allclose(shift, _ridge_fit(design, target), rtol=1e-5)
    np.testing.assert_allclose(scale, [rms] * NUM_SPECIES, rtol=1e-5)


def test_scalar_scale_expands_to_the_species_count_in_the_species_wise_branch():
    model = HIENet(
        _model_config(shift=-3.0, scale=0.799),
        property_names=(ENERGY_KEY, "force"),
    )
    shift, scale = _rescale(model)
    np.testing.assert_array_equal(shift, np.full(NUM_SPECIES, -3.0, dtype=np.float32))
    np.testing.assert_array_equal(scale, np.full(NUM_SPECIES, 0.799, dtype=np.float32))

    model = HIENet(
        _model_config(shift=0.0, scale=0.799, use_species_wise_shift_scale=False),
        property_names=(ENERGY_KEY, "force"),
    )
    _, scale = _rescale(model)
    assert scale.shape == (1,)
    assert scale[0] == np.float32(0.799)


def test_symbolic_entries_in_the_scalar_rescale_branch():
    # Without the species-wise rescale a single value is expected, so force_rms
    # resolves to a number; the per-species reference energies do not apply.
    frames, rms = _frames_with_forces()
    config = _model_config(
        shift=-3.0, scale="force_rms", use_species_wise_shift_scale=False
    )

    _, scale = _rescale(
        HIENet(config, property_names=(ENERGY_KEY, "force"), train_dataset=frames)
    )
    assert scale.shape == (1,)
    assert scale[0] == pytest.approx(rms, rel=1e-5)

    config = _model_config(
        shift="elemwise_reference_energies",
        scale=0.799,
        use_species_wise_shift_scale=False,
    )
    with pytest.raises(ValueError, match="use_species_wise_shift_scale"):
        HIENet(config, property_names=(ENERGY_KEY, "force"))


def test_energy_prediction_is_mirrored_under_its_label_key():
    # The trainer pairs a prediction with its label by key. MPtrj names the
    # energy label uncorrected_total_energy while the model predicts energy.
    # A scalar label holds one value per frame, so the mirror follows the
    # (num_graphs, 1) layout; predict() keeps the canonical keys only.
    graph = HIENetGraphConverter(cutoff=5.0)(bulk("Al", "fcc", a=4.05, cubic=True))
    config = _model_config()
    model = HIENet(config, property_names=(ENERGY_KEY, "force", "stress"))

    # forward() is how the trainer calls the model; predict() is the inference
    # API. eval() keeps the dropout masks from differing between the two calls.
    model.eval()
    trained = model({"graph": graph})["pred_dict"]
    predicted = model.predict([graph])[0]

    assert tuple(trained[ENERGY_KEY].shape) == (1, 1)
    assert tuple(trained["energy"].shape) == (1,)
    np.testing.assert_array_equal(
        trained[ENERGY_KEY], predicted["energy"].reshape(1, 1)
    )
    assert set(trained) == {"energy", ENERGY_KEY, "force", "stress"}
    assert set(predicted) == {"energy", "force", "stress"}
    assert set(HIENet(config).predict([graph])[0]) == {"energy", "force", "stress"}


def test_eager_fallback_marker_is_not_persisted():
    model = HIENet(_model_config(), property_names=(ENERGY_KEY, "force"))
    assert model._eager_fallback_marker.numel() == 0
    assert "_eager_fallback_marker" not in model.state_dict()
