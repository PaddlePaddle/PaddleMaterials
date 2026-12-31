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

"""Offline CINN cases. Only the worker imports Paddle and constructs graphs."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

BATCH_SIZE = 2
NUM_ATOMS = 8
CRYSTAL_DENOISERS = ("diffcsp", "mattergen")
DIFFUSION = (*CRYSTAL_DENOISERS, "diffnmr")
CASES = (
    "megnet",
    "comformer",
    "dimenetpp",
    "dimenetpp_molecule",
    "spherenet",
    "spherenet_force",
    "chgnet",
    "mattersim",
    "sfin",
    *DIFFUSION,
)
FORCE_CASES = ("spherenet_force", "chgnet", "mattersim")
PROPERTY = "formation_energy_per_atom"

DIFFCSP_STEPS = 1000
DIFFNMR_STEPS = 500
NMR_H_LENGTH = 20
NMR_C_LENGTH = 75
# Zero is reserved for padding in the three categorical proton peak features.
NMR_PEAK_VOCAB = {"peakwidth": 4, "split": 8, "integral": 10}

# Tuple order returned by GemNetT.generate_interaction_graph.
MATTERGEN_GRAPH_FIELDS = (
    "edge_index",
    "neighbors",
    "D_st",
    "V_st",
    "id_swap",
    "id3_ba",
    "id3_ca",
    "id3_ragged_idx",
    "cell_offsets",
)


def boundaries(case):
    if case == "diffnmr":
        return ("spectrum_encoder", "denoise_step")
    if case in CRYSTAL_DENOISERS:
        return ("denoise_step",)
    return ("forward",)


def build_model(case, backend):
    from ppmat import models

    # Force differentiation must stay within a single AST program.
    runtime = {
        "execution_backend": backend,
        "runtime_options": {
            "cinn": {"full_graph": case in FORCE_CASES or case == "sfin"}
        },
    }
    if case == "megnet":
        return models.MEGNetPlus(**runtime)
    if case == "comformer":
        return models.iComformer(**runtime)
    if case in ("dimenetpp", "dimenetpp_molecule"):
        return models.DimeNetPlusPlus(
            out_channels=1,
            cutoff=5.0,
            readout="sum" if case == "dimenetpp_molecule" else "mean",
            property_names="energy" if case == "dimenetpp_molecule" else PROPERTY,
            **runtime,
        )
    if case in ("spherenet", "spherenet_force"):
        return models.SphereNet(
            num_spherical=3,
            derivative_properties=("force",) if case == "spherenet_force" else (),
            **runtime,
        )
    if case == "chgnet":
        return models.CHGNet(composition_model=None, **runtime)
    if case == "mattersim":
        return models.M3GNet(
            num_blocks=3,
            stress_key=None,
            loss_weights_dict={"energy": 1.0, "force": 1.0},
            **runtime,
        )
    if case == "sfin":
        return models.SFIN(**runtime)
    if case == "diffcsp":
        # The benchmark supplies x_t directly. No scheduler or sampled sigma
        # normalization table is needed by the decoder.
        return models.DiffCSP(
            decoder_cfg={"ln": True, "num_freqs": 32},
            num_train_timesteps=DIFFCSP_STEPS,
            lattice_noise_scheduler_cfg=None,
            coord_noise_scheduler_cfg=None,
            **runtime,
        )
    if case == "mattergen":
        width = 64
        return models.MatterGen(
            decoder_cfg={
                "hidden_dim": width,
                "gemnet_cfg": {
                    "num_targets": 1,
                    "latent_dim": width,
                    "atom_embedding_cfg": {"emb_size": width, "with_mask_type": True},
                    "emb_size_atom": width,
                    "emb_size_edge": width,
                    "emb_size_trip": 16,
                    "emb_size_bil_trip": 16,
                    "num_blocks": 2,
                    "cutoff": 4.5,
                    "max_neighbors": 16,
                    "otf_graph": True,
                },
            },
            # The inputs already represent x_t, so no corruption schedulers run.
            lattice_noise_scheduler_cfg=None,
            coord_noise_scheduler_cfg=None,
            **runtime,
        )
    if case == "diffnmr":
        return models.DiffNMR(**diffnmr_config(), **runtime)
    raise ValueError(f"Unknown case: {case}")


def diffnmr_config():
    # Match the C, N, O, F subset of the heavy-atom vocabulary. Only the
    # dimensions and molecular feature metadata are needed for uniform noise.
    infos = SimpleNamespace(
        num_atom_types=4,
        edge_types=np.ones(5),
        remove_h=True,
        valencies=[4, 3, 2, 1],
        atom_weights={0: 12, 1: 14, 2: 16, 3: 19},
        max_weight=564,
        nodes_dist=None,
        seq_len_H1=NMR_H_LENGTH,
        seq_len_C13=NMR_C_LENGTH,
    )
    return dict(
        encoder_cfg=dict(
            pretrained_path=None,
            dim_enc_H=128,
            dimff_enc_H=256,
            dim_enc_C=64,
            dimff_enc_C=128,
            ffn_hidden=512,
            n_head=4,
            n_layers=1,
            drop_prob=0.0,
        ),
        decoder_cfg=dict(
            pretrained_path=None,
            num_layers=2,
            hidden_mlp_dims=dict(X=64, E=32, y=64),
            hidden_dims=dict(dx=64, de=32, dy=64, n_head=4, dim_ffX=128, dim_ffE=64),
        ),
        diffmodel_cfg=dict(
            diffusion_steps=DIFFNMR_STEPS,
            diffusion_noise_schedule="cosine",
            transition="uniform",
            conditdim=512,
            lambda_train=[5, 0],
        ),
        dataset_infos=infos,
        vocab={key: {"num_embeddings": n} for key, n in NMR_PEAK_VOCAB.items()},
    )


def _grid(num_atoms):
    side = int(np.ceil(np.cbrt(num_atoms)))
    sites = np.indices((side,) * 3).reshape(3, -1).T[:num_atoms] + 0.5
    return side, sites


def _crystal_step(case, rng, batch_size, num_atoms):
    """Construct a fixed noisy state and synthetic targets for a decoder step."""
    side, sites = _grid(num_atoms)
    n = batch_size * num_atoms
    levels = rng.uniform(0.05, 0.95, batch_size).astype("float32")
    # Bound the perturbations to keep the cell invertible and sites separated.
    displacement = rng.uniform(-1, 1, (batch_size, num_atoms, 3)).astype("float32")
    strain = rng.uniform(-1, 1, (batch_size, 3, 3)).astype("float32")
    strain = (strain + strain.transpose(0, 2, 1)) * 0.5
    coords = (sites + 0.25 * levels[:, None, None] * displacement) / side
    cell = (
        2.45 * side * np.eye(3, dtype=np.float32) + 0.3 * levels[:, None, None] * strain
    )
    atoms = rng.choice([3, 8, 12, 14, 25, 26], size=n)
    batch = {
        "num_atoms": np.full(batch_size, num_atoms, dtype=np.int64),
        "batch": np.repeat(np.arange(batch_size, dtype=np.int64), num_atoms),
        "atom_types": atoms,
        "frac_coords": coords.reshape(n, 3).astype("float32"),
        "lattice": cell,
        "target_frac_coords": displacement.reshape(n, 3),
        "target_lattice": strain,
    }
    if case == "diffcsp":
        batch["times"] = (levels * DIFFCSP_STEPS).astype("int64")
    else:
        from ppmat.models.mattergen.globals import MAX_ATOMIC_NUM

        # MatterGen predicts scores pointing back toward the unperturbed cell.
        batch["target_frac_coords"] = -batch["target_frac_coords"]
        batch["target_lattice"] = -strain
        batch["times"] = levels
        batch["target_atom_types"] = atoms - 1
        # Leave both visible and masked species in each crystal.
        order = rng.random((batch_size, num_atoms)).argsort(axis=1)
        counts = np.clip(np.rint(levels * num_atoms), 1, num_atoms - 1)
        atoms[(order < counts[:, None]).reshape(-1)] = MAX_ATOMIC_NUM + 1
    return batch


def _diffnmr_batch(rng, batch_size, num_atoms):
    from ppmat.schedulers.scheduling_diffnmr import cosine_beta_schedule_discrete

    h_count = rng.integers(1, NMR_H_LENGTH + 1, size=batch_size)
    c_count = rng.integers(1, min(NMR_C_LENGTH, num_atoms) + 1, size=batch_size)
    h = np.zeros((batch_size, NMR_H_LENGTH, 10), dtype=np.float32)
    h[..., 0] = rng.uniform(-1, 10, h.shape[:2])
    for column, size in enumerate(NMR_PEAK_VOCAB.values(), start=1):
        h[..., column] = rng.integers(1, size, h.shape[:2])
    h[..., 4:] = rng.uniform(0, 26, h[..., 4:].shape)
    h[np.arange(NMR_H_LENGTH) >= h_count[:, None]] = 0
    c = rng.uniform(-15, 229, (batch_size, NMR_C_LENGTH)).astype("float32")
    c[np.arange(NMR_C_LENGTH) >= c_count[:, None]] = 0

    # Synthetic chains alternate between full length and one padded atom.
    lengths = num_atoms - np.arange(batch_size) % 2
    mask = np.arange(num_atoms) < lengths[:, None]
    pairs = mask[:, :, None] & mask[:, None, :] & ~np.eye(num_atoms, dtype=bool)
    atoms = rng.integers(0, 3, size=mask.shape)
    atoms[:, 0] = rng.integers(0, 4, size=batch_size)
    bonds = np.broadcast_to(np.eye(num_atoms, k=1, dtype=np.int64), pairs.shape)

    # A uniform discrete transition keeps the original class with probability
    # alpha_bar and otherwise resamples it. Mirror the upper triangle so that
    # both directions of each bond receive the same noise.
    steps = rng.integers(1, DIFFNMR_STEPS + 1, size=(batch_size, 1))
    betas = cosine_beta_schedule_discrete(DIFFNMR_STEPS)
    keep = np.cumprod(1 - betas.clip(0, 0.9999))[steps]
    noisy_atoms = np.where(
        rng.random(mask.shape) < keep, atoms, rng.integers(4, size=mask.shape)
    )
    noisy_bonds = np.where(
        rng.random(pairs.shape) < keep[..., None],
        bonds,
        rng.integers(5, size=pairs.shape),
    )

    def nodes(ids):
        return np.eye(4, dtype=np.float32)[ids] * mask[..., None]

    def edges(ids):
        upper = np.triu(ids, k=1)
        return (
            np.eye(5, dtype=np.float32)[upper + upper.transpose(0, 2, 1)]
            * pairs[..., None]
        )

    return {
        "H_nmr": h,
        "num_H_peak": h_count,
        "C_nmr": c,
        "num_C_peak": c_count,
        "node_mask": mask,
        "t": steps.astype("float32") / DIFFNMR_STEPS,
        "X_t": nodes(noisy_atoms),
        "E_t": edges(noisy_bonds),
        "true_X": nodes(atoms),
        "true_E": edges(bonds),
    }


def build_batch(case, seed, batch_size, num_atoms):
    """Return a NumPy-backed batch, including labels and any input graph."""
    rng = np.random.default_rng(seed)
    if case == "diffnmr":
        return _diffnmr_batch(rng, batch_size, num_atoms)
    if case in CRYSTAL_DENOISERS:
        return _crystal_step(case, rng, batch_size, num_atoms)
    if case == "sfin":
        clean = rng.random((batch_size, 1, 64, 64), dtype=np.float32)
        noise = rng.normal(0, 0.1, clean.shape).astype("float32")
        return {"noisy": (clean + noise).clip(0, 1), "gt_enhance": clean}

    from pymatgen.core import Structure

    from ppmat import models
    from ppmat.datasets.collate_fn import DefaultCollator
    from ppmat.datasets.collate_fn import RadiusGraphCollator

    molecular = case in ("dimenetpp_molecule", "spherenet", "spherenet_force")
    if molecular:
        converter = models.RadiusGraphConverter(cutoff=5.0, return_triplet_indices=True)
        collate = RadiusGraphCollator()
        target = "energy"
    else:
        converter = {
            "megnet": models.FindPointsInSpheres,
            "comformer": models.ComformerGraphConverter,
            "dimenetpp": models.FindPointsInSpheres,
            "chgnet": models.CHGNetGraphConverter,
            "mattersim": models.M3GNetGraphConvertor,
        }[case](num_cpus=1)
        collate = DefaultCollator()
        target = {"chgnet": "energy_per_atom", "mattersim": "energy"}.get(
            case, PROPERTY
        )

    # Jitter separated sites to keep a minimum distance and break symmetries.
    # Keep the spacing below the cutoff so every atom has a neighbor.
    side, sites = _grid(num_atoms)
    samples = []
    for _ in range(batch_size):
        coords = sites + rng.uniform(-0.1, 0.1, sites.shape)
        if molecular:
            numbers = rng.choice([1, 6, 7, 8, 9], size=num_atoms)
            graph = converter.from_arrays(numbers, coords * 1.8)
        else:
            numbers = rng.choice([3, 8, 12, 14, 25, 26], size=num_atoms)
            lattice = np.diag(rng.uniform(2.35, 2.55, 3) * side)
            graph = converter(Structure(lattice, numbers, coords / side))
        samples.append(
            {"graph": graph, target: rng.standard_normal(1, dtype=np.float32)}
        )
    batch = collate(samples)
    if case in FORCE_CASES:
        batch["force"] = rng.standard_normal(
            (batch_size * num_atoms, 3), dtype=np.float32
        )
    if case == "chgnet":
        stress = rng.standard_normal((batch_size, 3, 3), dtype=np.float32)
        batch["stress"] = (stress + stress.transpose(0, 2, 1)) * 0.5
        batch["magmom"] = rng.random((batch_size * num_atoms, 1), dtype=np.float32)
    return batch


def precompute(case, model, batch):
    """Persist graph topology and molecular features once for both workers."""
    import paddle

    if case not in DIFFUSION:
        return
    inputs = {key: paddle.to_tensor(value) for key, value in batch.items()}
    if case == "diffcsp":
        edges, frac_diff = model.decoder.gen_edges(
            inputs["num_atoms"], inputs["frac_coords"]
        )
        extra = {
            "time_embedding": model.time_embedding(inputs["times"]),
            "edges": edges,
            "frac_diff": frac_diff,
        }
    elif case == "mattergen":
        graph = model.model.build_interaction_graph(inputs)
        extra = dict(zip(MATTERGEN_GRAPH_FIELDS, graph, strict=True))
    elif case == "diffnmr":
        from ppmat.schedulers.scheduling_diffnmr import compute_extra_data

        y = paddle.zeros([inputs["X_t"].shape[0], 0], dtype="float32")
        features = compute_extra_data(model, {**inputs, "y_t": y})
        extra = {
            "input_X": paddle.concat([inputs["X_t"], features.X], axis=-1),
            "input_y": features.y,
            "true_y": y,
        }
    batch.update({key: value.numpy() for key, value in extra.items()})


def prepare_batch(case, batch):
    """Restore positional arguments once, before timing the denoiser."""
    if case == "diffcsp":
        # DiffCSP's decoder takes zero-based species IDs.
        batch["denoiser_inputs"] = (
            batch["time_embedding"],
            batch["atom_types"] - 1,
            batch["frac_coords"],
            batch["lattice"],
            batch["num_atoms"],
            batch["batch"],
            batch["edges"],
            batch["frac_diff"],
        )
    elif case == "mattergen":
        structure = {
            key: batch[key]
            for key in ("num_atoms", "batch", "atom_types", "frac_coords", "lattice")
        }
        graph = tuple(batch[key] for key in MATTERGEN_GRAPH_FIELDS)
        batch["denoiser_inputs"] = (structure, batch["times"], graph)
    return batch


def _denoise_crystal(case, model, batch):
    inputs = batch["denoiser_inputs"]
    if case == "diffcsp":
        lattice, coords = model._runtime_decode(*inputs)
        return {"lattice": lattice, "frac_coords": coords}
    return model._runtime_denoise(*inputs)


def _denoise_diffnmr(model, batch):
    import paddle

    peaks = [batch[k] for k in ("H_nmr", "num_H_peak", "C_nmr", "num_C_peak")]
    spectrum, _ = model.run_encoder(peaks)
    condition = paddle.concat([batch["input_y"], spectrum], axis=-1)
    pred = model.run_decoder(
        batch["input_X"], batch["E_t"], condition, batch["node_mask"]
    )
    return spectrum, pred


def training_loss(case, model, batch):
    import paddle.nn.functional as F

    if case == "diffnmr":
        _, pred = _denoise_diffnmr(model, batch)
        return model.train_loss(
            masked_pred_X=pred.X,
            masked_pred_E=pred.E,
            pred_y=pred.y,
            true_X=batch["true_X"],
            true_E=batch["true_E"],
            true_y=batch["true_y"],
        )["loss"]
    if case in CRYSTAL_DENOISERS:
        # Exercise every output head without resampling inside model.forward.
        pred = _denoise_crystal(case, model, batch)
        loss = F.mse_loss(pred["frac_coords"], batch["target_frac_coords"])
        loss += F.mse_loss(pred["lattice"], batch["target_lattice"])
        if case == "mattergen":
            loss += F.cross_entropy(pred["atom_types"], batch["target_atom_types"])
        return loss
    return model(batch)["loss_dict"]["loss"]


def prepare_training(case):
    """Match the prim settings in the interatomic potential training configs."""
    from ppmat.utils.eager_comp_setting import setting_eager_mode

    if case == "chgnet":
        setting_eager_mode(
            white_list=["concat_grad", "gather_grad", "layer_norm_grad", "split_grad"]
        )
    elif case == "mattersim":
        setting_eager_mode(white_list=["stack_grad", "assign_grad"])


def predict(case, model, batch):
    import paddle

    if case in FORCE_CASES:
        # Computing forces takes a gradient even during evaluation.
        return model(batch, return_loss=False)["pred_dict"]
    with paddle.no_grad():
        if case in CRYSTAL_DENOISERS:
            return _denoise_crystal(case, model, batch)
        if case == "diffnmr":
            spectrum, pred = _denoise_diffnmr(model, batch)
            return {"spectrum": spectrum, "X": pred.X, "E": pred.E}
        if case == "sfin":
            return {model.target_name: model(batch[model.input_name])}
        return model(batch, return_loss=False)["pred_dict"]
