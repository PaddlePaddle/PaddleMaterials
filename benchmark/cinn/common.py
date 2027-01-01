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

"""Shared registry coverage and execution policy for CINN benchmarks.

The catalogue reads the registry's literal data without importing GPU model
implementations. Listing and planning retain the same production registry while
remaining available on a CPU-only host. Config paths here supply training/eval
workflow settings; a registered worker must load its model and checkpoint from
the corresponding production model package, rather than assume this local YAML
has the packaged model's architecture or parameters.
"""

from __future__ import annotations

import ast
from collections.abc import Mapping
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CINN_SUPPORTED_PREFIXES = (
    "chgnet_",
    "comformer_",
    "diffcsp_",
    "diffnmr_",
    "dimenetpp_",
    "mattergen_",
    "mattersim_",
    "gegnn_",
    "megnet_",
    "sfin_",
    "spherenet_",
)

# These force/stress workflows differentiate inside the compiled boundary.
# SOT can split paddle.grad from its input, so the existing qualified path is AST.
MLIP_PREFIXES = ("mattersim_", "chgnet_", "spherenet_md17_")
FULL_GRAPH_PREFIXES = (*MLIP_PREFIXES, "gegnn_")
FULL_GRAPH_OPTION = "Execution.__init_params__.full_graph"

_CONFIG_DIRECTORIES = {
    "chgnet": "interatomic_potentials/configs/chgnet",
    "comformer": "property_prediction/configs/comformer",
    "diffcsp": "structure_generation/configs/diffcsp",
    "diffnmr": "spectrum_elucidation/configs/diffnmr",
    "dimenetpp": "property_prediction/configs/dimenet++",
    "mattergen": "structure_generation/configs/mattergen",
    "mattersim": "interatomic_potentials/configs/mattersim",
    "gegnn": "property_prediction/configs/gegnn",
    "megnet": "property_prediction/configs/megnet",
    "sfin": "spectrum_enhancement/configs/sfin",
    "spherenet": "property_prediction/configs/spherenet",
}

# The aliases identify the matching training workflow, never a substitute
# checkpoint. In particular MatterSim's shorter model-only YAML has no Dataset.
_CONFIG_STEMS = {
    "gegnn_binary_activity_1edge": "gegnn_binary_activity",
    "comformer_jarvis_dft_2d_e_form": "comformer_jarvis_dft_2d_train_e_form",
    "comformer_jarvis_dft_3d_e_form": "comformer_jarvis_dft_3d_train_e_form",
    "comformer_jarvis_alex_pbe_2d_all_e_form": (
        "comformer_jarvis_alex_pbe_2d_train_e_form"
    ),
    "diffnmr_msdnmr_nless15": "DiffNMR",
    "mattersim_1M": "mattersim_1M_high_level_water",
    "mattersim_5M": "mattersim_5M_high_level_water",
}


def load_model_registry(root: Path = ROOT) -> dict[str, str]:
    """Read the actual production registry, without executing its model imports.

    Fail explicitly if registration stops being a literal mapping. Falling back
    to a stale copied list would incorrectly report complete model coverage.
    """
    path = Path(root) / "ppmat/models/__init__.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
        else:
            continue
        if any(isinstance(t, ast.Name) and t.id == "MODEL_REGISTRY" for t in targets):
            try:
                registry = ast.literal_eval(node.value)
            except (ValueError, TypeError) as error:
                raise ValueError("MODEL_REGISTRY must be a literal mapping") from error
            if not isinstance(registry, dict) or not all(
                isinstance(key, str) and isinstance(value, str)
                for key, value in registry.items()
            ):
                raise ValueError("MODEL_REGISTRY must be a literal string mapping")
            return registry
    raise ValueError(f"No literal MODEL_REGISTRY found in {path}")


def supported_models(
    registry: Mapping[str, str] | None = None, *, root: Path = ROOT
) -> list[str]:
    """Return every registered weight with the existing qualified CINN path."""
    if registry is None:
        registry = load_model_registry(root)
    return sorted(name for name in registry if name.startswith(CINN_SUPPORTED_PREFIXES))


def requires_full_graph(model_name: str) -> bool:
    """Return the existing model-family AST default shared by both entry points."""
    return model_name.startswith(FULL_GRAPH_PREFIXES)


def default_weights_name(model_name: str) -> str | None:
    """Match the registered prediction workflow's checkpoint selection exactly."""
    return "best.pdparams" if model_name == "diffnmr_msdnmr_nless15" else None


def mlip_train_overrides(registered_model, mode, capture, overrides):
    """Select capture only for registered force/stress training pairs."""
    if (
        not capture
        or not registered_model
        or mode != "train"
        or not registered_model.startswith(MLIP_PREFIXES)
    ):
        return list(overrides)
    value = "true" if capture == "ast" else "false"
    for setting in overrides:
        key, _, explicit = setting.partition("=")
        key = key.strip()
        if key == FULL_GRAPH_OPTION and explicit.strip().lower() == value:
            continue
        if key in {"Execution", "Execution.__init_params__", FULL_GRAPH_OPTION}:
            raise ValueError(
                f"--mlip-train-capture {capture} sets {FULL_GRAPH_OPTION}={value}; "
                f"remove the overlapping override {setting!r}"
            )
    return [*overrides, f"{FULL_GRAPH_OPTION}={value}"]


def execution_overrides(
    model_name: str, backend: str, overrides: Sequence[str] = ()
) -> list[str]:
    """Apply the qualified capture default and preserve explicit caller choices.

    The requested backend stays authoritative. Capture defaults precede caller
    settings, including parent-map overrides, so experiments can override AST or
    dynamic shape deliberately. Eager retains the original no-AST-injection path.
    """
    if backend not in {"eager", "cinn"}:
        raise ValueError(f"Unsupported benchmark execution backend: {backend}")
    values = list(overrides)
    explicit_capture = any(
        item.partition("=")[0].strip()
        in {"Execution", "Execution.__init_params__", FULL_GRAPH_OPTION}
        for item in values
    )
    if backend == "cinn" and requires_full_graph(model_name) and not explicit_capture:
        values.insert(0, f"{FULL_GRAPH_OPTION}=true")
    values.append(f"Execution.backend={backend}")
    return values


def training_config(model_name: str, *, root: Path = ROOT) -> str | None:
    """Return only the exact checked-in training workflow for this weight."""
    family = model_name.partition("_")[0]
    directory = _CONFIG_DIRECTORIES.get(family)
    if directory is None:
        return None
    if model_name.startswith("spherenet_md17_"):
        directory = "interatomic_potentials/configs/spherenet"
    stem = _CONFIG_STEMS.get(model_name, model_name)
    if model_name.startswith("dimenetpp_"):
        stem = "dimenet++_" + model_name.removeprefix("dimenetpp_")
    candidates = [
        Path(root) / directory / (stem + suffix) for suffix in (".yaml", ".yml")
    ]
    matches = [path for path in candidates if path.is_file()]
    if len(matches) > 1:
        raise ValueError(f"Ambiguous training YAML for {model_name}: {matches}")
    return str(matches[0].resolve()) if matches else None


def enumerate_registered_cases(
    registry: Mapping[str, str] | None = None, *, root: Path = ROOT
) -> list[dict]:
    """Keep all qualified weights and both modes, even with missing local YAML.

    Missing labels, workflow configuration, or metric are explicit worker/report
    outcomes. None of them is a reason to remove a registered weight from the
    coverage plan. The package may itself supply a missing local workflow.
    """
    return [
        {
            "name": name,
            "registered_model": name,
            **({"eval_split": "test"} if name == "gegnn_binary_activity_3edge" else {}),
            "config": training_config(name, root=root),
            "overrides": [],
            "modes": ["infer"]
            if name.startswith("mattergen_ml2ddb")
            else ["train", "infer"],
            "weights_name": default_weights_name(name),
            **(
                {"inference_scope": "sampling_only"}
                if name.startswith("mattergen_ml2ddb")
                else {}
            ),
        }
        for name in supported_models(registry, root=root)
    ]
