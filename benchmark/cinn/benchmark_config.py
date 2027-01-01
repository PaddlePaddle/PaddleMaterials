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

"""Benchmark one YAML workflow using the production Trainer loops.

Paddle imports are lazy so the launcher, report and orchestration tests can run
on a machine without CUDA or Paddle.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import numbers
import os
import statistics
import subprocess
import time
import traceback
from collections.abc import Mapping
from contextlib import contextmanager
from pathlib import Path

if __package__:
    from . import common
    from .accuracy_report import SCHEMA_VERSION
    from .package_cache import configure_package_cache
else:
    import common
    from accuracy_report import SCHEMA_VERSION
    from package_cache import configure_package_cache

ROOT = Path(__file__).resolve().parents[2]


class BenchmarkUnconfigured(ValueError):
    """A selected registry entry lacks a labelled workflow or dataset."""


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_registered_package(model_name):
    """Use the same package resolver as registered Predictor/Sampler loading."""
    from omegaconf import OmegaConf

    from ppmat.models import MODEL_REGISTRY
    from ppmat.utils import download
    from ppmat.utils.model_package import get_model_config_path
    from ppmat.utils.model_package import resolve_model_package_dir

    extracted = download.get_weights_path_from_url(MODEL_REGISTRY[model_name])
    directory = Path(resolve_model_package_dir(model_name, extracted))
    path = Path(get_model_config_path(model_name, str(directory)))
    config = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    return config, directory, path


def merge_workflow_fallback(fallback, packaged):
    """Complete missing workflow settings without mixing different components."""
    if not isinstance(fallback, Mapping) or not isinstance(packaged, Mapping):
        return copy.deepcopy(packaged)
    if (
        fallback.get("__class_name__")
        and packaged.get("__class_name__")
        and fallback["__class_name__"] != packaged["__class_name__"]
    ):
        return copy.deepcopy(packaged)
    merged = copy.deepcopy(fallback)
    for key, value in packaged.items():
        merged[key] = (
            merge_workflow_fallback(merged[key], value)
            if key in merged
            else copy.deepcopy(value)
        )
    return merged


def load_benchmark_config(request, provenance=None, *, package_resolver=None):
    """Attach labelled workflow settings without replacing the package model.

    Package sections remain authoritative. The local YAML may fill/complete the
    Dataset, Trainer, Optimizer and Metric sections needed by Trainer. Registered
    architecture, normalization, vocabulary and CLIP configuration are always
    read from the actual registered package, never a representative model YAML.
    """
    from omegaconf import OmegaConf

    provenance = provenance if provenance is not None else {}
    fallback = (
        OmegaConf.to_container(OmegaConf.load(request["config"]), resolve=True)
        if request.get("config")
        else {}
    )
    model_name = request.get("registered_model")
    overrides = list(request.get("overrides", []))
    if not model_name:
        if not fallback:
            raise BenchmarkUnconfigured("No workflow config was provided")
        merged = OmegaConf.merge(fallback, OmegaConf.from_dotlist(overrides))
        return OmegaConf.to_container(merged, resolve=True), None

    if request.get("checkpoint"):
        raise ValueError(
            "Registered entries load their package checkpoint; "
            "select weights_name instead of replacing checkpoint"
        )
    for item in overrides:
        key = item.split("=", 1)[0]
        if key.split(".", 1)[0] in {"Model", "Vocabulary", "CLIP"} and not (
            key.endswith(".pretrained_path") or key.endswith(".pretrained_model_path")
        ):
            raise ValueError(
                f"Registered model architecture override is unsupported: {key}; "
                "only dependency checkpoint path remapping is allowed"
            )

    resolver = package_resolver or resolve_registered_package
    package, directory, path = resolver(model_name)
    directory, path = Path(directory), Path(path)
    if not package.get("Model"):
        raise ValueError(f"Registered package {model_name} has no Model section")
    for item in overrides:
        key = item.split("=", 1)[0]
        if key.split(".", 1)[0] not in {"Model", "Vocabulary", "CLIP"}:
            continue
        value = package
        for part in key.split("."):
            if not isinstance(value, Mapping) or part not in value:
                raise ValueError(
                    f"Dependency path override is absent from registered package: {key}"
                )
            value = value[part]
    provenance.update(
        registered_model=model_name,
        package_directory=str(directory),
        package_config=str(path),
        package_config_hash=file_sha256(path),
    )
    config = copy.deepcopy(package)
    for section in ("Dataset", "Trainer", "Optimizer", "Metric", "Sample"):
        if fallback.get(section):
            config[section] = merge_workflow_fallback(
                fallback[section], config.get(section) or {}
            )
    # The released GE-GNN packages predate the pre-split BinaryActivityDataset.
    if model_name.startswith("gegnn_") and fallback.get("Dataset"):
        config["Dataset"] = fallback["Dataset"]
    # Metric workflows evolve independently from registered model packages.
    # Replace the component, so an old CSPMetric argument cannot leak into SUMMetric.
    if (fallback.get("Sample") or {}).get("metrics"):
        config["Sample"]["metrics"] = copy.deepcopy(fallback["Sample"]["metrics"])

    # Resolve the same compiler defaults for eager/CINN so configuration hashes
    # differ only when the actual workload differs, not by backend selection.
    overrides = [
        item
        for item in common.execution_overrides(model_name, "cinn", overrides)
        if item.split("=", 1)[0] != "Execution.backend"
    ]
    config = OmegaConf.to_container(
        OmegaConf.merge(config, OmegaConf.from_dotlist(overrides)), resolve=True
    )
    if config["Model"]["__class_name__"] == "DiffNMR":
        from ppmat.sampler import MolecularSampler

        MolecularSampler._resolve_package_paths(
            config, config_base_dir=str(directory), checkpoint_dir=None
        )
    if request.get("inference_scope") == "sampling_only":
        if request["mode"] != "infer" or not (
            config.get("Sample") or request.get("sampling_fixture")
        ):
            raise BenchmarkUnconfigured("Sampling-only inference requires Sample")
        return config, directory
    if not config.get("Dataset"):
        raise BenchmarkUnconfigured(
            f"{model_name}: package and local configuration have no Dataset"
        )
    if not config.get("Trainer"):
        raise BenchmarkUnconfigured(
            f"{model_name}: package and local configuration have no Trainer"
        )
    train_mode = request["mode"] == "train"
    if train_mode and not config.get("Optimizer"):
        raise BenchmarkUnconfigured(f"{model_name}: training requires Optimizer")
    if not train_mode and not (
        config.get("Metric") or (config.get("Sample") or {}).get("metrics")
    ):
        raise BenchmarkUnconfigured(
            f"{model_name}: labelled inference requires configured Metric"
        )
    if "eval_with_no_grad" in (config.get("Predict") or {}):
        config["Trainer"]["eval_with_no_grad"] = config["Predict"]["eval_with_no_grad"]
    config["Trainer"].update(
        pretrained_model_path=None,
        pretrained_weight_name=None,
    )
    return config, directory


def isolate_registered_dataset_caches(config, request, output):
    """Keep default dataset caches private while preserving explicit overrides."""
    if not request.get("registered_model"):
        return

    from omegaconf import OmegaConf

    explicit = OmegaConf.to_container(
        OmegaConf.from_dotlist(request.get("overrides") or []), resolve=False
    )
    cache_root = Path(output).parent / "dataset_cache"

    def visit(node, path, options):
        if isinstance(node, Mapping):
            if str(node.get("__class_name__", "")).endswith("Dataset"):
                if node["__class_name__"] == "NumAtomsCrystalDataset":
                    return
                selected = (
                    options.get("__init_params__")
                    if isinstance(options, Mapping)
                    else None
                )
                if not isinstance(selected, Mapping) or "cache_path" not in selected:
                    if node.get("__init_params__") is None:
                        node["__init_params__"] = {}
                    node["__init_params__"]["cache_path"] = str(
                        cache_root.joinpath(*path)
                    )
            for key, child in node.items():
                visit(
                    child,
                    (*path, str(key)),
                    options.get(key) if isinstance(options, Mapping) else None,
                )
        elif isinstance(node, list):
            for index, child in enumerate(node):
                visit(
                    child,
                    (*path, str(index)),
                    options[index]
                    if isinstance(options, list) and index < len(options)
                    else None,
                )

    visit(config.get("Dataset"), ("Dataset",), explicit.get("Dataset"))
    visit(
        (config.get("Sample") or {}).get("data"),
        ("Sample", "data"),
        (explicit.get("Sample") or {}).get("data"),
    )


def load_registered_checkpoint(
    model, directory, weights_name=None, *, save_load_module=None
):
    """Load with production priority and observe its actual selected file.

    Each benchmark worker is an isolated process. This scoped observer wraps
    only the terminal file loader while the authoritative load_pretrain chooses
    best/latest/epoch/custom weights; it never reimplements that priority.
    """
    if save_load_module is None:
        from ppmat.utils import save_load as save_load_module

    selected = []
    original = save_load_module._load_pretrain_from_path

    def observe(path, loaded_model):
        original(path, loaded_model)
        selected.append(Path(f"{path}.pdparams"))

    save_load_module._load_pretrain_from_path = observe
    try:
        save_load_module.load_pretrain(model, str(directory), weights_name)
    finally:
        save_load_module._load_pretrain_from_path = original
    if len(selected) != 1:
        raise RuntimeError("Could not identify the registered checkpoint loaded")
    return {
        "checkpoint_path": str(selected[0]),
        "checkpoint_hash": file_sha256(selected[0]),
    }


def preflight_local_dataset(dataset_config, description):
    """Avoid constructors that download raw datasets when local input is absent.

    The labelled datasets used by the registered catalogue take their raw input
    in dataset.__init_params__.path. Cache/statistics directories are outputs and
    intentionally are not checked here. An unused MSDnmrDataset datadir kwarg is
    likewise not treated as an alternative to its required CSV path.
    """
    dataset = (dataset_config or {}).get("dataset") or {}
    params = dataset.get("__init_params__") or {}
    source = params.get("path")
    paths = source if isinstance(source, (list, tuple)) else [source]
    if not paths:
        raise BenchmarkUnconfigured(f"{description} has no local dataset path")
    for value in paths:
        if not isinstance(value, (str, os.PathLike)) or not str(value).strip():
            raise BenchmarkUnconfigured(f"{description} has no local dataset path")
        path = Path(value).expanduser()
        path = path if path.is_absolute() else ROOT / path
        if not path.exists():
            raise BenchmarkUnconfigured(
                f"{description} local dataset input is unavailable: {path}"
            )


def build_benchmark_loaders(
    dataset_config,
    split,
    vocab=None,
    *,
    registered=False,
    require_train=False,
    build_loader=None,
):
    """Preflight every required input before constructing any registered loader."""
    if build_loader is None:
        from ppmat.datasets import build_dataloader as build_loader

    try:
        if dataset_config.get("split_dataset_ratio") is not None:
            if registered:
                preflight_local_dataset(dataset_config, "Dataset")
            return build_loader(dataset_config, vocab=vocab)
        needed = {split, "train"} if require_train else {split}
        if registered:
            for name in sorted(needed):
                preflight_local_dataset(dataset_config.get(name), f"Dataset.{name}")
        return {
            name: build_loader(dataset_config.get(name), vocab=vocab)
            for name in sorted(needed)
        }
    except FileNotFoundError as error:
        raise BenchmarkUnconfigured(f"Labelled dataset unavailable: {error}") from error


def required_label_names(model_config):
    """Read loss targets from the supported model constructor/forward contract."""
    params = model_config.get("__init_params__") or {}
    model_class = model_config.get("__class_name__", "").rsplit(".", 1)[-1]
    if model_class == "M3GNet":
        # Its forward computes loss for every non-None prediction key.
        return [
            key
            for key in (
                params.get("energy_key", "energy"),
                params.get("force_key", "force"),
                params.get("stress_key", "stress"),
            )
            if key is not None
        ]
    if model_class == "SphereNet":
        names = [params.get("property_name", "energy")]
        derivatives = params.get("derivative_properties") or ()
        derivatives = (derivatives,) if isinstance(derivatives, str) else derivatives
        if "force" in derivatives:
            names.append(params.get("force_key", "force"))
        return names
    if model_class == "SFIN":
        return [params.get("target_name", "gt_enhance")]
    if model_class == "CHGNet":
        names = params.get("property_names")
        if names is None:
            names = ["energy_per_atom", "force", "stress", "magmom"]
    elif model_class == "DimeNetPlusPlus":
        names = params.get("property_names", "formation_energy_per_atom")
    elif model_class in {"MEGNetPlus", "iComformer"}:
        names = params.get("property_name", "formation_energy_per_atom")
    else:
        names = params.get("property_names", params.get("property_name"))
    if isinstance(names, str):
        names = [names]
    return names if isinstance(names, (tuple, list)) else []


def validate_labelled_batches(model_config, batches):
    """Reject a mapped dataset that lacks the package's actual loss targets."""
    names = required_label_names(model_config)
    for index, batch in enumerate(batches):
        if isinstance(batch, Mapping):
            missing = [name for name in names if name not in batch]
            if missing:
                raise BenchmarkUnconfigured(
                    f"Batch {index} lacks registered model labels: {missing}"
                )


def validate_sample_metrics(values):
    """Reject missing, nonfinite or wholly unevaluated scientific metrics."""
    if not isinstance(values, Mapping) or not values:
        raise ValueError("Sampling produced no evaluated metrics")
    if values.get("num_evaluated", 1) <= 0:
        raise ValueError("No generated structure was evaluated")
    for key, value in values.items():
        if not math.isfinite(float(value)):
            raise ValueError(f"Nonfinite sampling metric: {key}={value}")
    return values


def measure_passes(
    run,
    synchronize,
    reset,
    *,
    warmup,
    repeats,
    require_metric=False,
    sample_metric=None,
    require_loss=True,
    stage_callback=None,
):
    """Exclude compilation/warmup, then compare a fresh training trajectory."""

    def mark(name):
        if stage_callback is not None:
            stage_callback(name)

    mark("loss_first")
    synchronize()
    start = time.perf_counter()
    run()
    synchronize()
    first = time.perf_counter() - start
    for index in range(warmup):
        mark(f"loss_warmup_{index + 1}")
        run()
    synchronize()
    sampling_times = None
    if sample_metric is not None:
        mark("sample_metric_first")
        synchronize()
        started = time.perf_counter()
        validate_sample_metrics(sample_metric())
        synchronize()
        first_sampling = time.perf_counter() - started
        for index in range(warmup):
            mark(f"sample_metric_warmup_{index + 1}")
            validate_sample_metrics(sample_metric())
        sampling_times = []
    # Restore parameters/buffers, recreate optimizer/scheduler, reset trainer
    # state and RNG. Keep model-owned compiled runtimes to avoid recompiling.
    reset()
    losses, metrics, times = {}, {}, []
    expected_keys = None
    for index in range(repeats):
        mark(f"loss_repeat_{index + 1}")
        synchronize()
        start = time.perf_counter()
        loss, metric = run()
        synchronize()
        times.append(time.perf_counter() - start)
        if (require_loss and "loss" not in loss) or (
            require_metric and sample_metric is None and not metric
        ):
            raise ValueError("Expected loss and, for inference, nonempty metric output")
        keys = (set(loss), set(metric))
        if expected_keys is not None and keys != expected_keys:
            raise ValueError("Loss/metric keys changed between measured passes")
        expected_keys = keys
        for source, destination in ((loss, losses), (metric, metrics)):
            for key, value in source.items():
                value = float(value)
                if not math.isfinite(value):
                    raise ValueError(f"Nonfinite accuracy value: {key}={value}")
                destination.setdefault(key, []).append(value)
    # Scientific sampling is separate from loss timing and RNG trajectory.
    if sample_metric is not None:
        expected_sample_keys = None
        for index in range(repeats):
            mark(f"sample_metric_repeat_{index + 1}")
            synchronize()
            started = time.perf_counter()
            values = validate_sample_metrics(sample_metric())
            synchronize()
            sampling_times.append(time.perf_counter() - started)
            if (
                expected_sample_keys is not None
                and values.keys() != expected_sample_keys
            ):
                raise ValueError("Sampling metric keys changed between repeats")
            expected_sample_keys = values.keys()
            for key, value in values.items():
                metrics.setdefault(key, []).append(float(value))
    result = {
        "first_seconds": first,
        "warm_seconds": times,
        "loss": losses,
        "metric": metrics,
    }
    if sampling_times is not None:
        result.update(
            first_sample_metric_seconds=first_sampling,
            sample_metric_seconds=sampling_times,
        )
    return result


class CachedLoader:
    """Replay an already collated subset with fresh copies for mutating models."""

    def __init__(self, batches, original):
        self.batches = batches
        self.dataset = original.dataset
        self.batch_sampler = original.batch_sampler

    def __len__(self):
        return len(self.batches)

    def __iter__(self):
        return iter(copy.deepcopy(self.batches))


def fingerprint(value) -> str:
    """Hash numerical contents rather than tensor names or object addresses."""
    digest = hashlib.sha256()

    def visit(item):
        # PGL Graph.numpy() returns the same graph after an in-place conversion.
        # Handle graphs first so this conversion cannot recurse into itself.
        if hasattr(item, "node_feat") and hasattr(item, "edges"):
            visit(
                {
                    "num_nodes": item.num_nodes,
                    "edges": item.edges,
                    "node_feat": item.node_feat,
                    "edge_feat": item.edge_feat,
                    "graph_node_index": getattr(item, "graph_node_index", None),
                    "graph_edge_index": getattr(item, "graph_edge_index", None),
                }
            )
        elif hasattr(item, "numpy"):
            converted = item.numpy()
            if converted is item:
                raise TypeError(f"Non-converting numpy() on {type(item).__name__}")
            visit(converted)
        elif hasattr(item, "dtype") and hasattr(item, "tobytes"):
            digest.update(str((item.dtype, item.shape)).encode())
            digest.update(item.tobytes())
        elif isinstance(item, Mapping):
            for key in sorted(item, key=str):
                visit(str(key))
                visit(item[key])
        elif isinstance(item, (list, tuple)):
            digest.update(str(len(item)).encode())
            for child in item:
                visit(child)
        elif item is None or isinstance(item, (str, int, float, bool)):
            digest.update(json.dumps(item, sort_keys=True).encode() + b"\0")
        elif hasattr(item, "__dict__"):
            visit(vars(item))
        else:
            raise TypeError(
                f"Cannot fingerprint batch value of type {type(item).__name__}"
            )

    visit(value)
    return digest.hexdigest()


def sot_training_evidence(cache, before):
    """Inspect completed Paddle SOT forwards, outside the timed workload.

    In Paddle 3.3.1 FallbackWrapper clears is_first_call after sot_call returns.
    The forward PIR passed to run_program then contains lowered CINN JIT ops.
    Count distinct top-level JIT nodes, not GPU launches or backward graphs.
    """
    graphs = kernels = 0
    for key, wrapper in cache.items():
        if key in before or wrapper.is_first_call or not wrapper.is_training:
            continue
        partial = wrapper.partial_program
        if not partial._backend.is_cinn():
            continue
        graphs += 1
        nodes = partial.program.forward_program.global_block().ops
        kernels += sum(op.name() == "cinn_runtime.jit_kernel" for op in nodes)
    return graphs, kernels


@contextmanager
def verify_mlip_sot_training(provenance, enabled):
    if not enabled:
        yield
        return
    try:
        from paddle.jit.sot.symbolic.compile_cache import CompileSIRCache

        cache = CompileSIRCache().cache
        before = {key for key, item in cache.items() if not item.is_first_call}
    except (ImportError, AttributeError, TypeError) as error:
        # Run the measurement even if this Paddle build lacks the observer.
        # A model/compiler exception should retain its original diagnostic.
        provenance["sot_evidence_error"] = str(error)
        cache = None
    try:
        yield
    finally:
        if cache is not None:
            try:
                graphs, kernels = sot_training_evidence(cache, before)
                provenance.update(
                    sot_train_graphs=graphs, sot_forward_jit_kernels=kernels
                )
            except Exception as error:  # noqa: BLE001
                provenance["sot_evidence_error"] = str(error)
    if "sot_evidence_error" in provenance:
        raise RuntimeError(
            "Cannot verify SOT execution with this Paddle build: "
            + provenance["sot_evidence_error"]
        )
    if not provenance["sot_forward_jit_kernels"]:
        raise RuntimeError(
            f"Observed {provenance['sot_train_graphs']} SOT training graphs "
            "and no forward CINN JIT kernel"
        )


def stage_progress(output, provenance, stage):
    """Leave the last active stage available even after a killed worker."""
    provenance["stage"] = stage
    output.with_suffix(".stage.json").write_text(
        json.dumps(
            {
                "stage": stage,
                "updated_at_unix": time.time(),
                "capture_method": provenance.get("capture_method"),
            }
        )
        + "\n"
    )


def flatten_sample_outputs(structures):
    """Compare raw sampler geometry without claiming a scientific metric."""
    result = {}

    def visit(value, path):
        if hasattr(value, "tolist"):
            value = value.tolist()
        if isinstance(value, Mapping):
            for key in sorted(value):
                visit(value[key], f"{path}/{key}")
        elif isinstance(value, (list, tuple)):
            if not value:
                raise ValueError(f"Empty sampling output: {path}")
            for index, child in enumerate(value):
                visit(child, f"{path}/{index}")
        elif isinstance(value, numbers.Real) and math.isfinite(float(value)):
            result[path] = float(value)
        else:
            raise ValueError(f"Invalid numeric sampling output: {path}")

    visit(structures, "result")
    if not result:
        raise ValueError("Sampler returned no numeric outputs")
    return result


def build_benchmark_sampler(model, sample_config, loader=None):
    """Reuse the configured model and replay fixed batches through the sampler."""
    from ppmat.datasets.transform import build_post_transforms
    from ppmat.sampler import StructureSampler

    class BenchmarkSampler(StructureSampler):
        def __init__(self):
            self.model = model
            self.config = {"Sample": sample_config}
            self.execution_backend = getattr(model, "execution_backend", None)
            self.sample_config = sample_config
            self.post_transforms_cfg = sample_config.get("post_transforms")
            self.post_transforms = build_post_transforms(self.post_transforms_cfg)
            self._sum_metric = None

        def sample_by_dataloader(self, save_path=None):
            if loader is None:
                return super().sample_by_dataloader(save_path)

            results = []
            for index, batch in enumerate(loader, start=1):
                prediction = self.sample(batch)
                if save_path is not None:
                    self._save_result(prediction, save_path, prefix=f"{index}_")
                results.extend(prediction["result"])
            return results

        def compute_metric(self, save_path=None):
            cfg = self.sample_config["metrics"]
            if cfg.get("__class_name__") != "SUMMetric":
                return super().compute_metric(save_path)

            # Keep the reference and auxiliary potential local to this case.
            if self._sum_metric is None:
                from ppmat.metrics import build_metric

                path = getattr(loader, "reference_path", None)
                if path is not None:
                    params = cfg.get("__init_params__") or {}
                    cfg = {**cfg, "__init_params__": {**params, "reference_path": path}}
                self._sum_metric = build_metric(cfg)
            return self._sum_metric(self.sample_by_dataloader(save_path))

    return BenchmarkSampler()


def resolve_reference_asset(name):
    """Serialize independent benchmark workers sharing the reference cache."""
    from filelock import FileLock
    from paddle import distributed as dist

    from ppmat.assets import build_assets

    # The downloader synchronizes distributed ranks at a barrier.
    if dist.get_world_size() > 1:
        return build_assets(name)
    root = Path(
        os.environ.get("PADDLEMATERIALS_ASSET_HOME", "~/.paddlemat/assets")
    ).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(root / ".assets.lock", timeout=1800):
        return build_assets(name)


def prepare_sampling_loader(config, request, provenance, *, build_loader=None):
    """Cache sampling inputs and record the matching metric references."""
    if build_loader is None:
        from ppmat.datasets import build_dataloader as build_loader

    sample = config.get("Sample") or {}
    data = sample.get("data")
    if not data:
        raise BenchmarkUnconfigured("Sampling inference requires Sample.data")
    dataset = data.get("dataset") or {}
    if dataset.get("__class_name__") != "NumAtomsCrystalDataset":
        preflight_local_dataset(data, "Sample.data")
    original = build_loader(data)
    batches = []
    for batch in original:
        batches.append(batch)
        if len(batches) >= request["steps"]:
            break
    if not batches:
        raise BenchmarkUnconfigured("Sample.data produced no batches")
    count = sum(len(batch["structure_array"]["num_atoms"]) for batch in batches)
    provenance.update(
        sample_size=count,
        sample_batch_hash=fingerprint(batches),
        sample_config_hash=hashlib.sha256(
            json.dumps(sample, sort_keys=True).encode()
        ).hexdigest(),
        sample_num_inference_steps=sample.get("model_sample_params", {}).get(
            "num_inference_steps", 1000
        ),
    )
    loader = CachedLoader(batches, original)
    if request.get("inference_scope") != "sampling_only":
        metric = sample.get("metrics")
        if not metric:
            raise BenchmarkUnconfigured("Sampling inference requires Sample.metrics")
        references = {}
        params = metric.get("__init_params__") or {}
        reference_inputs = {
            key: params.get(key) for key in ("reference_path", "gt_file_path")
        }
        if (
            metric["__class_name__"] == "SUMMetric"
            and params.get("reference_path") is None
        ):
            loader.reference_path = resolve_reference_asset(
                params.get("reference_name", "mattergen_mp2020")
            )
            reference_inputs["reference_path"] = loader.reference_path
        for key in ("reference_path", "gt_file_path"):
            value = reference_inputs[key]
            if value is not None:
                path = Path(value)
                if not path.is_file():
                    raise BenchmarkUnconfigured(
                        f"Sample.metrics input is unavailable: {path}"
                    )
                references[key] = file_sha256(path)
                if metric["__class_name__"] == "CSPMetric" and key == "gt_file_path":
                    csv.field_size_limit(2**31 - 1)
                    with path.open(newline="") as stream:
                        reference_count = sum(1 for _ in csv.DictReader(stream))
                    if reference_count != count:
                        raise BenchmarkUnconfigured(
                            f"CSP reference has {reference_count} rows, "
                            f"but the cached sampling input has {count} structures"
                        )
        provenance.update(
            metric_source="Sample.metrics",
            sample_metric_class=metric["__class_name__"],
            metric_config_hash=hashlib.sha256(
                json.dumps(metric, sort_keys=True).encode()
            ).hexdigest(),
            metric_reference_hashes=references,
            metric_evaluator_backend=None,
            metric_evaluator_checkpoint_hash=None,
            metric_evaluator_device=None,
            metric_evaluator_gpu_name=None,
        )
    return loader


def sampling_metric_pass(sampler, config, provenance):
    """Use production metrics; observe the auxiliary potential's real weights."""
    from ppmat.utils import save_load

    original = save_load._load_pretrain_from_path
    is_sum = config["Sample"]["metrics"]["__class_name__"] == "SUMMetric"

    def observe(path, model):
        original(path, model)
        if is_sum:
            import paddle

            if getattr(model, "execution_backend", "eager") != "eager":
                raise ValueError(
                    "Sampling metric evaluator must use eager on both backends"
                )
            parameters = list(model.parameters())
            if not parameters or not parameters[0].place.is_gpu_place():
                raise ValueError("Sampling metric evaluator must run on GPU")
            digest = file_sha256(Path(f"{path}.pdparams"))
            previous = provenance.get("metric_evaluator_checkpoint_hash")
            if previous and previous != digest:
                raise ValueError("Sampling metric evaluator checkpoint changed")
            provenance.update(
                metric_evaluator_backend="eager",
                metric_evaluator_checkpoint_hash=digest,
                metric_evaluator_device=paddle.get_device(),
                metric_evaluator_gpu_name=paddle.device.cuda.get_device_name(),
            )

    save_load._load_pretrain_from_path = observe
    try:
        values = sampler.compute_metric()
    finally:
        save_load._load_pretrain_from_path = original
    if is_sum and not provenance.get("metric_evaluator_checkpoint_hash"):
        raise ValueError("Could not verify sampling metric evaluator checkpoint")
    if is_sum and "num_evaluated" not in values:
        raise ValueError("SUMMetric did not report evaluated structure count")
    return validate_sample_metrics(values)


def build_sampling_only(config, directory, request, output, provenance):
    """Measure sampler output parity without claiming loss or scientific metrics."""
    import paddle

    from ppmat.models import build_model
    from ppmat.utils.execution import configure_execution_backend
    from ppmat.utils.misc import set_random_seed

    set_random_seed(request["seed"])
    model_config = copy.deepcopy(config["Model"])
    identity = copy.deepcopy(model_config)
    identity.get("__init_params__", {}).pop("execution_backend", None)
    provenance["model_config_hash"] = hashlib.sha256(
        json.dumps(identity, sort_keys=True).encode()
    ).hexdigest()
    model_config["__init_params__"]["execution_backend"] = "eager"
    model = build_model(model_config)
    provenance.update(
        load_registered_checkpoint(model, directory, request.get("weights_name"))
    )
    model.eval()
    execution = dict(config.get("Execution") or {}, backend=request["backend"])
    configure_execution_backend(
        model,
        request["backend"],
        init_params=execution.get("__init_params__"),
        owner="CINN sampling-only benchmark",
    )
    fixture = request.get("sampling_fixture")
    if fixture is not None:
        if not isinstance(fixture.get("num_atoms"), int) or fixture["num_atoms"] < 1:
            raise ValueError("Sampling fixture requires a positive num_atoms")
        params = (
            fixture.get("sample_params")
            or (config.get("Sample") or {}).get("model_sample_params")
            or {}
        )
        loader = None
        provenance.update(
            sample_size=1,
            sample_batch_hash=fingerprint(fixture),
            sample_config_hash=fingerprint(
                {"Sample": config.get("Sample"), "fixture": fixture}
            ),
            sample_num_inference_steps=params.get("num_inference_steps", 1000),
        )
    else:
        loader = prepare_sampling_loader(config, request, provenance)
    sampler = build_benchmark_sampler(model, config.get("Sample") or {}, loader)
    initial = {key: value.clone() for key, value in model.state_dict().items()}
    provenance.update(
        initial_state_hash=fingerprint(initial),
        batch_hash=provenance["sample_batch_hash"],
        execution_options=execution,
    )

    def reset():
        model.set_state_dict(initial)
        set_random_seed(request["seed"])

    def run():
        if fixture is not None:
            if fixture.get("conditions"):
                raw = sampler.sample_by_condition(
                    fixture["num_atoms"], fixture["conditions"], sample_params=params
                )
            else:
                raw = sampler.sample_by_num_atoms(
                    fixture["num_atoms"], sample_params=params
                )
            raw = raw["result"]
        else:
            raw = sampler.sample_by_dataloader()
        return {}, flatten_sample_outputs(raw)

    result = measure_passes(
        run,
        paddle.device.synchronize,
        reset,
        warmup=request["warmup"],
        repeats=request["repeats"],
        require_loss=False,
        require_metric=True,
        stage_callback=lambda stage: stage_progress(
            output, provenance, stage.replace("loss", "sampling_outputs")
        ),
    )
    result["sample_outputs"] = result.pop("metric")
    result.pop("loss")
    keys = [":".join(map(str, key)) for key in sorted(model._runtime_cache)]
    if request["backend"] == "cinn" and not any(
        key.startswith("cinn:eval:") for key in keys
    ):
        raise RuntimeError("Sampling-only CINN workflow created no compiled runtime")
    result.update(
        **provenance,
        comparison_kind="sample_output_parity",
        inference_scope="sampling_only",
        scientific_metric_status="not_assessed_no_2d_reference",
        scope="structure_sampling_output_parity",
        runtime_keys=keys,
        steps=len(loader) if loader is not None else 1,
        device=paddle.get_device(),
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        paddle_version=paddle.__version__,
        gpu_name=paddle.device.cuda.get_device_name(),
        eval_split="sample",
        warm_median_seconds=statistics.median(result["warm_seconds"]),
    )
    return result


def train_full_epoch(
    trainer, loader, expected_samples, synchronize, provenance, model_config=None
):
    """Stream one production training epoch, keeping only scalar loss history."""
    sampler = loader.batch_sampler
    provenance.update(
        batch_size=sampler.batch_size,
        gradient_accumulation_steps=trainer.gradient_accumulation_steps,
    )
    if len(loader.dataset) != expected_samples:
        raise BenchmarkUnconfigured(
            f"Expected {expected_samples} train samples, loaded {len(loader.dataset)}"
        )
    if type(sampler).__name__ not in {"BatchSampler", "DistributedBatchSampler"}:
        raise ValueError("Full epochs require a standard single-device batch sampler")
    expected_batches = math.ceil(expected_samples / sampler.batch_size)
    if (
        getattr(sampler, "nranks", 1) != 1
        or sampler.drop_last
        or len(loader) != expected_batches
    ):
        raise ValueError("Full-epoch sampler must include every training sample")
    digest = hashlib.sha256()
    losses = {}
    batches = 0

    model_config = model_config or {}
    model_class = model_config.get("__class_name__", "").rsplit(".", 1)[-1]
    optional = (
        set(required_label_names(model_config))
        if model_class in {"CHGNet", "M3GNet"}
        else set()
    )
    if optional:
        provenance["label_masked_loss_keys"] = sorted(optional)

    seen = bytearray(expected_samples)
    index_digest = hashlib.sha256()

    class CheckedSampler:
        batch_size = sampler.batch_size

        def __len__(self):
            return len(sampler)

        def __iter__(self):
            for indices in sampler:
                for index in indices:
                    if not 0 <= index < expected_samples or seen[index]:
                        raise ValueError(f"Invalid or repeated training index: {index}")
                    seen[index] = 1
                index_digest.update(
                    bytes.fromhex(fingerprint([int(i) for i in indices]))
                )
                yield indices

    class EpochLoader:
        dataset = loader.dataset
        batch_sampler = sampler

        def __len__(self):
            return len(loader)

        def __iter__(self):
            nonlocal batches
            for batch in loader:
                if model_config is not None:
                    validate_labelled_batches(model_config, [batch])
                digest.update(bytes.fromhex(fingerprint(batch)))
                batches += 1
                yield batch

    def record_loss(layer, inputs, result):
        values = result["loss_dict"]
        if "loss" not in values or (
            losses and values.keys() - optional != losses.keys() - optional
        ):
            raise ValueError("Missing or inconsistent full-epoch loss fields")
        # Only CHGNet/M3GNet omit a configured property whose entire label
        # tensor is NaN (or empty). Preserve its position in the trajectory.
        for key in optional - values.keys():
            label = inputs[0][key]
            if label.numel() and not bool(label.isnan().all()):
                raise ValueError(
                    f"Missing {key} loss for labelled training batch {batches}"
                )
            losses.setdefault(key, []).append(None)
        for key, value in values.items():
            scalar = float(value.detach())
            if not math.isfinite(scalar):
                raise ValueError(f"Nonfinite {key} at training batch {batches}")
            losses.setdefault(key, []).append(scalar)

    handle = trainer.model.register_forward_post_hook(record_loss)
    loader.batch_sampler = CheckedSampler()
    try:
        synchronize()
        start = time.perf_counter()
        _, meters, _ = trainer.train_epoch(EpochLoader())
        synchronize()
        elapsed = time.perf_counter() - start
    finally:
        handle.remove()
        loader.batch_sampler = sampler
        provenance.update(
            batches_yielded=batches, completed_optimizer_steps=trainer.state.global_step
        )
    updates = math.ceil(expected_batches / trainer.gradient_accumulation_steps)
    samples_seen = sum(seen)
    if (
        samples_seen != expected_samples
        or batches != expected_batches
        or len(losses.get("loss", ())) != batches
        or trainer.state.global_step != updates
    ):
        raise ValueError("Incomplete training epoch or optimizer update count")
    return {
        "epoch_seconds": elapsed,
        "batch_hash": digest.hexdigest(),
        "steps": batches,
        "train_samples": expected_samples,
        "samples_seen": samples_seen,
        "sample_order_hash": index_digest.hexdigest(),
        "epoch_timing_scope": "cold_epoch_with_input_hashing_and_loss_collection",
        "optimizer_steps": updates,
        "scope": "full_train_epoch",
        "comparison_kind": "full_train_epoch",
        "batch_loss": losses,
        "loss": {key: [float(meter.avg)] for key, meter in meters.items()},
    }


def build_workflow(request, output, provenance=None):
    import paddle

    from ppmat.datasets import build_dataloader
    from ppmat.datasets import build_dataset_infos
    from ppmat.datasets.transform import run_dataset_transform
    from ppmat.metrics import build_metric
    from ppmat.models import build_model
    from ppmat.optimizer import build_optimizer
    from ppmat.trainer.base_trainer import BaseTrainer
    from ppmat.trainer.trainer_state import TrainerState
    from ppmat.utils.eager_comp_setting import EAGER_COMP_OP_BLACK_LIST
    from ppmat.utils.eager_comp_setting import setting_eager_mode
    from ppmat.utils.misc import set_random_seed
    from ppmat.vocab import build_vocab

    provenance = provenance if provenance is not None else {}
    stage_progress(output, provenance, "configuration")
    config, package_directory = load_benchmark_config(request, provenance)
    isolate_registered_dataset_caches(config, request, output)
    full_epoch = request.get("full_train_epoch", False)
    if full_epoch:
        if request["mode"] != "train":
            raise ValueError("A complete training epoch requires train mode")
        dataset_cfg = config["Dataset"]
        sampler_cfg = (
            dataset_cfg["train_sampler"]
            if dataset_cfg.get("split_dataset_ratio")
            else dataset_cfg["train"]["sampler"]
        )
        sampler_cfg["__init_params__"]["drop_last"] = False
    normalized_config = copy.deepcopy(config)
    if normalized_config.get("Execution"):
        normalized_config["Execution"].pop("backend", None)
    config_hash = hashlib.sha256(
        json.dumps(normalized_config, sort_keys=True).encode()
    ).hexdigest()
    provenance["config_hash"] = config_hash
    if request.get("inference_scope") == "sampling_only":
        return build_sampling_only(
            config, package_directory, request, output, provenance
        )
    train_mode = request["mode"] == "train"
    sample_metrics = not train_mode and bool(
        (config.get("Sample") or {}).get("metrics")
    )
    trainer_cfg = config["Trainer"]
    if trainer_cfg.get("use_amp", False):
        raise ValueError(
            "CINN does not support AMP; "
            "override Trainer.use_amp=false for both backends"
        )
    if trainer_cfg.get("resume_from_checkpoint"):
        raise ValueError(
            "Use a fixed pretrained checkpoint, not Trainer.resume_from_checkpoint"
        )
    if not train_mode and not config.get("Metric") and not sample_metrics:
        raise BenchmarkUnconfigured(
            "Inference requires a labelled dataset and a configured Metric"
        )
    set_random_seed(request["seed"])
    global_cfg = config.get("Global", {})
    prim_backward_white_list = global_cfg.get("prim_backward_white_list")
    if (
        request["backend"] == "cinn"
        and request["mode"] == "train"
        and config["Model"]["__class_name__"] == "CHGNet"
    ):
        # CHGNet force/stress losses differentiate the energy gradients again.
        # SOT therefore needs every available primitive decomposition. Keep the
        # production eager whitelist unchanged because its native kernels are
        # both faster and more accurate for this workflow.
        prim_backward_white_list = list(EAGER_COMP_OP_BLACK_LIST)
    setting_eager_mode(
        global_cfg.get("prim_eager_enabled", False),
        prim_backward_white_list,
    )
    vocab = build_vocab(config.get("Vocabulary"))
    stage_progress(output, provenance, "labelled_data")
    dataset_cfg = config["Dataset"]
    split = "train" if train_mode else request["eval_split"]
    is_diffnmr = config["Model"]["__class_name__"] == "DiffNMR"
    if full_epoch and request.get("mptrj_cache_sha256"):
        params = dataset_cfg["train"]["dataset"]["__init_params__"]
        receipt_file = Path(params["cache_path"]) / "complete.json"
        if not receipt_file.is_file():
            raise BenchmarkUnconfigured(
                f"Incomplete MPtrj training cache: {receipt_file}"
            )
        receipt = json.loads(receipt_file.read_text())
        if (
            receipt.get("source_sha256") != request["mptrj_cache_sha256"]
            or receipt.get("frames") != request["train_samples"]
            or receipt.get("structure") != params["build_structure_cfg"]
            or receipt.get("graph") != params["build_graph_cfg"]
        ):
            raise BenchmarkUnconfigured(
                "MPtrj training cache does not match the manifest"
            )
    dynamic_split = full_epoch and dataset_cfg.get("split_dataset_ratio") is not None
    if dynamic_split:
        # Match the production entry point's split even when the benchmark RNG
        # seed for model initialization and the optimizer trajectory is different.
        provenance["dataset_split_seed"] = trainer_cfg.get("seed", 42)
        set_random_seed(provenance["dataset_split_seed"])
    loaders = build_benchmark_loaders(
        dataset_cfg,
        split,
        vocab,
        registered=package_directory is not None,
        require_train=is_diffnmr
        or bool(dataset_cfg.get("transform") and not package_directory),
        build_loader=build_dataloader,
    )
    loader = loaders.get(split)
    if loader is None or len(loader) == 0:
        raise BenchmarkUnconfigured(f"No batches in Dataset.{split}")
    if dynamic_split:
        provenance["train_split_indices_hash"] = fingerprint(loader.dataset.indices)
    if is_diffnmr and loaders.get("train") is None:
        raise BenchmarkUnconfigured("DiffNMR requires Dataset.train statistics")
    transform = dataset_cfg.get("transform")
    if transform and not package_directory:
        mean, std = run_dataset_transform(
            transform["__class_name__"],
            loaders["train"],
            global_cfg["label_names"],
            **transform.get("__init_params__", {}),
        )
        config["Model"]["__init_params__"].update(data_mean=mean, data_std=std)
    dataset_infos = None
    if is_diffnmr:
        try:
            dataset_infos = build_dataset_infos(
                config, dataloaders=loaders, vocab=vocab, recompute_statistics=False
            )
        except FileNotFoundError as error:
            raise BenchmarkUnconfigured(
                f"Dataset statistics unavailable: {error}"
            ) from error
    clip = (
        build_model(config["CLIP"], vocab=vocab, dataset_infos=dataset_infos)
        if config.get("CLIP")
        else None
    )
    if full_epoch:
        workflow_loader = loader
    else:
        batches = []
        try:
            for batch in loader:
                batches.append(batch)
                if len(batches) == request["steps"]:
                    break
        except FileNotFoundError as error:
            raise BenchmarkUnconfigured(
                f"Labelled dataset unavailable: {error}"
            ) from error
        if not batches:
            raise ValueError("Selected dataloader produced no batches")
        if package_directory is not None:
            validate_labelled_batches(config["Model"], batches)
        batch_hash = fingerprint(batches)
        workflow_loader = CachedLoader(batches, loader)
    # Data construction must not change the model initialization or dropout RNG.
    set_random_seed(request["seed"])
    stage_progress(output, provenance, "model_loading")
    model_cfg = copy.deepcopy(config["Model"])
    model_identity = copy.deepcopy(model_cfg)
    model_identity.get("__init_params__", {}).pop("execution_backend", None)
    provenance["model_config_hash"] = hashlib.sha256(
        json.dumps(model_identity, sort_keys=True).encode()
    ).hexdigest()
    model_cfg["__init_params__"]["execution_backend"] = "eager"
    model = build_model(model_cfg, vocab=vocab, dataset_infos=dataset_infos, clip=clip)
    if package_directory is not None:
        weights_name = request.get("weights_name")
        if weights_name is None:
            weights_name = common.default_weights_name(request["registered_model"])
        provenance.update(
            load_registered_checkpoint(model, package_directory, weights_name)
        )
    trainer_cfg.update(
        output_dir=str(output.parent / "trainer"),
        seed=request["seed"],
        compute_metric_during_train=False,
        use_visualdl=False,
        use_wandb=False,
        use_tensorboard=False,
        save_freq_steps=None,
        eval_freq_steps=None,
        max_iter=None,
    )
    if request.get("checkpoint"):
        trainer_cfg.update(
            pretrained_model_path=request["checkpoint"], pretrained_weight_name=None
        )

    def optimizer_factory():
        if not train_mode:
            return None, None
        if not config.get("Optimizer"):
            raise ValueError("Training requires Optimizer in the YAML config")
        return build_optimizer(
            config["Optimizer"], model, trainer_cfg["max_epochs"], len(loader)
        )

    optimizer, scheduler = optimizer_factory()
    metrics = (
        build_metric(config.get("Metric"))
        if not train_mode and not sample_metrics
        else None
    )
    uses_metric_functions = isinstance(metrics, dict) and all(
        not hasattr(m, "update_step") for m in metrics.values()
    )
    execution = dict(config.get("Execution") or {}, backend=request["backend"])
    provenance["execution_options"] = copy.deepcopy(execution)
    trainer = BaseTrainer(
        trainer_cfg,
        model,
        train_dataloader=workflow_loader if train_mode else None,
        val_dataloader=workflow_loader if not train_mode else None,
        optimizer=optimizer,
        lr_scheduler=scheduler,
        compute_metric_func_dict=metrics if uses_metric_functions else None,
        execution_config=execution,
    )
    capture = "eager"
    if request["backend"] == "cinn":
        options = execution.get("__init_params__") or {}
        if common.requires_full_graph(request.get("registered_model") or ""):
            options = model.get_runtime_options("cinn")
        capture = "ast" if options.get("full_graph", False) else "sot"
    provenance["capture_method"] = capture
    if metrics and not uses_metric_functions:
        trainer.attach_metrics(
            config["Metric"], model=model, dataset_infos=dataset_infos, clip=clip
        )
    state_hash = fingerprint(model.state_dict())
    if not full_epoch:
        initial_state = {
            key: value.clone() for key, value in model.state_dict().items()
        }
    sample_metric = None
    if sample_metrics:
        stage_progress(output, provenance, "sampling_data_and_reference")
        sample_loader = prepare_sampling_loader(config, request, provenance)
        sampler = build_benchmark_sampler(model, config["Sample"], sample_loader)

        def sample_metric():
            return sampling_metric_pass(sampler, config, provenance)

    def reset():
        model.set_state_dict(initial_state)
        model.clear_gradients()
        trainer.optimizer, trainer.lr_scheduler = optimizer_factory()
        trainer.state = TrainerState(epoch=1)
        for metric in trainer.metric_modules.values():
            if hasattr(metric, "reset"):
                metric.reset()
        set_random_seed(request["seed"])

    def run():
        # Record every microbatch as well as the Trainer aggregates: opposite
        # errors in two batches must not cancel into a matching mean loss.
        batch_losses = []

        def capture_loss(layer, inputs, result):
            batch_losses.append(
                {
                    key: value.detach()
                    for key, value in result.get("loss_dict", {}).items()
                }
            )

        handle = model.register_forward_post_hook(capture_loss)
        try:
            if train_mode:
                _, loss, metric = trainer.train_epoch(workflow_loader)
            else:
                _, loss, metric = trainer.eval_epoch(workflow_loader)
        finally:
            handle.remove()
        loss_values = {key: meter.avg for key, meter in loss.items()}
        for index, values in enumerate(batch_losses):
            for key, value in values.items():
                loss_values[f"{key}/batch_{index:06d}"] = float(value)
        return (
            loss_values,
            {key: meter.avg for key, meter in metric.items()},
        )

    trainer.state = TrainerState(epoch=1)
    verify_sot = (
        train_mode
        and capture == "sot"
        and (request.get("registered_model") or "").startswith(common.MLIP_PREFIXES)
    )
    with verify_mlip_sot_training(provenance, verify_sot):
        if full_epoch:
            stage_progress(output, provenance, "full_train_epoch")
            set_random_seed(request["seed"])
            result = train_full_epoch(
                trainer,
                loader,
                request["train_samples"],
                paddle.device.synchronize,
                provenance,
                model_cfg,
            )
        else:
            result = measure_passes(
                run,
                paddle.device.synchronize,
                reset,
                warmup=request["warmup"],
                repeats=request["repeats"],
                require_metric=not train_mode,
                sample_metric=sample_metric,
                stage_callback=lambda stage: stage_progress(output, provenance, stage),
            )
            result.update(
                batch_hash=batch_hash,
                steps=len(batches),
                scope="cached_batch_trainer_loop",
                warm_median_seconds=statistics.median(result["warm_seconds"]),
            )
        keys = [
            ":".join(map(str, key))
            for key in sorted(getattr(model, "_runtime_cache", {}))
        ]
        provenance["runtime_keys"] = keys
    if request["backend"] == "cinn":
        mode = "train" if train_mode else "eval"
        if not any(key.startswith(f"cinn:{mode}:") for key in keys):
            raise RuntimeError(
                "CINN selected but measured workflow created no compiled runtime"
            )
    result.update(
        **provenance,
        initial_state_hash=state_hash,
        device=paddle.get_device(),
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        paddle_version=paddle.__version__,
        gpu_name=paddle.device.cuda.get_device_name(),
        metric_scope="structure_sampling_and_scientific_evaluation"
        if sample_metrics
        else "trainer_metric",
        loss_timing_excludes_sample_metric=sample_metrics,
        eval_split=split,
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    request = json.loads(args.request.read_text(encoding="utf-8"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = dict(request, schema_version=SCHEMA_VERSION, status="failed")
    if request.get("inference_scope") == "sampling_only":
        result.update(
            comparison_kind="sample_output_parity",
            scientific_metric_status="not_assessed_no_2d_reference",
        )
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    result["source_revision"] = (
        revision.stdout.strip() if revision.returncode == 0 else None
    )
    provenance = {}
    try:
        import paddle

        paddle.set_device("gpu:0")
        if request.get("cache_root") and request.get("registered_model"):
            from ppmat.utils import download

            provenance["package_cache"] = configure_package_cache(
                request["cache_root"],
                request["registered_model"],
                common.load_model_registry(ROOT),
                download,
            )
        if (
            not paddle.is_compiled_with_cuda()
            or not paddle.base.is_compiled_with_cinn()
        ):
            raise RuntimeError(
                "Paired benchmarks require a CUDA/CINN-enabled Paddle build"
            )
        result.update(build_workflow(request, args.output, provenance), status="passed")
        stage_progress(args.output, provenance, "complete")
    except BenchmarkUnconfigured as error:
        result.update(status="unconfigured", error=str(error))
    # Preserve failures raised by arbitrary model code in a structured record.
    except Exception as error:  # noqa: BLE001
        result.update(
            error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc()
        )
    result.update(provenance)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {key: value for key, value in result.items() if key != "batch_loss"},
            indent=2,
        )
    )
    raise SystemExit(0 if result["status"] == "passed" else 1)


if __name__ == "__main__":
    main()
