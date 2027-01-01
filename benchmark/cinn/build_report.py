#!/usr/bin/env python3
"""Build the CINN coverage Excel report from batch-test outputs.

Reads the ``comparison.json`` files written by ``run_accuracy_matrix.py``
(fixed batch) and, optionally, by a ``--full-train-epoch`` run.  The output
is a single-sheet workbook with one row per registered weight:

* training: full-epoch verdict, epoch-average loss values/absolute diff and
  fixed-batch warm timing/speedup;
* inference: loss verdict/values, every production metric (metric1..metricN),
  raw sampling-output parity (ML2DDB) and warm timing/speedup.

The inference speedup is adopted when the loss comparison *or* any metric /
raw-output comparison passes.  Sampling-only weights (ML2DDB) additionally
show their timing ratio as a reference, with the raw-output parity verdict in
the inference verdict column.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter


TASK_BY_DIR = {
    "property_prediction": "性质预测",
    "interatomic_potentials": "原子间势（MLIP）",
    "structure_generation": "结构生成",
    "spectrum_elucidation": "谱学结构解析",
    "spectrum_enhancement": "显微图像增强与检测",
}
TASK_BY_PREFIX = {
    "gegnn": TASK_BY_DIR["property_prediction"],
    "megnet": "性质预测",
    "comformer": "性质预测",
    "dimenetpp": "性质预测",
    "spherenet": "性质预测",
    "chgnet": "原子间势（MLIP）",
    "mattersim": "原子间势（MLIP）",
    "mattergen": "结构生成",
    "diffcsp": "结构生成",
    "diffnmr": "谱学结构解析",
    "sfin": "显微图像增强与检测",
}
FAMILY_BY_DIR = {
    "gegnn": "GE-GNN",
    "megnet": "MEGNet",
    "comformer": "Comformer",
    "dimenetpp": "DimeNet++",
    "spherenet": "SphereNet",
    "chgnet": "CHGNet",
    "mattersim": "MatterSim",
    "mattergen": "MatterGen",
    "diffcsp": "DiffCSP",
    "diffnmr": "DiffNMR",
    "sfin": "SFIN",
}
FAMILY_BY_PREFIX = dict(FAMILY_BY_DIR)
TASK_ORDER = list(TASK_BY_DIR.values())
FAMILY_ORDER = [
    "gegnn", "megnet", "comformer", "dimenetpp", "spherenet", "mattergen",
    "diffcsp", "chgnet", "mattersim", "diffnmr", "sfin",
]
MODEL_ORDER = [
    "gegnn_binary_activity_1edge", "gegnn_binary_activity_3edge",
    "megnet_mp2018_train_60k_e_form", "megnet_mp2018_train_60k_band_gap",
    "megnet_mp2018_train_60k_K", "megnet_mp2018_train_60k_G",
    "megnet_mp2024_train_130k_e_form", "megnet_jarvis_dft_2d_e_form",
    "megnet_jarvis_dft_3d_e_form", "megnet_jarvis_alex_pbe_2d_all_e_form",
    "comformer_mp2018_train_60k_e_form", "comformer_mp2018_train_60k_band_gap",
    "comformer_mp2018_train_60k_K", "comformer_mp2018_train_60k_G",
    "comformer_mp2024_train_130k_e_form", "comformer_jarvis_dft_2d_e_form",
    "comformer_jarvis_dft_3d_e_form", "comformer_jarvis_alex_pbe_2d_all_e_form",
    "dimenetpp_mp2018_train_60k_e_form", "dimenetpp_mp2018_train_60k_band_gap",
    "dimenetpp_mp2018_train_60k_K", "dimenetpp_mp2018_train_60k_G",
    "dimenetpp_qm9_U0", "dimenetpp_qm9_U", "dimenetpp_qm9_H", "dimenetpp_qm9_G",
    "dimenetpp_qm9_Cv", "dimenetpp_qm9_zpve", "dimenetpp_qm9_homo",
    "dimenetpp_qm9_lumo", "dimenetpp_qm9_gap", "dimenetpp_qm9_mu",
    "dimenetpp_qm9_alpha", "dimenetpp_qm9_r2",
    "spherenet_qm9_U0", "spherenet_qm9_U", "spherenet_qm9_H", "spherenet_qm9_G",
    "spherenet_qm9_Cv", "spherenet_qm9_zpve", "spherenet_qm9_homo",
    "spherenet_qm9_lumo", "spherenet_qm9_gap", "spherenet_qm9_mu",
    "spherenet_qm9_alpha", "spherenet_qm9_r2",
    "mattergen_mp20", "mattergen_mp20_csp", "mattergen_mp20_chemical_system",
    "mattergen_mp20_dft_band_gap", "mattergen_mp20_dft_bulk_modulus",
    "mattergen_mp20_dft_mag_density", "mattergen_alex_mp20",
    "mattergen_alex_mp20_chemical_system",
    "mattergen_alex_mp20_chemical_system_energy_above_hull",
    "mattergen_alex_mp20_space_group", "mattergen_alex_mp20_dft_band_gap",
    "mattergen_alex_mp20_ml_bulk_modulus", "mattergen_alex_mp20_dft_mag_density",
    "mattergen_alex_mp20_dft_mag_density_hhi_score", "mattergen_ml2ddb",
    "mattergen_ml2ddb_chemical_system", "mattergen_ml2ddb_space_group",
    "diffcsp_mp20", "diffcsp_mp20_ab_initio", "chgnet_mptrj", "mattersim_1M",
    "mattersim_5M", "spherenet_md17_aspirin", "spherenet_md17_benzene_old",
    "spherenet_md17_ethanol", "spherenet_md17_malonaldehyde",
    "spherenet_md17_naphthalene", "spherenet_md17_salicylic",
    "spherenet_md17_toluene", "spherenet_md17_uracil", "diffnmr_msdnmr_nless15",
    "sfin_haadf_enhance", "sfin_haadf_detect", "sfin_bf_enhance", "sfin_bf_detect",
]
MODEL_RANK = {model: index for index, model in enumerate(MODEL_ORDER)}

PALETTE = {
    "id": ("344D64", "E7ECF0"),
    "train": ("315C99", "E7EFFA"),
    "infer": ("187477", "E3F2F0"),
    "acc": ("76549D", "EFE8F6"),
    "speed": ("935B13", "FCF0DD"),
}
STATUS_STYLES = {
    "passed": ("E1F0E5", "245631"),
    "failed": ("FBE3E5", "933747"),
    "accuracy_failed": ("FBE3E5", "933747"),
    "invalid": ("FCE9D3", "784711"),
    "not_assessed": ("EBEEF0", "55616B"),
    "not_requested": ("EBEEF0", "55616B"),
    "not_evaluated": ("FCE9D3", "784711"),
}
FONT = "Helvetica Neue"
DASHED = Side(style="dashed", color="667785")


def load_json(path: Path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def load_comparisons(root: Path) -> dict:
    """Read comparison.json files; prefer root, then per-case files."""
    paths = []
    root_file = root / "comparison.json"
    if root_file.is_file():
        paths.append(root_file)
    paths.extend(sorted(root.glob("*/comparison.json")))
    rows = {}
    for path in paths:
        data = load_json(path)
        for item in data.get("results", []):
            model = item.get("registered_model") or item.get("case")
            mode = item.get("mode")
            if not model or not mode:
                continue
            kind = item.get("comparison_kind") or (
                "full_train_epoch" if item.get("full_train_epoch") else "loss_metric"
            )
            rows[(model, mode, kind)] = item
    return rows


def load_manifest(path):
    if not path:
        return {}
    data = load_json(path)
    cases = data.get("cases", []) if isinstance(data, dict) else data
    return {(case.get("registered_model") or case["name"]): case for case in cases}


def load_selection(root: Path) -> dict:
    path = root / "selection.json"
    if not path.is_file():
        return {}
    data = load_json(path)
    jobs = data.get("jobs", []) if isinstance(data, dict) else data
    return {(job.get("registered_model") or job["case"]): job for job in jobs}


def model_metadata(model: str, manifest: dict):
    job = manifest.get(model) or {}
    config = job.get("config")
    task = family = family_key = None
    if config:
        parts = Path(config).parts
        if "configs" in parts:
            index = parts.index("configs")
            if index >= 1 and index + 1 < len(parts):
                task = TASK_BY_DIR.get(parts[index - 1])
                family_key = parts[index + 1]
                family = FAMILY_BY_DIR.get(family_key)
    prefix = model.partition("_")[0]
    if task is None:
        task = TASK_BY_PREFIX.get(prefix)
    if family is None:
        family_key = family_key or prefix
        family = FAMILY_BY_PREFIX.get(family_key, model)
    return task or "其他", family, family_key or prefix


def sort_key(model: str, metadata: dict):
    if model in MODEL_RANK:
        return (0, MODEL_RANK[model], 0, 0, model)
    task, _family, family_key = metadata[model]
    return (
        1,
        TASK_ORDER.index(task) if task in TASK_ORDER else len(TASK_ORDER),
        FAMILY_ORDER.index(family_key) if family_key in FAMILY_ORDER else len(FAMILY_ORDER),
        0,
        model,
    )


def number_list(value):
    if not isinstance(value, list):
        return []
    return [item for item in value if is_number(item)]


def summarize_entry(entry):
    """Worst repeat of one loss/metric field."""
    if not isinstance(entry, dict):
        return None
    eager = number_list(entry.get("eager"))
    cinn = number_list(entry.get("cinn"))
    pairs = list(zip(eager, cinn))
    if not pairs:
        return None
    diffs = [abs(e - c) for e, c in pairs]
    index = max(range(len(diffs)), key=lambda i: (diffs[i], -i))
    return {
        "diff": diffs[index],
        "eager": pairs[index][0],
        "cinn": pairs[index][1],
        "verdict": entry.get("passed"),
    }


def entry_values(entry):
    """Representative value: single epoch value or median over repeats."""
    if not isinstance(entry, dict):
        return None
    eager = number_list(entry.get("eager"))
    cinn = number_list(entry.get("cinn"))
    if not eager or not cinn:
        return None
    if len(eager) == 1 and len(cinn) == 1:
        return eager[0], cinn[0]
    return statistics.median(eager), statistics.median(cinn)


def worst_field(loss_dict):
    if not isinstance(loss_dict, dict):
        return None
    best = None
    for field, entry in loss_dict.items():
        summary = summarize_entry(entry)
        if summary and (best is None or summary["diff"] > best["diff"]):
            best = {"field": field, **summary}
    return best


def raw_output_max(row):
    values = [
        entry.get("max_abs_diff")
        for entry in ((row or {}).get("sample_outputs") or {}).values()
        if isinstance(entry, dict)
    ]
    values = [value for value in values if is_number(value)]
    return max(values) if values else None


def any_inference_pass(row) -> bool:
    if not row:
        return False
    if row.get("loss_accuracy") == "passed":
        return True
    for entry in (row.get("metric") or {}).values():
        if isinstance(entry, dict) and entry.get("passed") is True:
            return True
    if row.get("comparison_kind") == "sample_output_parity":
        return row.get("output_accuracy") == "passed"
    return False


def timing_seconds(row):
    if not row:
        return None, None
    eager = row.get("eager_ms_per_step")
    cinn = row.get("cinn_ms_per_step")
    return (
        eager / 1000 if is_number(eager) else None,
        cinn / 1000 if is_number(cinn) else None,
    )


def backend_loss(roots, case: str, mode: str, backend: str):
    """Read the epoch/median loss from a backend record when comparison omits it."""
    for root in roots:
        for candidate in (
            root / case / mode / f"{backend}.json",
            root / case / case / mode / f"{backend}.json",
        ):
            if not candidate.is_file():
                continue
            try:
                record = load_json(candidate)
            except (OSError, json.JSONDecodeError):
                continue
            values = number_list((record.get("loss") or {}).get("loss"))
            if values:
                return values[0] if len(values) == 1 else statistics.median(values)
    return None


def inference_speed(row, eager, cinn):
    if not row:
        return "未请求推理"
    if any_inference_pass(row) or row.get("comparison_kind") == "sample_output_parity":
        speedup = row.get("speedup")
        if is_number(speedup):
            return speedup
        if is_number(eager) and is_number(cinn) and cinn > 0:
            return eager / cinn
        return None
    if row.get("cinn_status") != "passed" or row.get("eager_status") != "passed":
        return "CINN 未跑通"
    return "精度未通过，倍率不采用"


def training_speed(row, eager, cinn):
    if not row:
        return "未请求训练"
    if row.get("status") == "passed":
        speedup = row.get("speedup")
        if is_number(speedup):
            return speedup
        if is_number(eager) and is_number(cinn) and cinn > 0:
            return eager / cinn
        return None
    if row.get("cinn_status") != "passed" or row.get("eager_status") != "passed":
        return "CINN 未跑通"
    return "精度未通过，倍率不采用"


def metric_rows(row):
    metrics = (row or {}).get("metric") or {}
    slots = []
    for field, entry in metrics.items():
        summary = summarize_entry(entry) or {}
        verdict = entry.get("passed") if isinstance(entry, dict) else None
        if verdict is True:
            verdict = "passed"
        elif verdict is False:
            verdict = "failed"
        else:
            verdict = "not_evaluated"
        slots.append(
            [field, verdict, summary.get("diff"), summary.get("eager"), summary.get("cinn")]
        )
    return slots


def build_rows(models, metadata, comparisons, roots):
    records = []
    metric_lists = {}
    for model in models:
        full_train = comparisons.get((model, "train", "full_train_epoch"))
        fixed_train = comparisons.get((model, "train", "loss_metric"))
        infer = comparisons.get((model, "infer", "loss_metric")) or comparisons.get(
            (model, "infer", "sample_output_parity")
        )
        metric_lists[model] = metric_rows(infer)
        records.append((model, full_train, fixed_train, infer))

    max_slots = max((len(slots) for slots in metric_lists.values()), default=0)
    headers = [
        "注册权重",
        "模型家族",
        "任务",
        "训练判定（整轮严格容差）",
        "整轮均值宽松判定（0.01+1%）",
        "训练数据（整轮 loss 绝对差）",
        "训练 eager 数值",
        "训练 CINN 数值",
        "训练 eager 耗时(s)",
        "训练 CINN 耗时(s)",
        "训练加速比（精度通过）",
        "推理 loss 判定（1e-5+0.01%）",
        "推理 loss 绝对差",
        "推理 loss eager 数值",
        "推理 loss CINN 数值",
    ]
    for index in range(1, max_slots + 1):
        headers.extend(
            [
                f"metric{index} 名称",
                f"metric{index} 判定",
                f"metric{index} 绝对差",
                f"metric{index} eager",
                f"metric{index} CINN",
            ]
        )
    headers.extend(
        [
            "推理原始输出最大绝对差",
            "推理 eager 耗时(s)",
            "推理 CINN 耗时(s)",
            "推理加速比（精度通过）",
        ]
    )

    rows = []
    for model, full_train, fixed_train, infer in records:
        task, family, _key = metadata[model]
        train_source = full_train or fixed_train
        verdict = train_source.get("status") if train_source else "not_requested"

        train_eager = train_cinn = train_diff = None
        values = None
        if train_source and (
            is_number(train_source.get("eager_loss"))
            or is_number(train_source.get("cinn_loss"))
        ):
            train_eager = train_source.get("eager_loss")
            train_cinn = train_source.get("cinn_loss")
            if is_number(train_eager) and is_number(train_cinn):
                train_diff = abs(train_cinn - train_eager)
        else:
            entry = (train_source.get("loss") or {}).get("loss") if train_source else None
            values = entry_values(entry)
            if values:
                train_eager, train_cinn = values
                train_diff = abs(train_cinn - train_eager)
            elif train_source:
                case = train_source.get("case") or model
                record_roots = roots[1:] if full_train and len(roots) > 1 else roots[:1]
                train_eager = backend_loss(record_roots, case, "train", "eager")
                train_cinn = backend_loss(record_roots, case, "train", "cinn")
                if is_number(train_eager) and is_number(train_cinn):
                    train_diff = abs(train_cinn - train_eager)

        relaxed = None
        if (
            verdict in ("passed", "accuracy_failed")
            and is_number(train_eager)
            and is_number(train_cinn)
        ):
            relaxed = (
                "passed"
                if train_diff <= 0.01 + 0.01 * abs(train_eager)
                else "accuracy_failed"
            )

        train_timing = timing_seconds(fixed_train)
        infer_timing = timing_seconds(infer)

        loss_verdict = None
        if infer:
            loss_verdict = infer.get("loss_accuracy")
            if loss_verdict == "not_required":
                loss_verdict = "not_assessed"
            if infer.get("comparison_kind") == "sample_output_parity":
                loss_verdict = infer.get("status")

        loss_detail = worst_field(infer.get("loss")) if infer else None

        row = [
            model,
            family,
            task,
            verdict,
            relaxed,
            train_diff,
            train_eager,
            train_cinn,
            train_timing[0],
            train_timing[1],
            training_speed(fixed_train, *train_timing),
            loss_verdict,
            loss_detail["diff"] if loss_detail else None,
            loss_detail["eager"] if loss_detail else None,
            loss_detail["cinn"] if loss_detail else None,
        ]
        for slot in metric_lists[model]:
            row.extend(slot)
        for _ in range(max_slots - len(metric_lists[model])):
            row.extend([None] * 5)
        row.append(raw_output_max(infer))
        row.extend(infer_timing)
        row.append(inference_speed(infer, *infer_timing))
        rows.append(row)

    return headers, rows


def classify(header: str) -> str:
    if re.search(r"秒|中位|速度|倍率|加速|耗时|\(s\)|毫秒", header):
        return "speed"
    if re.search(r"loss|metric|绝对|相对|允许|误差|原始输出", header):
        return "acc"
    if "训练" in header:
        return "train"
    if "推理" in header:
        return "infer"
    return "id"


def text_width(value) -> float:
    text = "" if value is None else str(value)
    return sum(1.86 if ord(char) > 255 else 1 for char in text)


def write_workbook(headers, rows, path: Path, has_full_epoch: bool):
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "最新覆盖"
    sheet.sheet_properties.tabColor = PALETTE["id"][0]
    sheet.sheet_view.showGridLines = False
    sheet.column_dimensions["A"].width = 3

    last_col = get_column_letter(len(headers) + 1)
    last_row = len(rows) + 6
    counts = {"passed": 0, "accuracy_failed": 0, "invalid": 0}
    for row in rows:
        if row[3] in counts:
            counts[row[3]] += 1

    title = f"A100 · {len(rows)} 个注册权重的 CINN 测试结果"
    description = (
        ("原始训练集 1 epoch" if has_full_epoch else "固定 batch 精度对照")
        + f" · 已有结论 {sum(counts.values())}/{len(rows)}，{counts['passed']} 通过、"
        f"{counts['accuracy_failed']} 超限、{counts['invalid']} 无效。"
    )
    note = (
        "判定标准：|CINN−eager| ≤ 1e-5 + 0.01%×|eager|；训练要求整轮均值与逐批 loss 分项均通过，"
        "推理 loss/metric 按三次重复逐字段比较。耗时列为三次正式计时的中位数，"
        "加速比 = eager 耗时 ÷ CINN 耗时；推理加速比在 loss 或任意一个 metric/原始输出通过时采纳。"
    )

    sheet.merge_cells("B2:E2")
    title_cell = sheet["B2"]
    title_cell.value = title
    title_cell.font = Font(name=FONT, size=16, bold=True, color=PALETTE["id"][0])
    title_cell.alignment = Alignment(vertical="center")
    sheet.row_dimensions[2].height = 28
    sheet.merge_cells("B3:H3")
    sheet["B3"] = description
    sheet["B3"].font = Font(name=FONT, size=10, color="263E50")
    sheet.row_dimensions[3].height = 22
    sheet.merge_cells("B4:H4")
    sheet["B4"] = note
    sheet["B4"].font = Font(name=FONT, size=10, color="694D2C")
    sheet.row_dimensions[4].height = 20

    header_font = {
        theme: Font(name=FONT, size=10, bold=True, color=PALETTE[theme][0])
        for theme in PALETTE
    }
    header_fill = {
        theme: PatternFill("solid", fgColor=PALETTE[theme][1]) for theme in PALETTE
    }
    for index, header in enumerate(headers):
        cell = sheet.cell(row=6, column=index + 2, value=header)
        theme = classify(header)
        cell.font = header_font[theme]
        cell.fill = header_fill[theme]
        cell.alignment = Alignment(wrap_text=True, vertical="center", horizontal="center")
        cell.border = Border(bottom=Side(style="thin", color=PALETTE[theme][0]))
    sheet.row_dimensions[6].height = 36

    group_starts = {
        headers.index("训练判定（整轮严格容差）"),
        headers.index("推理 loss 判定（1e-5+0.01%）"),
    }
    for index, header in enumerate(headers):
        if re.fullmatch(r"metric\d+ 名称", header) or header == "推理原始输出最大绝对差":
            group_starts.add(index)

    speed_format = "[>=0.001]0.0000;[>0]0.00E+00;0.0000"
    float_format = "0.00000E+00"
    body_font = Font(name=FONT, size=10, color="263E50")
    previous_task = previous_family = None
    for row_index, values in enumerate(rows):
        excel_row = row_index + 7
        sheet.row_dimensions[excel_row].height = 18
        task, family = values[2], values[1]
        top = None
        top_columns = set()
        if previous_task is not None:
            if task != previous_task:
                top = Side(style="thin", color=PALETTE["id"][0])
                top_columns = {0, 1, 2}
            elif family != previous_family:
                top = DASHED
                top_columns = set(range(len(headers)))
        previous_task, previous_family = task, family

        for column_index, (header, value) in enumerate(zip(headers, values)):
            cell = sheet.cell(row=excel_row, column=column_index + 2, value=value)
            cell.font = body_font
            cell.alignment = Alignment(vertical="center")
            left = (
                Side(style="medium", color=PALETTE["id"][0])
                if column_index in group_starts
                else None
            )
            cell.border = Border(
                top=top if column_index in top_columns else None, left=left
            )
            if isinstance(value, float):
                cell.number_format = (
                    speed_format if classify(header) == "speed" else float_format
                )
            if value in STATUS_STYLES:
                fill, color = STATUS_STYLES[value]
                cell.fill = PatternFill("solid", fgColor=fill)
                cell.font = Font(name=FONT, size=10, color=color)

        widths = [
            min(66, max(13, text_width(header) + 3, min(text_width(value) + 2, 54)))
            for header, value in zip(headers, values)
        ]
        for column_index, width in enumerate(widths):
            column = get_column_letter(column_index + 2)
            current = sheet.column_dimensions[column].width or 0
            sheet.column_dimensions[column].width = max(current, width)

    for column_index, header in enumerate(headers):
        column = get_column_letter(column_index + 2)
        if sheet.column_dimensions[column].width is None:
            sheet.column_dimensions[column].width = max(13, text_width(header) + 3)

    sheet.freeze_panes = "C7"
    sheet.auto_filter.ref = f"B6:{last_col}{last_row}"
    workbook.save(path)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory written by run_accuracy_matrix.py (fixed batch)",
    )
    parser.add_argument(
        "--full-epoch-dir",
        type=Path,
        help="Directory written by run_accuracy_matrix.py --full-train-epoch",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        help="registered_accuracy_cases.json / full_epoch_cases.json",
    )
    parser.add_argument(
        "--retest-dir",
        type=Path,
        help="Optional fresh retest outputs that override fixed-batch results",
    )
    parser.add_argument("--xlsx", type=Path, default=None, help="Output .xlsx path")
    args = parser.parse_args()

    output_dir = args.output_dir.expanduser().resolve()
    comparisons = load_comparisons(output_dir)
    has_full_epoch = False
    if args.full_epoch_dir:
        full_epoch_dir = args.full_epoch_dir.expanduser().resolve()
        for key, value in load_comparisons(full_epoch_dir).items():
            comparisons[key] = value
            has_full_epoch = has_full_epoch or key[2] == "full_train_epoch"
    if args.retest_dir:
        retest_dir = args.retest_dir.expanduser().resolve()
        for key, value in load_comparisons(retest_dir).items():
            if key[2] == "loss_metric":
                comparisons[key] = value

    manifest = load_manifest(args.manifest) if args.manifest else {}
    for directory in (output_dir, args.full_epoch_dir):
        if directory:
            manifest.update(load_selection(directory))

    models = set(manifest) | {key[0] for key in comparisons}
    metadata = {model: model_metadata(model, manifest) for model in models}
    ordered = sorted(models, key=lambda model: sort_key(model, metadata))
    roots = [output_dir]
    if args.full_epoch_dir:
        roots.append(args.full_epoch_dir.expanduser().resolve())
    headers, rows = build_rows(ordered, metadata, comparisons, roots)

    output = (args.xlsx or output_dir / "cinn_report.xlsx").expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    counts = write_workbook(headers, rows, output, has_full_epoch)
    print(
        json.dumps(
            {"xlsx": str(output), "rows": len(rows), "status_counts": counts},
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
