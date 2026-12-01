# CINN 训练、推理精度与性能批测

`run_accuracy_matrix.py` 对同一 YAML 工作流分别执行 eager（关闭 CINN）和
CINN（开启 CINN），输出训练/推理精度及性能对比。它复用生产代码的
`BaseTrainer.train_epoch` / `eval_epoch`，适用于已有模型配置和带标签数据集。

2026-12-01 的 [PR #337 代码 A100 复测](A100_PR337_RESULTS_20261201.md)
测试了提交 `5535c69`：18 项中 16 项通过，CHGNet/MatterSim 的 AST 训练仍因
`pd_op.gather_nd_grad` 缺少梯度失败；两者 AST 推理通过。其他案例使用 SOT。
报告给出逐项耗时、加速比、loss/metric 误差和首次调用成本。

此前源码快照的 SOT 主矩阵、AST/Prim 补测和 DimeNet++ 隔离复测保留在
[历史 A100 报告](A100_RESULTS_20261201.md)，两份报告的数值对应各自的源码与配置。

| 模式 | 精度检查 | 计时范围 |
| --- | --- | --- |
| `train` | 每个 batch 的总 loss、所有分项及轮次汇总 | forward、loss、backward、optimizer step |
| `infer` | 总 loss、所有 loss 分项、配置中的所有 metric 输出 | eval forward、loss、metric 更新与汇总 |

原有 `run_registry_matrix.py` 仍用于注册权重的预测/采样耗时测试。新入口的推理
指**带标签的评估 forward**；完整反向扩散采样耗时请使用原有入口。

## CINN 启动路径与 SOT / AST

新入口 `run_accuracy_matrix.py` 调度 `benchmark_config.py`，后者通过
`BaseTrainer` 应用 `Execution` 配置，再进入模型已有的 runtime boundary 和
`ppmat.models.common.cinn.compile_cinn()`；最终调用
`paddle.jit.to_static(..., backend="CINN", full_graph=...)`。新入口复用现有 CINN
后端，但不会调用原有 `benchmark_registered.py` 的注册权重预测/采样工作流。

`Execution.__init_params__.full_graph=false`（未配置时的默认值）使用 SOT，
`true` 使用 AST。MLIP 推理需要对齐 AST 时，应显式传入：

```bash
--override Execution.__init_params__.full_graph=true
```

PR #337 的 A100 复测为 CHGNet/MatterSim 显式选择 AST，其余案例使用 SOT。
两个势能模型推理通过、训练失败；Prim 补测属于历史源码快照。原有注册权重
入口已为势能推理选择 AST；新入口保留 YAML/命令行的显式配置，便于分别评估
两种捕获方式。

## 准备环境和数据

需要 NVIDIA GPU、支持 CUDA/CINN 的 PaddlePaddle，以及项目依赖和编译扩展，
安装步骤见 [上级说明](../README.md)。先检查：

```bash
python -c "import paddle; print(paddle.__version__, paddle.is_compiled_with_cuda(), paddle.base.is_compiled_with_cinn())"
```

后两项应为 `True True`。按照每个模型的配置说明准备训练集、验证集或测试集，
数据路径保持 YAML 默认值，或使用 `--override` 修改。数据、图构建和权重加载
在计时前执行，首次建图可能耗时较长，可用 `--timeout` 调整单个进程的超时秒数。
下列命令均在 PaddleMaterials 仓库根目录执行。

## 一条命令批测

先用一个模型完成冒烟测试：

```bash
python benchmark/cinn/run_accuracy_matrix.py \
  --cases megnet --gpus 0 \
  --steps 2 --repeats 2 --warmup 1 \
  --output-dir output/cinn_smoke
```

对默认清单执行完整批测：

```bash
python benchmark/cinn/run_accuracy_matrix.py \
  --gpus 0 --steps 10 --repeats 5 --warmup 1 \
  --atol 1e-5 --rtol 1e-4 \
  --output-dir output/cinn_accuracy
```

默认清单 `cases.json` 包含 MEGNet、ComFormer、DimeNet++、SphereNet QM9、CHGNet、
MatterSim、SFIN、DiffNMR、DiffCSP 和 MatterGen 的代表配置。各案例的 GPU 测试状态、
数据范围及性能结果见上述 A100 报告。默认 DiffCSP/MatterGen
配置未提供评估 metric，因此仅列入 `train`；若要添加它们的 `infer`，应先在
配置中提供适用于评估 forward 的 metric，脚本会拒绝空 metric。

常用选项：

```bash
# 不需要安装 Paddle：检查案例、模式、配置路径及请求参数
python benchmark/cinn/run_accuracy_matrix.py --dry-run

# 只测训练 / 只测带标签推理
python benchmark/cinn/run_accuracy_matrix.py --cases megnet chgnet --modes train
python benchmark/cinn/run_accuracy_matrix.py --cases megnet chgnet --modes infer --eval-split test

# 多 GPU：每个 eager/CINN 对在同一 GPU 上顺序执行；每张 GPU 同时只运行一个进程
python benchmark/cinn/run_accuracy_matrix.py --gpus 0,1 --cases megnet chgnet mattersim

# 修改两种后端共同使用的配置，可多次传入；案例专属修改请放入 manifest
python benchmark/cinn/run_accuracy_matrix.py --cases megnet \
  --override 'Dataset.train.sampler.__init_params__.batch_size=32' \
  --override 'Dataset.val.sampler.__init_params__.batch_size=32'

# 断点续测：复用同配置、参数、脚本源码和 GPU 的成功记录
python benchmark/cinn/run_accuracy_matrix.py --output-dir output/cinn_accuracy --resume
```

默认 `seed=2026`。`--steps` 是每一轮最多缓存的真实 batch 数，数据不足时使用
实际 batch 数，不循环填充；`--repeats` 是正式测量轮数。每轮按相同顺序重放
缓存的 batch，复用数据但为可能原地修改图的模型制作深拷贝。两种后端的批次
内容哈希不一致时，该对结果不参与有效比较。

训练和推理各运行在独立进程中；推理从该案例的初始权重/指定 checkpoint
开始。默认初始化权重可用于验证算子数值一致性；若要检查已训练模型的精度，
请在案例中指定 checkpoint 或使用 YAML 的 `Trainer.pretrained_model_path`。

## 自定义案例清单

`--manifest /absolute/path/my_cases.json` 可以替换默认清单：

```json
{
  "cases": [
    {
      "name": "megnet_e_form",
      "config": "property_prediction/configs/megnet/megnet_mp2018_train_60k_e_form.yaml",
      "modes": ["train", "infer"],
      "checkpoint": "/data/megnet/best.pdparams",
      "overrides": [
        "Dataset.train.dataset.__init_params__.path=/data/mp2018/train.json",
        "Dataset.val.dataset.__init_params__.path=/data/mp2018/val.json"
      ]
    }
  ]
}
```

`config` 和 `checkpoint` 的相对路径以**仓库根目录**为基准；YAML 内的数据路径
也以仓库根目录为工作目录解析。`checkpoint` 可省略，`modes` 默认两种模式，
`overrides` 默认为空。清单内的覆盖先应用，命令行 `--override` 后应用。
后端由脚本统一选择，不受 YAML 中 `Execution.backend` 的原值影响。

沿用 YAML 的优化器、学习率调度、梯度累积、评估 metric 策略以及
`Trainer.eval_with_no_grad`，因此 CHGNet/MatterSim 等模型可在评估中保留求导。
训练仅计算 loss，不运行训练 metric；单进程单卡运行，不支持 AMP，遇到
`Trainer.use_amp=true` 时需显式用共同覆盖将其设为 false。恢复训练状态
`Trainer.resume_from_checkpoint` 不用于此测试；请加载固定的预训练权重。

`--resume` 的复用条件包含配置、测试参数、源码和 GPU，但不会重新读取已跳过
任务的数据集或 checkpoint。若修改了这些文件的内容，或切换 Paddle/CUDA 环境、
编译选项、环境变量，应使用新的输出目录或移除 `--resume` 重新运行。

本次 A100 上已验证的势能模型推理配置为：

```bash
python benchmark/cinn/run_accuracy_matrix.py \
  --cases chgnet mattersim --modes infer \
  --override Execution.__init_params__.full_graph=true
```

CHGNet/MatterSim 的训练在此次 Paddle 3.3.1 软件栈上仍有二阶梯度错误；
当前提交的 AST 训练失败记录见 PR 复测报告；额外启用 `FLAGS_prim_all=true`
的训练失败记录属于历史快照，见历史报告。

## 精度及性能口径

1. 关闭/开启 CINN 使用相同配置、种子和数据顺序，分别记录解析后配置、初始
   state dict 和实际输入的哈希。哈希或 Paddle 版本、GPU、源码修订不一致时
   标记 `invalid`，不计算加速比。
2. 先运行一整轮，记录 `first_seconds`（CINN 包含首次编译），再运行 `--warmup`
   轮。每轮覆盖整个缓存子集，预热各种 batch 形状。首次和预热均不计入 warm
   性能数据。`warmup=0` 时仍保留首次完整轮次作为预热。
3. 预热后恢复参数与 buffers，重新创建 optimizer/scheduler、重置 Trainer
   状态和随机种子，保留已编译 runtime。正式训练从相同初始权重重新开始，
   各测量轮连续更新参数；推理沿用 eval 模式。计时区间前后同步 CUDA。
4. 每个正式轮次分别记录每个 batch 的 loss、所有分项以及该子集的 loss 与
   metric 汇总值，逐 batch、逐项、逐轮判断
   `abs(cinn - eager) <= atol + rtol * abs(eager)`，不以各轮均值替代逐轮比较。
   batch loss 使用 `loss/batch_000000` 等键，防止不同 batch 的误差在均值中
   抵消。原始值、最大绝对/相对差异在 JSON 中给出；这是一项固定子集的精度一致性
   检查，并非完整训练收敛或完整测试集精度评估。
5. `eager_ms_per_step` / `cinn_ms_per_step` 是各轮 warm 总耗时的中位数除以
   **实际 batch 数**。梯度累积大于 1 时，单位仍是 microbatch。计时包含缓存
   输入拷贝、Trainer 循环和日志开销；推理还包含 metric，适合比较同一工作流，
   不等同于纯 GPU kernel 延迟。数据读取、图构建、权重加载、首次编译及状态
   恢复不在 warm 计时内。计时结果较短时可增加 `--steps` 和 `--repeats`。
6. `speedup = eager warm median / cinn warm median`；大于 1 表示开启 CINN
   更快。只有 `status=passed` 才同时满足精度和可比性要求。`accuracy_failed`
   行保留耗时供定位，不输出加速比。

缺少任一后端、缺少 loss/metric、非有限数、结果损坏、超时、崩溃或没有进入
对应模式的 CINN runtime 都不会被当作通过。单案例失败后继续执行其他案例，
最后退出码为 1；全部通过时退出码为 0。控制台和每个子进程的 `.log` 可定位错误。

## 输出与重新汇总

```text
output/cinn_accuracy/
├── selection.json
├── megnet/
│   ├── train/
│   │   ├── eager.json / cinn.json
│   │   ├── eager.request.json / cinn.request.json
│   │   └── eager.log / cinn.log
│   └── infer/...
├── comparison.json
├── comparison.csv
└── comparison.md
```

汇总展示案例、模式、精度状态、开启前/后的 loss 中位数、loss 最大绝对差、
warm ms/batch、加速比，以及首次调用耗时。CSV 的 `eager_metric` / `cinn_metric`
列包含各 metric 在正式轮次间的中位数（JSON 字典）；逐项 loss/metric 的原始值和误差详见
`comparison.json`。批测只汇总本次选择，避免混入目录中的旧案例。

已有结果可独立调整精度阈值重新汇总（此命令扫描目录内所有结果对）：

```bash
python benchmark/cinn/accuracy_report.py \
  --root output/cinn_accuracy --atol 1e-5 --rtol 1e-4
```

CPU 环境下可运行调度及报告回归测试：

```bash
python -m unittest discover -s test -p test_cinn_accuracy_benchmark.py
```
