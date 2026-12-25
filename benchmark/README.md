# PaddleMaterials 性能测试

[随机数据测试](#随机数据测试)用固定的合成输入和随机初始化权重比较动态图与 CINN，
覆盖 10 个模型的 12 个用例，无需下载数据集或模型包。
[全量批测](#全量批测)的两个入口使用同一份生产注册表和支持策略，默认覆盖全部
79 个 CINN 注册权重。InfGCN 仅支持 eager，不在 CINN 清单中。

| 入口 | 工作流 | 输出用途 |
| --- | --- | --- |
| `cinn/run_synthetic.py` | 固定随机输入的推理与训练 | 比较推理输出、训练首末步 loss 和稳态平均耗时 |
| `cinn/run_registry_matrix.py` | 已有 Predictor/Sampler 的预测或采样 | 注册权重推理/采样耗时与 eager/CINN 对比 |
| `cinn/run_accuracy_matrix.py` | 生产 Trainer 的训练与带标签评估 | 训练 loss、推理 loss/metric、数值误差与耗时对比 |

注册权重的精度入口默认安排 76 个训练与 79 个推理测试对，共 155 对。3 个 ML2DDB 权重仅
比较已有 Sampler 的推理数值输出与耗时，并单独标记二维科学 metric 是否具备参考数据。
缺少必要配置、真实标签数据或 metric 的项目仍保留在覆盖清单中，标明
`unconfigured`，不算通过。原有预测/采样与带标签评估的计时范围不同，分别汇总。
完整配置、状态定义与精度口径见 [CINN 精度与性能批测](cinn/README.md)。
结构生成的真实 `Sample.metrics` 与带标签 loss 分别计时、逐轮比较；不把采样指标
替换为虚构的 Trainer 属性指标。两个全量批测入口可用 `--cache-root` 隔离每个 case 的解压目录。

## 目录

```text
benchmark/
├── README.md
└── cinn/
    ├── run_synthetic.py
    ├── synthetic_cases.py
    ├── prepare_inputs.py
    ├── prepare_registry.py
    ├── common.py
    ├── benchmark_registered.py
    ├── run_registry_matrix.py
    ├── compare_backends.py
    ├── benchmark_config.py
    ├── run_accuracy_matrix.py
    ├── accuracy_report.py
    ├── cases.json
    ├── README.md
    └── fixtures/
```

`run_synthetic.py` 是随机数据测试的统一入口，使用 `--cases` 选择用例。
`synthetic_cases.py` 集中定义模型、随机输入、编译边界和训练损失。

`common.py` 集中维护 CINN 注册表筛选、配置映射、默认权重和 AST/SOT 策略。
CHGNet、MatterSim、SphereNet MD17 使用 AST 默认路径。两个全量批测入口默认从对应注册包
加载实际模型结构和预训练权重，不以另一份代表配置的随机模型替代注册权重。
`cases.json` 的 10 系列代表配置仅供精度入口显式选择
`--preset representative`，不是默认全量清单。

## 环境准备

实际运行需要 NVIDIA GPU、启用 CUDA 和 CINN 的 PaddlePaddle、与当前 Python
匹配的 MatterSim 扩展。在仓库根目录安装项目。

```bash
python -m pip install -r requirements.txt
python setup.py build_ext --inplace
python -m pip install -e .
```

运行以下命令确认环境。

```bash
python -c "import paddle; print(paddle.__version__, paddle.is_compiled_with_cuda(), paddle.base.is_compiled_with_cinn())"
```

运行 CINN 时，后两项应输出 `True True`。全量批测还需为注册包和数据准备可写缓存。

## 随机数据测试

沿用 [PaddleScience #1276](https://github.com/PaddlePaddle/PaddleScience/pull/1276)
的测试流程。每个用例在同一张 GPU 上依次启动动态图（`dynamic`）和 CINN
（`cinn`）两个独立进程，共用初始权重、输入和标签。两个进程都将 Dropout 层的
丢弃概率设为 0，避免随机掩码影响数值比较。无需下载数据集或预训练权重。

### 运行示例

```bash
# 查看全部用例
python benchmark/cinn/run_synthetic.py --list

# 在 GPU 0 上运行全部用例，默认测试推理和训练
python benchmark/cinn/run_synthetic.py

# 指定用例和 GPU，每张卡同时运行一个用例
python benchmark/cinn/run_synthetic.py --cases megnet,chgnet --devices 0,1

# 只测推理，预热 10 次，再计时 50 次
python benchmark/cinn/run_synthetic.py --iters 50 --warmup 10 --stages infer

# 首次运行保存输入，第二次从同一目录复用
python benchmark/cinn/run_synthetic.py --cases megnet --output-dir copied
python benchmark/cinn/run_synthetic.py --cases megnet --output-dir copied --reuse-inputs
```

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `--list` | 关闭 | 列出可用用例后退出 |
| `--cases` | `all` | 用逗号分隔用例名 |
| `--devices` | `0` | 用逗号分隔 GPU 编号 |
| `--stages` | `infer,train` | 可单独选择 `infer` 或 `train` |
| `--warmup` | `5` | 每阶段预热次数，至少 1 次 |
| `--iters` | `20` | 每阶段稳态计时次数，至少 2 次 |
| `--timeout` | `1800` | 每个子进程的超时时间，单位为秒 |
| `--infer-rtol` | `1e-3` | 推理输出的最大相对误差阈值 |
| `--train-first-rtol` | `1e-3` | 训练首步 loss 的相对误差阈值 |
| `--train-final-rtol` | `1e-2` | 训练末步 loss 的相对误差阈值 |
| `--python` | 当前 Python 解释器 | 启动子进程的解释器路径 |
| `--output-dir` | `benchmark/cinn/outputs/<时间戳>` | 结果和输入目录 |
| `--reuse-inputs` | 关闭 | 让动态图进程也读取已保存的权重和数据 |

### 用例与编译边界

`synthetic_cases.py` 定义 10 个模型的 12 个用例。随机种子固定为 2024，每批
2 个样本。三维结构各含 8 个原子，DiffNMR 分子图填充至 8 个节点。合成标签
用于比较两个后端的数值一致性，无法衡量模型在真实材料上的预测精度。

| 用例 | 输入与预测目标 |
| --- | --- |
| `megnet`、`comformer`、`dimenetpp` | 周期晶体图，预测每原子形成能 |
| `dimenetpp_molecule`、`spherenet` | 非周期分子图，预测能量 |
| `spherenet_force`、`mattersim` | 分子图或晶体图，预测能量和原子力 |
| `chgnet` | 晶体图，预测每原子能量、力、应力和磁矩，关闭组成能基线 |
| `sfin` | 64 × 64 单通道随机图像，加噪后预测原图 |
| `diffcsp` | 带扰动的晶格和分数坐标、原子类型、离散时间步，预测晶格和坐标噪声 |
| `mattergen` | 带扰动的周期晶体、部分掩码的原子类型、连续时间，输出晶格、坐标和元素类别分数 |
| `diffnmr` | 变长氢谱、碳谱和带噪分子图，输出谱嵌入、原子和键的类别分数 |

CINN 使用模型已有的编译入口。常规用例编译 `forward`，计算原子力时保留
推理所需的梯度。扩散用例固定时间步和带噪输入，每次迭代执行单步去噪。
建图、加噪和完整采样循环不计入耗时。

- DiffCSP 的 `denoise_step` 复用时间嵌入、晶体内全连接边和周期分数坐标差。
- MatterGen 的 `denoise_step` 复用 GemNet-T 周期图、反向边索引和三元组。
- DiffNMR 依次执行 `spectrum_encoder` 和 `denoise_step`，每步重新计算谱嵌入。

MatterGen 和 DiffNMR 使用缩小的网络配置。完整采样流程见[全量批测](#全量批测)。

### 精度与性能

- 推理比较最后一次输出。对每个输出张量计算
  `max(abs(cinn - dynamic)) / max(max(abs(dynamic)), 1e-12)`，
  取各张量的最大值，要求不超过 `--infer-rtol`。
- 训练从初始权重开始，每步执行前向、损失计算、反向传播和 Adam 更新
  （学习率 `1e-3`）。按 `abs(cinn - dynamic) / max(abs(dynamic), 1e-12)`
  计算每步 loss 的相对误差。首步（预热第 1 步）和末步误差分别不能超过
  `--train-first-rtol` 和 `--train-final-rtol`。
  全程最大误差也会记录，仅供排查。
- 每步同步设备后记录耗时。首次耗时单独记录，稳态平均值、中位数和标准差
  均排除预热。各阶段加速比为动态图稳态平均耗时除以 CINN 稳态平均耗时。

### 结果与状态

`summary.md` 列出每个用例的误差、动态图和 CINN 耗时（毫秒）、加速比及状态
汇总。`summary.json` 保存运行参数和各用例的分阶段结果。脚本在单个用例失败后
继续执行，自动化流程请读取 `summary.json` 中的 `cases[].status` 判断结果。

每个用例子目录保存 `dynamic.log`、`cinn.log`、`init.pdparams` 和 `batch.npz`。
两份日志末尾的 `[CINN_TEST_RESULT]` 记录各阶段的耗时统计和逐步训练 loss。
推理阶段另存 `infer_dynamic.npz` 和 `infer_cinn.npz`。跨机器复用输入时，
请复制整个用例子目录，包括 PGL 图用例的 `graph/`。如果目录中只有旧版
`init.npz`，请先去掉 `--reuse-inputs` 运行一次，生成新的输入和权重。

| 状态 | 含义 |
| --- | --- |
| `PASS` | 所选阶段精度均通过且加速比均不低于 1 |
| `SLOWER` | 精度通过，至少一个阶段的加速比低于 1 |
| `ACC_FAIL` | 至少一个阶段未通过精度检查 |
| `CASE_ERROR` | 动态图进程失败或超时 |
| `CINN_ERROR` | CINN 进程失败或超时 |

## 全量批测

新机器的安装、官方带标签数据准备、注册清单生成，以及原性能与精度批测命令见
[CINN 全量批测使用说明](cinn/README.md#在新机器复现全量批测)。生成的清单用于
精度入口的 `--manifest`，原性能入口复用相同来源的 DiffNMR 全训练集统计。

精度入口按注册权重分组，同一包的训练/评估和 eager/CINN 在同一 GPU 上顺序执行，
不同权重可以并行。比较不同运行时，应保持 GPU、并发数、输入和系统负载一致。
注册模式默认将 Dataset 缓存隔离到各案例、模式的输出目录；显式覆盖缓存路径时，
应确保并行任务不会写入同一目录。
模型内部的动态图构建计入耗时；预热后的计时也可能包含新执行路径的编译，应保留
并检查各轮原始值。

先查看清单或选择一个权重进行小规模检查：

```bash
python benchmark/cinn/run_accuracy_matrix.py --list-models
python benchmark/cinn/run_accuracy_matrix.py --dry-run

python benchmark/cinn/run_registry_matrix.py \
  --models chgnet_mptrj --gpus 0 --repeats 1 \
  --output_dir output/cinn_performance_smoke

python benchmark/cinn/run_accuracy_matrix.py \
  --models chgnet_mptrj --gpus 0 --steps 2 --repeats 2 --warmup 1 \
  --output-dir output/cinn_accuracy_smoke
```

精度入口的 `--models` 与 `--cases` 等价，默认选择时使用完整注册名。
`--list-models`、`--dry-run` 不下载模型包或启动 GPU；精度入口的列表/计划检查
使用标准库读取生产注册表，无需安装 Paddle。两个入口均支持 `--resume`，但结果
复用条件不同；精度入口的要求见 [详细说明](cinn/README.md)。

### 输出与保存

预测/采样性能入口的默认输出目录如下。

```text
output/cinn_registered_performance/
├── eager/<model>.json
├── cinn/<model>.json
├── logs/eager/<model>.log
├── logs/cinn/<model>.log
├── eager_launcher_summary.json
├── cinn_launcher_summary.json
├── comparison.json
└── comparison.csv
```

精度入口按注册权重和模式分目录保存请求、后端结果与日志，并生成
`selection.json`、`comparison.json`、`comparison.csv`、`comparison.md`。
注册覆盖统计包含所有选中项及缺失、未配置和失败原因。

`first_seconds` 记录首次完整调用或轮次，CINN 下包含首次编译；`warm_seconds`
保存正式耗时样本，加速比定义为 eager/CINN 的 warm 中位数之比。不同入口的
工作流不同，首次耗时、warm 耗时和采样范围应结合各自说明解释。

用户数据、模型缓存和所有实测结果（JSON、log、CSV、报告）仅保存在本地输出目录，
不提交到 Git。这里的文档仅说明如何运行与解释接口，不保存某次测试成绩。
