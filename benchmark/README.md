# PaddleMaterials 性能测试

本目录的两个 CINN 批测入口使用同一份生产注册表和支持策略，默认覆盖全部
79 个 CINN 注册权重。InfGCN 仅支持 eager，不在 CINN 清单中。

| 入口 | 工作流 | 输出用途 |
| --- | --- | --- |
| `cinn/run_registry_matrix.py` | 已有 Predictor/Sampler 的预测或采样 | 注册权重推理/采样耗时与 eager/CINN 对比 |
| `cinn/run_accuracy_matrix.py` | 生产 Trainer 的训练与带标签评估 | 训练 loss、推理 loss/metric、数值误差与耗时对比 |

默认精度入口安排 76 个训练与 79 个推理测试对，共 155 对。3 个 ML2DDB 权重仅
比较已有 Sampler 的推理数值输出与耗时，并单独标记二维科学 metric 是否具备参考数据。
缺少必要配置、真实标签数据或 metric 的项目仍保留在覆盖清单中，标明
`unconfigured`，不算通过。原有预测/采样与带标签评估的计时范围不同，分别汇总。
完整配置、状态定义与精度口径见 [CINN 精度与性能批测](cinn/README.md)。
结构生成的真实 `Sample.metrics` 与带标签 loss 分别计时、逐轮比较；不把采样指标
替换为虚构的 Trainer 属性指标。两个入口可用 `--cache-root` 隔离每个 case 的解压目录。

## 目录

```text
benchmark/
├── README.md
└── cinn/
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

`common.py` 集中维护 CINN 注册表筛选、配置映射、默认权重和 AST/SOT 策略。
CHGNet、MatterSim、SphereNet MD17 使用 AST 默认路径。两个入口都从对应注册包
加载实际模型结构和预训练权重，不以另一份代表配置的随机模型替代注册权重。
`cases.json` 的 10 系列代表配置仅供精度入口显式选择
`--preset representative`，不是默认全量清单。

## 环境准备

实际运行需要 NVIDIA GPU，以及同时启用 CUDA 和 CINN 的 PaddlePaddle：

```bash
python -m pip install -r requirements.txt
python setup.py build_ext --inplace
python -m pip install -e .
python -c "import paddle; print(paddle.__version__, paddle.is_compiled_with_cuda(), paddle.base.is_compiled_with_cinn())"
```

后两项应为 `True True`。首次执行会下载并缓存未缓存的注册模型包，需要网络和
足够磁盘空间。精度入口还需准备对应数据集及真实标签，使用清单或配置覆盖设置路径。

## 全量批测

以下命令分别运行两种工作流；性能比较时不要同时启动它们争用资源：

```bash
# 全部注册权重：原有预测/采样性能
python benchmark/cinn/run_registry_matrix.py \
  --gpus 1,2,3,5,6 --repeats 3 \
  --output_dir output/cinn_registered_performance

# 同一注册清单：训练 loss 和带标签推理 loss/metric
python benchmark/cinn/run_accuracy_matrix.py \
  --gpus 1,2,3,5,6 --steps 3 --repeats 3 --warmup 1 \
  --output-dir output/cinn_accuracy
```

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

## 输出与保存

原有预测/采样性能入口写出：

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
