# CINN 全量注册权重的精度与性能批测

`run_accuracy_matrix.py` 默认读取生产 `MODEL_REGISTRY`，与原有
`run_registry_matrix.py` 使用同一份 CINN 支持清单。当前清单包含 79 个注册权重，
默认安排 76 个训练和 79 个推理测试对，共 155 对、310 个后端进程。
其中 3 个 ML2DDB 权重仅做推理，按已有 Sampler 比较原始数值输出与耗时；
未取得对应二维科学参考数据时，明确标记科学 metric 未评估，不声称 loss/metric 精度通过。
每个测试对包含两个独立后端进程；覆盖清单保留缺少配置、数据或 metric 的项目，
全量枚举不表示这些项目都已具备测试条件或都已通过。

| 入口或模式 | 精度检查 | 计时范围 |
| --- | --- | --- |
| `run_accuracy_matrix.py --modes train` | 每个 batch 的总 loss、所有分项及轮次汇总 | Trainer forward、loss、backward、optimizer step |
| `run_accuracy_matrix.py --modes infer` | 总 loss、所有分项、全部配置 metric | Trainer eval forward、loss、metric 更新与汇总 |
| `run_registry_matrix.py` | 原有注册权重性能测试 | Predictor/Sampler 预测或采样工作流 |

带标签评估 forward 与完整反向扩散采样是不同工作流。两种入口共用注册权重来源和
CINN 选择策略，计时范围分别记录，不能混合其加速比。原有性能入口的使用方法见
[上级说明](../README.md)。

## CINN 路径、模型与权重

`common.py` 集中维护注册表筛选、模型配置映射、默认权重选择和 AST/SOT 策略。
两个入口均通过模型已有 runtime boundary 调用
`ppmat.models.common.cinn.compile_cinn()`，最终进入
`paddle.jit.to_static(..., backend="CINN", full_graph=...)`。

注册权重模式使用与生产 Predictor/Sampler 相同的包下载、目录和配置解析函数，
从注册包读取实际 `Model`、Vocabulary、CLIP 与依赖配置，再通过生产
`save_load.load_pretrain()` 加载 checkpoint。缺省权重优先级沿用生产实现；
DiffNMR 沿用原有入口显式选择 `best.pdparams` 的规则。

本地训练 YAML 补充 Dataset、Trainer、Optimizer、Metric、Sample 等工作流设置，
不会用代表模型的结构、随机初始化参数或小样本统计值替换注册包模型与归一化参数。
结果记录注册名、包配置、实际 checkpoint 与模型配置的指纹，用于校验配对身份。
注册模式不能用 `checkpoint` 替换整个权重，也不能覆盖模型结构；若需选择包内的
其他权重，应设置 `weights_name`。现有依赖 checkpoint 的路径可按清单覆盖重定位。
匹配的新工作流可整体替换旧包的 `Sample.metrics` 组件，避免不同 metric 的参数混用。

结构生成推理同时检查真实标签上的 loss 与生产 `Sample.metrics`。后者通过同一个
已加载模型的 StructureSampler 采样、后处理、结构转换和科学指标计算，保留构造
失败的样本位置。loss 与采样指标分别计时；`sample_metric_seconds` 不计入 Trainer
的 `warm_seconds`，并逐轮检查指标。指标没有可评价结构、返回 NaN 或超时均不能通过。
报告还保存采样输入、配置、参考文件与辅助势 checkpoint 的指纹、样本数和扩散步数。
小样本数值对比不代表完整生成质量评估，不能用两步采样代替生产配置的完整扩散过程。

两个批测入口均支持 `--cache-root /writable/benchmark_cache`，在每个注册 case 下
私有解压模型包，并复用原缓存中的不可变 archive/vocabulary 文件。这样生成指标的
辅助 MatterSim 加载也不会与其他 case 竞争解压目录；原始 archive 和真实数据不被改写。

CHGNet、MatterSim 和 SphereNet MD17 的 CINN 默认使用 AST
（`Execution.__init_params__.full_graph=true`）；其他工作流沿用包或 YAML 的执行配置，
未设置 `full_graph` 时使用 SOT。显式 `--override Execution.__init_params__.full_graph=...` 可覆盖默认选择；
同一编译配置会应用到两种后端的共同工作流，执行后端仍由调度器统一指定。

## 环境与数据

需要 NVIDIA GPU、支持 CUDA/CINN 的 PaddlePaddle、项目依赖和编译扩展；
安装方法见 [上级说明](../README.md)。运行前检查：

```bash
python -c "import paddle; print(paddle.__version__, paddle.is_compiled_with_cuda(), paddle.base.is_compiled_with_cinn())"
```

后两项应为 `True True`。首次使用注册权重时会下载并缓存模型包，需要网络和
足够磁盘空间。按照对应配置准备真实标签数据；可通过清单或 `--override` 修改路径。
数据读取、Dataset 初始图构建、模型与 checkpoint 加载均在正式计时前完成。
模型调用内部的动态图构建仍在计时范围内。
以下命令在仓库根目录执行。

仅列出或规划任务不需要安装 Paddle，也不下载模型包、不启动 GPU 进程：

```bash
python benchmark/cinn/run_accuracy_matrix.py --list-models
python benchmark/cinn/run_accuracy_matrix.py --dry-run
```

## 全量测试与选择模型

先用一个注册权重完成小规模检查：

```bash
python benchmark/cinn/run_accuracy_matrix.py \
  --models megnet_mp2018_train_60k_e_form --gpus 0 \
  --steps 2 --repeats 2 --warmup 1 \
  --output-dir output/cinn_smoke
```

对同一注册清单运行精度批测与原有预测/采样性能批测：

```bash
python benchmark/cinn/run_accuracy_matrix.py \
  --gpus 1,2,3,5,6 --steps 3 --repeats 3 --warmup 1 \
  --atol 1e-5 --rtol 1e-4 \
  --output-dir output/cinn_accuracy

python benchmark/cinn/run_registry_matrix.py \
  --gpus 1,2,3,5,6 --repeats 3 \
  --output_dir output/cinn_registered_performance
```

不要同时执行两条命令来比较独立性能，以免争用 GPU 或并发解压同一模型包。
精度入口按注册权重分组：同一个包的训练、评估及 eager/CINN 在同一张 GPU 上
顺序运行；不同注册权重可在不同 GPU 上并行。这也避免生产加载函数重复解压时，
同一包的多个进程同时读写 checkpoint。

注册模式未显式覆盖 `cache_path` 时，Dataset 缓存写入当前案例、模式输出目录下的
`dataset_cache`，不同权重和模式使用独立目录；同一测试对的 eager/CINN 顺序复用
该目录。清单或命令行显式指定的缓存路径仍按调用方设置使用，需避免并行任务写入
同一目录。原始数据路径和完整数据集统计文件保持配置指定的位置。

`--models` 与 `--cases` 是同一个筛选选项；默认清单中应使用完整注册名。

```bash
# 只测训练或带标签推理
python benchmark/cinn/run_accuracy_matrix.py \
  --models chgnet_mptrj mattersim_1M --modes train
python benchmark/cinn/run_accuracy_matrix.py \
  --models chgnet_mptrj mattersim_1M --modes infer --eval-split test

# 共同覆盖两种后端的数据配置，可重复传入
python benchmark/cinn/run_accuracy_matrix.py \
  --models megnet_mp2018_train_60k_e_form \
  --override 'Dataset.train.sampler.__init_params__.batch_size=32' \
  --override 'Dataset.val.sampler.__init_params__.batch_size=32'

# 恢复相同配置、参数、源码和 GPU 的成功记录
python benchmark/cinn/run_accuracy_matrix.py \
  --output-dir output/cinn_accuracy --resume
```

默认 `seed=2026`。`--steps` 是每轮最多缓存的真实 batch 数，数据不足时使用
实际 batch 数，不循环填充；`--repeats` 是正式测量轮数。每轮重放相同输入，
并为可能原地修改图的模型制作深拷贝。`--timeout` 是单个后端进程的超时秒数。

## 显式代表配置与自定义清单

`cases.json` 保留 10 个模型系列的代表配置，用于显式冒烟检查：

```bash
python benchmark/cinn/run_accuracy_matrix.py \
  --preset representative --cases megnet chgnet \
  --gpus 0 --steps 2 --repeats 2 --warmup 1 \
  --output-dir output/cinn_representative
```

完整代表 preset 包含 18 个测试对，其中 DiffCSP/MatterGen 仅配置训练。
它使用本地训练 YAML，不代表注册包及全部 79 个权重；未指定 checkpoint 时可使用
固定随机初始化。默认注册权重模式则始终加载注册包实际权重。

`--manifest /absolute/path/my_cases.json` 可显式替换默认清单，不能与 `--preset`
同时使用。注册案例示例：

```json
{
  "cases": [
    {
      "name": "megnet_mp2018_train_60k_e_form",
      "registered_model": "megnet_mp2018_train_60k_e_form",
      "config": "property_prediction/configs/megnet/megnet_mp2018_train_60k_e_form.yaml",
      "weights_name": "best.pdparams",
      "modes": ["train", "infer"],
      "overrides": [
        "Dataset.train.dataset.__init_params__.path=/data/mp2018/train.json",
        "Dataset.val.dataset.__init_params__.path=/data/mp2018/val.json"
      ]
    }
  ]
}
```

注册案例的 `config` 可为 `null`，此时仅使用注册包自带配置；包中缺少标注工作流
要求时会记录 `unconfigured`。本地 `config` 仅作为训练/评估配置补充。

兼容原有配置方式：省略 `registered_model`，提供 `config`，可选择 `checkpoint`
或 YAML 的 `Trainer.pretrained_model_path`；此时不声明该案例对应某个注册权重。
`config`、`checkpoint` 的相对路径以仓库根目录为基准，YAML 数据路径也在仓库
根目录下解析。案例覆盖先应用，命令行覆盖后应用；`modes` 默认两种，`overrides`
默认为空。

训练沿用优化器、学习率调度、梯度累积和评估 metric 策略。势能评估保留求导；
训练只检查 loss，不运行训练 metric。测试为单进程单卡，不支持 AMP，配置为
`Trainer.use_amp=true` 时需显式共同覆盖为 false。恢复训练状态
`Trainer.resume_from_checkpoint` 不用于此测试。

`--resume` 不重新读取已跳过任务的数据或 checkpoint。修改了文件内容，或者
切换 Paddle/CUDA、编译参数、环境变量时，应使用新输出目录或取消恢复。

## 覆盖状态与精度判据

默认注册清单覆盖所有权重，ML2DDB 只安排推理。缺少本地映射配置时仍尝试注册包
自带配置；带标签模式缺少 Dataset、Trainer、训练 Optimizer、推理 Metric/Sample.metrics 或实际标签数据时，
记录原因和 `unconfigured`，保留在覆盖汇总中。不会用虚构 metric 填补缺失项。
生成科学指标还需要真实参考数据与相应的生产指标配置。ML2DDB 的
`inference_scope: sampling_only` 单独报告输出一致性，科学 metric 未评估。

- `passed`：数值、时序样本、身份和对应模式 CINN runtime 检查全部通过。
- `accuracy_failed`：后端完成执行，但逐项 loss/metric 超出容差或缺少有效值。
- `unconfigured`：选中的标注工作流缺少必要配置或数据，原因保留在结果中。
- `invalid`：崩溃、超时、记录缺失/损坏、身份不一致或无法形成可比测试对。

全量覆盖表示所有选中项均有报告行，不等于全部通过。单项失败或未配置不会阻止
其他注册权重继续运行；全部通过时退出码为 0，否则为 1。

1. eager/CINN 使用相同配置、种子和批次，校验初始 state dict、实际输入、
   Paddle、GPU 和源码身份；注册模式还校验包配置、checkpoint、模型配置指纹。
2. 先运行一整轮，记录 `first_seconds`（CINN 包含首次编译），再运行 `--warmup`
   轮。首次和预热均不计入正式 warm 数据；`warmup=0` 仍保留首次完整轮次。
3. 预热后恢复参数与 buffers，重建优化器/调度器，重置 Trainer 状态与随机种子，
   保留已编译 runtime。正式训练轮次连续更新参数；推理保持 eval 模式。
4. 正式轮次逐 batch、逐 loss 分项比较
   `abs(cinn-eager) <= atol + rtol*abs(eager)`，推理额外检查全部配置 metric。
   使用每轮原始值判断，不以各轮均值替代；batch loss 键为 `loss/batch_000000` 等，
   避免不同 batch 的误差在聚合时抵消。
5. CUDA 在计时区间前后同步。`eager_ms_per_step` / `cinn_ms_per_step` 为正式轮次
   总耗时中位数除以实际 batch 数，梯度累积时仍以 microbatch 为单位。计时包含
   输入拷贝、Trainer 循环及日志，普通推理还包含 metric；生成 Sample.metrics 在独立阶段
   计时，不混入 loss 计时。不等同于纯 GPU kernel 延迟。
6. `speedup = eager warm median / cinn warm median`；仅 `passed` 行输出加速比。
   数值失败时保留耗时供定位。

`warm` 表示首次调用和预热之后的计时，不保证所有输入形状或动态拓扑都已完成
编译。变化的执行路径仍可能触发图捕获、优化或编译，应同时查看各轮原始耗时，
确认测量是否稳定。

这些检查验证固定输入上的数值一致性，不代表完整训练收敛或完整测试集精度。
首次调用、后续编译和系统负载可能影响延迟，应结合全部样本评估结果。

## 输出与本地保存

```text
output/cinn_accuracy/
├── selection.json
├── megnet_mp2018_train_60k_e_form/
│   ├── train/
│   │   ├── eager.json / cinn.json
│   │   ├── eager.request.json / cinn.request.json
│   │   └── eager.log / cinn.log
│   └── infer/...
├── comparison.json
├── comparison.csv
└── comparison.md
```

`comparison.json` 记录本次所选的全部测试对，以及注册权重覆盖统计：请求项数、
已报告项数、缺失记录、每个权重各模式状态和未配置/失败数量。CSV/Markdown 提供
逐项精度状态、loss/metric、误差、warm 耗时和加速比。缺失后端也会保留相应报告行，
不会缩小覆盖清单。只汇总本次选择，避免混入目录中的旧案例。

本地已有结果可以重新汇总：

```bash
python benchmark/cinn/accuracy_report.py \
  --root output/cinn_accuracy --atol 1e-5 --rtol 1e-4
```

数据、模型缓存、原始 JSON/log、CSV、实测报告和校验产物只在本地保存，不加入
源码提交。仓库说明仅描述入口、接口和计量口径。

CPU 环境下可运行调度及注册加载回归测试：

```bash
python -m unittest discover -s test -p test_cinn_accuracy_benchmark.py
python -m unittest discover -s test -p test_cinn_registry_catalog.py
python -m unittest discover -s test -p test_cinn_registered_worker.py
```
