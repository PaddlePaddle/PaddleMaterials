# CINN 全量注册权重的精度与性能批测

`run_accuracy_matrix.py` 默认读取生产 `MODEL_REGISTRY`，与原有
`run_registry_matrix.py` 使用同一份 CINN 支持清单。当前清单包含 81 个注册权重，
默认安排 78 个训练和 81 个推理测试对，共 159 对、318 个后端进程。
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

结构生成推理同时检查真实标签上的 loss 与生产 `Sample.metrics`。批测复用已加载的
模型，每轮从缓存中取出相同批次的独立副本。批测复用 `StructureSampler` 的采样和
后处理逻辑，按原顺序将预测结果交给指标计算。结构构建失败的样本仍计入评估分母。
每个用例在首次评估时加载 `SUMMetric` 的参考数据和辅助势，预热和正式测量时
复用同一评估器。每轮都重新采样、弛豫和计算指标。
loss 与采样指标分别计时，`sample_metric_seconds` 不计入 Trainer
的 `warm_seconds`，并逐轮检查指标。指标没有可评价结构、返回 NaN 或超时均不能通过。
报告还保存采样输入、配置、参考文件与辅助势 checkpoint 的指纹、样本数和扩散步数。
小样本数值对比不代表完整生成质量评估，不能用两步采样代替生产配置的完整扩散过程。

两个批测入口均支持 `--cache-root /writable/benchmark_cache`，在每个注册 case 下
私有解压模型包，并复用原缓存中的不可变 archive/vocabulary 文件。这样生成指标的
辅助 MatterSim 加载也不会与其他 case 竞争解压目录；原始 archive 和真实数据不被改写。

GE-GNN、CHGNet、MatterSim 和 SphereNet MD17 的 CINN 默认使用 AST
（`Execution.__init_params__.full_graph=true`）；其他工作流沿用包或 YAML 的执行配置，
未设置 `full_graph` 时使用 SOT。显式 `--override Execution.__init_params__.full_graph=...` 可覆盖默认选择；
同一编译配置会应用到两种后端的共同工作流，执行后端仍由调度器统一指定。

需要单独对照 MLIP 训练的 AST 和 SOT 时，可在同一份清单上分别运行以下命令。
`--mlip-train-capture` 只选择注册的 CHGNet、MatterSim、SphereNet MD17 的**训练**
捕获方式。全量任务同时包含训练与推理时，推理继续使用原注册策略。
示例沿用下节准备好的 `CINN_WORK`。

```bash
for capture in ast sot; do
  python benchmark/cinn/run_accuracy_matrix.py \
    --manifest "$CINN_WORK/registered_accuracy_cases.json" \
    --models chgnet_mptrj mattersim_1M mattersim_5M spherenet_md17_aspirin \
    --modes train --mlip-train-capture "$capture" --gpus 0 \
    --steps 1 --repeats 3 --warmup 1 --atol 1e-5 --rtol 1e-4 \
    --cache-root "$CINN_WORK/packages/accuracy" --output-dir "$CINN_WORK/mlip-$capture"
done
```

两种捕获方式均保留注册权重、真实标签和反向传播。逐后端记录与失败阶段可用于
区分编译或梯度错误以及执行完成后的 loss 超限。不同模式使用独立结果目录。

CHGNet 在所有模式下都使用 `paddle.matmul` 对晶胞施加应变、将分数坐标转为
笛卡尔坐标并计算周期偏移。
编译训练时（包括 SOT 和 AST），角度前向值使用原生 `acos`，一阶和二阶导数由
当前点的二阶泰勒展开计算。eager 训练和所有评估模式均直接使用原生 `acos`。
批测脚本单独为 CHGNet 的 CINN 训练设置 prim 反向分解白名单。

## GE-GNN

GE-GNN 在计算活度系数时需要对摩尔分数求导，因此使用 AST 捕获完整计算图。
两个注册包均使用仓库当前的数据配置和包内的模型及权重。
1edge 使用 fold 0 训练集和验证集，3edge 使用 all.csv 训练，用独立的 test.csv 评估。
以下命令从各文件取样进行后端对比，不用于报告全量精度。

```bash
work=output/cinn-gegnn
models=(gegnn_binary_activity_1edge gegnn_binary_activity_3edge)
python benchmark/cinn/prepare_inputs.py --work-dir "$work" --dataset binary_activity
python benchmark/cinn/prepare_registry.py --work-dir "$work" --models "${models[@]}"
python benchmark/cinn/run_accuracy_matrix.py \
  --manifest "$work/registered_accuracy_cases.json" --gpus 0 \
  --steps 1 --repeats 3 --warmup 1 --output-dir "$work/accuracy"
python benchmark/cinn/run_registry_matrix.py --models "${models[@]}" \
  --gpus 0 --repeats 3 --output_dir "$work/performance"
```

## 在新机器复现全量批测

在 Linux NVIDIA GPU 机器上检出本 PR 的完整源码。从 GitHub 检出评审中的版本可用
以下命令。要复测同一版本，保存并在后续运行中检出打印的 commit SHA。

```bash
git clone https://github.com/PaddlePaddle/PaddleMaterials.git
cd PaddleMaterials
git fetch origin refs/pull/337/head
git checkout --detach FETCH_HEAD
git rev-parse HEAD
```

以下环境命令对应 Linux x86_64、Python 3.10、CUDA 12.6 和 PaddlePaddle 3.3.1。使用可见的
NVIDIA GPU、兼容的驱动以及 C/C++ 编译器。可编辑安装会编译当前 Python 和 NumPy
对应的 MatterSim 扩展。模型包、词表、数据源和科学评估参考库的首次获取需要网络。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install paddlepaddle-gpu==3.3.1 -i https://www.paddlepaddle.org.cn/packages/stable/cu126/
python -m pip install -e .
python -c "import paddle; from ppmat.models.mattersim import threebody_indices; assert paddle.is_compiled_with_cuda() and paddle.base.is_compiled_with_cinn(); paddle.set_device('gpu:0'); print(paddle.__version__, paddle.device.cuda.get_device_name())"
```

在仓库根目录选一个持久的可写目录。以下示例用一张卡，`--gpus` 可设置为机器上
可用的卡号列表。先准备带标签的输入，再按当前机器的路径生成清单。两条批测命令
依次执行，各自保存正式计时、输入配置和逐模型日志。

```bash
export CINN_WORK="$PWD/output/cinn-reproduce"
export PADDLEMATERIALS_ASSET_HOME="$CINN_WORK/assets"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1

python benchmark/cinn/prepare_inputs.py --work-dir "$CINN_WORK"
python benchmark/cinn/prepare_registry.py --work-dir "$CINN_WORK"

python benchmark/cinn/run_registry_matrix.py \
  --gpus 0 --repeats 3 --cache-root "$CINN_WORK/packages/performance" \
  --diffnmr-train-csv "$CINN_WORK/inputs/diffnmr_full/train.csv" \
  --output_dir "$CINN_WORK/performance"

python benchmark/cinn/run_accuracy_matrix.py \
  --manifest "$CINN_WORK/registered_accuracy_cases.json" --gpus 0 \
  --steps 1 --repeats 3 --warmup 1 --seed 2026 --atol 1e-5 --rtol 1e-4 \
  --timeout 14400 --cache-root "$CINN_WORK/packages/accuracy" \
  --output-dir "$CINN_WORK/accuracy"
```

数据准备器从 `input_sources.json` 列出的 14 组公开归档提取固定记录，检查对应校验和。
首次下载训练与验证输入的源归档合计约 6.11 GB；模型包、展开的数据以及 SUM
参考库另占空间。
如果 GPU 机器只能访问部分上游站点，可先在能访问的机器准备同版本的原始归档，
按清单中的文件名放入目录，再执行
`prepare_inputs.py --work-dir "$CINN_WORK" --archive-dir /path/to/archives --offline`。
也可在联网机器准备好 `inputs/` 和 `datasets/` 后把这两个目录放到目标机器的
`$CINN_WORK` 下，重新执行 `prepare_registry.py` 以写入目标机的实际路径。
模型包、词表和 SUM 参考库使用各自的下载缓存。

每个权重的 eager 与 CINN 复用固定的带标签 batch。CHGNet 和 MatterSim 使用固定的 MPtrj 材料/帧 ID，
其中训练和验证的两个基准子集来自公开验证文件中的不同帧。它们用于核对后端的单步
loss 和执行时间。三维生成单次科学评估使用
8 个结构、1000 个采样步；ML2DDB 单次推理使用 1 个结构、2 步。DiffNMR 性能
入口仍用仓库示例谱图做完整反向扩散，`--diffnmr-train-csv` 为采样器提供计算原始
统计量所需的完整训练集。SUM 评估器自动按 `mattergen_mp2020` 获取并校验参考库。
精度入口写出 `selection.json`，性能入口写出两个后端各自的 launcher summary。
两个入口均保存 `comparison.csv` 和逐后端 JSON/log。跨机器比较耗时时，一并保留
运行命令、`git rev-parse HEAD` 和 `nvidia-smi -L` 的输出。

若要复现原性能入口的三轮独立进程测量，选定一张空闲 GPU，通过
`nvidia-smi topo -m` 查看该卡的 CPU affinity，将 launcher 绑定到对应 CPU 核。
沿用同一份权重与输入，把 `--repeats` 设为 10。每个 pass 按相同的权重顺序，用
`--models <注册名> --backend both` 逐个运行，使同一权重的 eager、CINN 相邻；
独立做三个 pass，每个 pass 和权重使用新的 `--output_dir`。每个后端先取进程内
10 次正式耗时的中位数，再取三个进程
中位数的中位数，最后计算 eager/CINN 比值。上面的默认命令采用单次启动、3 次
正式计时；比较两次运行时应选用相同的重复数、进程数和 CPU 绑定设置。

## 全量测试与选择模型

仅列出清单或查看默认计划时，以下两条命令使用标准库，不下载权重或启动 GPU。

```bash
python benchmark/cinn/run_accuracy_matrix.py --list-models
python benchmark/cinn/run_accuracy_matrix.py --dry-run
```

只复现一个 MEGNet 权重时，可以单独准备 MP2024 并校验这个权重的训练和验证输入。

```bash
SMOKE="$CINN_WORK/smoke"
python benchmark/cinn/prepare_inputs.py --work-dir "$SMOKE" --dataset mp2024
python benchmark/cinn/prepare_registry.py --work-dir "$SMOKE" --models megnet_mp2024_train_130k_e_form
python benchmark/cinn/run_accuracy_matrix.py --manifest "$SMOKE/registered_accuracy_cases.json" \
  --gpus 0 --steps 1 --repeats 3 --warmup 1 --seed 2026 --atol 1e-5 --rtol 1e-4 \
  --cache-root "$SMOKE/packages" --output-dir "$SMOKE/accuracy"
```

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
  --manifest "$CINN_WORK/registered_accuracy_cases.json" \
  --models chgnet_mptrj mattersim_1M --modes train
python benchmark/cinn/run_accuracy_matrix.py \
  --manifest "$CINN_WORK/registered_accuracy_cases.json" \
  --models chgnet_mptrj mattersim_1M --modes infer --eval-split val

# 共同覆盖两种后端的数据配置，可重复传入
python benchmark/cinn/run_accuracy_matrix.py \
  --manifest "$CINN_WORK/registered_accuracy_cases.json" \
  --models megnet_mp2018_train_60k_e_form \
  --override 'Dataset.train.sampler.__init_params__.batch_size=32' \
  --override 'Dataset.val.sampler.__init_params__.batch_size=32'

# 恢复相同配置、参数、源码和 GPU 的成功记录
python benchmark/cinn/run_accuracy_matrix.py \
  --manifest "$CINN_WORK/registered_accuracy_cases.json" \
  --steps 1 --repeats 3 --warmup 1 --timeout 14400 --gpus 0 \
  --cache-root "$CINN_WORK/packages/accuracy" --output-dir "$CINN_WORK/accuracy" --resume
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
它使用本地训练 YAML，不代表注册包及全部 81 个权重；未指定 checkpoint 时可使用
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

## 在完整原始训练集上运行一个 epoch

用 `prepare_epoch.py` 根据注册权重对应的训练配置准备完整训练划分并生成本机清单。
默认覆盖 78 个可训练权重；3 个 ML2DDB 权重仅参加推理。以下命令沿用前文的 Linux GPU 环境：

```bash
python -m pip install ijson==3.3.0
python benchmark/cinn/prepare_epoch.py --work-dir "$CINN_WORK/epoch"
python benchmark/cinn/run_accuracy_matrix.py --full-train-epoch \
  --manifest "$CINN_WORK/epoch/full_epoch_cases.json" --gpus 0,1 \
  --mlip-train-capture sot --timeout 86400 --cache-root "$CINN_WORK/packages/epoch" \
  --output-dir "$CINN_WORK/full_train_epoch"
```

用 `--models <注册名...>` 可以按权重准备和执行；用 `--output <路径>` 可以指定清单位置。
若已缓存对应的完整源归档，在准备命令中加入 `--archive-dir /path/to/archives --offline`。
数据准备器核验归档 SHA-256，将未准备权重和原因记在 `unprepared` 中；全部选定权重准备齐全后启动该清单。清单中的 `train_samples` 是该权重训练划分应有的样本数。
MP2024 和 JARVIS 按生产图构造和过滤后的 Dataset 长度计数。JARVIS 的训练划分使用
生产 `Trainer.seed`，worker 另存实际划分索引的 SHA-256。SphereNet 的 8 个 MD17
权重各使用对应分子的 1,000 个训练帧，按仓库规定的 RandomState(42) 初始化划分。
MatterSim 1M 和 5M 的公开训练配置各使用 10 帧高精度水数据进行微调，其原始预训练集
不在这两项工作流的覆盖范围内。

CHGNet 的 MPtrj 源训练 JSON 约 23 GB。准备器逐个材料读取原始帧，用持久 CPU 进程池调用生产
`BuildStructure` 和 `CHGNetGraphConverter`，每 1,024 帧写入一个含结构及图文件 SHA-256 的完成记录。
`--mptrj-workers N` 可调整进程数。若同一训练集已有可信的原生结构缓存，可指定
`--reuse-mptrj-structures /path/to/native_cache`（目录中包含 `structures/` 和
`build_structure_cfg.pkl`），准备器核对配置及分散抽取的原始结构，按原键读取其余结构。
同一任务中断后重新运行原命令会校验并沿用已完成的块；新的训练清单在完整生产缓存发布后列出该权重。
数据加载和训练继续使用 `MPTrjDataset`，需要为 1,263,476 个结构和相应图预留磁盘及 inode。

每个后端从相同注册权重、种子和新建优化器出发，流式调用生产
`BaseTrainer.train_epoch` 一次。保留原配置的 batch 大小、梯度累积和学习率调度，
设置 `drop_last=false` 以覆盖最后一个不满的 batch。报告校验训练集长度、batch 数、
优化器更新数、每个训练索引恰好出现一次、索引的顺序和全部 batch 内容 SHA-256。

`eager_epoch_seconds` 和 `cinn_epoch_seconds` 是各后端这一轮的同步墙钟秒数，
包含数据加载、输入哈希、逐批 loss 采集、反向传播、参数更新和首次编译。
数据集构建和 checkpoint 加载发生在计时前。每个 loss 分项的各个 batch 与 Trainer
整轮聚合值都按同一绝对和相对容差比较。梯度累积大于 1 时，Trainer 的聚合仅在更新
优化器的 microbatch 上累积；逐批轨迹包含每个 microbatch。每个后端 JSON 的 `batch_loss` 保存完整轨迹，
CHGNet 和 MatterSim M3GNet 的某一属性在整批没有标签时，生产模型省略该分项。worker 检查
原始标签，把该次分项记为 `null`。`batch_loss_summary` 按原始批号给出有效对比数、
双方缺测数和单方缺测数；单方缺测判为精度失败。总 loss 每批都必须有有限数值。
`comparison.csv` 给出整轮 loss、超限 batch 数、最大差所在的 batch（从 1 开始）和有效加速比。

## 生成 Excel 汇总报告

`build_report.py` 将批测输出汇总为单表工作簿（「最新覆盖」），每个注册权重一行：
训练整轮 loss 对照、推理 loss 与全部生产 metric 的逐字段对照、原始采样输出一致性
（ML2DDB）以及固定 batch 计时与加速比。metric 列按 metric1、metric2…位置展开，
每组的「名称」列写出该权重实际使用的字段；推理加速比在 loss 或任意一个
metric／原始输出通过时采纳，没有任何通过项时保留「精度未通过，倍率不采用」。
ML2DDB 等仅采样输出对照的权重，推理判定列显示原始输出一致性的整体结论，
并同样展示耗时比作为参考。

```bash
python -m pip install -r benchmark/cinn/requirements-report.txt
python benchmark/cinn/build_report.py \
  --manifest "$CINN_WORK/epoch/full_epoch_cases.json" \
  --output-dir "$CINN_WORK/accuracy" \
  --full-epoch-dir "$CINN_WORK/full_train_epoch" \
  --xlsx "$CINN_WORK/cinn_report.xlsx"
```

`--output-dir` 读取固定 batch 的 `comparison.json`，`--full-epoch-dir` 读取整轮
`comparison.json`（训练精度列优先使用整轮结果）。两个入口都会自动读取目录中的
`selection.json` 补充模型家族与任务分组；未登记的新模型按模型名前缀推断并排在已知
权重之后。只有固定 batch 结果时可省略 `--full-epoch-dir`，此时训练精度列退回固定
batch 判定。`--retest-dir` 可选，用于让后续复测结果覆盖固定 batch 的判定与计时。
`--output-dir` 也会扫描其中的逐案例 `comparison.json`，因此直接指向导出的结果目录
即可。

### 一键复现脚本

`reproduce_report.sh` 按顺序执行上述准备、固定 batch、整轮训练与报告生成步骤：

```bash
./benchmark/cinn/reproduce_report.sh
```

工作目录默认为 `./output/cinn-reproduce`，可用 `CINN_WORK` 修改；GPU 默认 `0`，可用
`CINN_GPUS` 修改（如 `CINN_GPUS=0,1`）。精度超限时批测入口按设计返回退出码 1，脚本会
容忍该退出码并继续生成报告。环境与依赖安装见上文“在新机器复现全量批测”。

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
