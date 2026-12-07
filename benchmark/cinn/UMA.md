# UMA 动态图 / CINN 训练与推理

从 PaddleMaterials 根目录执行，使用仓库依赖、支持 CUDA/CINN 的 Paddle 和单卡 GPU。先按仓库安装说明构建 MatterSim 的 Cython 扩展。正式 `interatomic_potentials/configs/uma/` 两份配置对应完整4层、128通道模型。权重必须与当前配置完全匹配，入口拒绝部分加载。

## 配对运行

下载匹配的 Paddle checkpoint，提供本地真实 ASE-LMDB 数据路径。脚本只读取指定样本，不自动下载数据：

```bash
export PYTHON=python
export CUDA_VISIBLE_DEVICES=0
"$PYTHON" benchmark/cinn/uma_delivery.py \
  --config interatomic_potentials/configs/uma/uma_oc20_200k_s2ef.yaml \
  --checkpoint /path/to/uma_oc20_200k_s2ef/checkpoints/best.pdparams \
  --dataset oc20 --data-path /path/to/oc20/uma_aselmdb/train \
  --output output/cinn/uma_oc20 --steps 20
```

将配置、权重、dataset和数据路径替换为 OMat24 后运行另一组。默认 sample-index=0、FP32、seed23、SGD 1e-4，每后端20步，推理预热2次、保存3次运行。该SGD设置用于后端数值对照，不代表原配置AdamW已经完成CINN验证。两后端在独立进程运行，使用同一份落盘输入和初始权重，TF32关闭。已存在的完整输出拒绝覆盖。

也可分开运行动态和CINN入口（第二条复用首条已准备的输入和权重）：

```bash
bash benchmark/cinn/uma_dynamic.sh \
  --config interatomic_potentials/configs/uma/uma_oc20_200k_s2ef.yaml \
  --checkpoint /path/to/matching/checkpoint.pdparams \
  --dataset oc20 --data-path /path/to/oc20/uma_aselmdb/train \
  --output output/cinn/uma_oc20
bash benchmark/cinn/uma_cinn.sh --output output/cinn/uma_oc20
python benchmark/cinn/uma_delivery.py --compare-only --output output/cinn/uma_oc20
```

已下载模型空间的 `input.npz` 可使用 `--input /path/to/input.npz` 替代数据路径。首次运行仍需匹配配置和 checkpoint。两个入口需要使用相同的 steps、seed、learning-rate、warmup和runs，默认值相同；元数据不一致会拒绝比较。

## CINN 范围和结果

UMA复用公共 `RuntimeMixin`、`runtime_boundary` 和 `execution_backend`。PGL图对象转换、随机Wigner旋转构造保留原生；数值边界覆盖包络、嵌入、消息传递和能量/力预测头，使用 SOT `full_graph=False`，允许graph break。训练中的径向LayerNorm、等变RMSNorm、径向MLP、线性层（含SO3）和SiLU保留原生执行，避免近零梯度的融合舍入差异；消息传递的旋转、聚合、门控及相邻子图继续由CINN捕获，loss计算保持原生。训练和推理各保存profiler trace，并强制要求出现实际 `cinn_jit`，全回退不能作为通过。

`comparison.json` 对完整能量/力数组、完整首步梯度、完整训练后参数以及逐step loss做严格逐元素比较，阈值固定 rtol=2e-3、atol=2e-5，检查元数据和所有数值有限。`eager/`、`cinn/` 分别保存原始日志、loss、输出、梯度、参数、训练后checkpoint和result。源代码哈希、输入和初始checkpoint的SHA256随材料保存。

这是完整Paddle迁移模型在一个固定真实样本上的数值和执行测试，不是全数据集收敛、官方多任务UMA基准或正式加速测量。

## AIStudio

统一使用 `scripts/`：本说明置于 `scripts/readme.md`，状态与数值汇总为 `scripts/status.json`、`scripts/comparison.json`；逐step loss放在 `scripts/train_log/dy.log.txt` 与 `cinn.log.txt`（原文件后追加`.txt`），两种配置另有各自子目录。输入、推理结果、原始log、trace及对照材料置于 `scripts/infer_log/<配置>/`。匹配的完整初始和训练后权重保存在 `checkpoints/cinn/<配置>/`。仅上传通过的任务材料；失败诊断留在本地。
