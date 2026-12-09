# UMA 动态图 / CINN 训练与推理

从仓库根目录执行，需要支持 CUDA/CINN 的 Paddle、单卡 GPU，以及已构建的 MatterSim Cython 扩展。使用正式配置、匹配的完整 checkpoint 和本地 ASE-LMDB 数据：

```bash
export CUDA_VISIBLE_DEVICES=0
python benchmark/cinn/uma_delivery.py \
  --config interatomic_potentials/configs/uma/uma_oc20_200k_s2ef.yaml \
  --checkpoint /path/to/uma_oc20_200k_s2ef/checkpoints/best.pdparams \
  --dataset oc20 --data-path /path/to/oc20/uma_aselmdb/train \
  --output output/cinn/uma_oc20 --steps 20
```

OMat24 使用对应配置和权重，并设置 `--dataset omat24` 及数据路径。已有输入可通过 `--input /path/to/input.npz` 复用。独立入口为 `uma_dynamic.sh` 和 `uma_cinn.sh`；已有结果通过 `--compare-only --output <目录>` 比较。

默认对同一个真实样本执行 FP32、seed=23、SGD 1e-4 的20步训练及能量/力推理。两后端使用独立进程、相同输入和初始权重，并关闭 TF32；此设置用于数值对照，不代表 AdamW 或全数据集收敛验证。

CINN 使用 SOT `full_graph=False`。图转换、Wigner 构造和 loss 保持原生；训练中的归一化、径向 MLP、线性层及 SiLU 保持原生以避免梯度舍入差异。消息传递的旋转、聚合和门控等子图由 CINN 捕获，训练和推理 trace 均须出现 `cinn_jit`。

脚本比较完整能量/力、首步梯度、训练后参数和逐步 loss，阈值为 `rtol=2e-3, atol=2e-5`，并检查元数据及数值有限性。结果保存在指定输出目录，已有完整结果拒绝覆盖。
