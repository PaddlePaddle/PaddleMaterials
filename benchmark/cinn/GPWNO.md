# GPWNO CINN benchmark

需要支持 CUDA/CINN 的 Paddle 和配套预训练包。解压后的包目录应包含同名 YAML 和 `checkpoints/best.pdparams`。

从仓库根目录运行：

```bash
PYTHONPATH=. CUDA_VISIBLE_DEVICES=0 python benchmark/cinn/gpwno_delivery.py \
  --package /path/to/gpwno_md17_benzene \
  --output output/cinn/gpwno_md17_benzene
```

同样支持 `gpwno_md17_ethane`、`gpwno_qm9` 和 `gpwno_mp`。输出目录必须不存在。

默认单卡 FP32、SGD 1e-3、36 步，两个后端使用相同初始权重和输入。输入为四原子结构、64 个查询点，target 为初始 eager 密度加 0.01，仅用于合成输入对照。

CINN 使用 SOT（`full_graph=False`），FFT 谱卷积保留 eager。`--optimizer adam` 的最终参数对照尚未通过。

`comparison.json` 对照推理、梯度、loss 和训练后参数；原始日志保存在各后端的 `run.log`。添加 `--compare-only` 可复核已有输出。
