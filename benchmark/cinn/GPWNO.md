# GPWNO 动态图 / CINN 训推交付

要求当前 GPWNO 模型和公共执行后端实现、支持 CUDA/CINN 的 Paddle 以及仓库依赖。使用与当前模型配套的四个预训练包：`gpwno_md17_benzene`、`gpwno_md17_ethane`、`gpwno_qm9`、`gpwno_mp`。解压后每个目录包含同名 YAML 和 `checkpoints/best.pdparams`；不要混用旧版本配置。

从仓库根目录运行：

```bash
export PYTHONPATH=.
export CUDA_VISIBLE_DEVICES=0
python benchmark/cinn/gpwno_delivery.py \
  --package /path/to/gpwno_md17_benzene \
  --output output/cinn/gpwno_md17_benzene --optimizer sgd --steps 36
```

将包名替换为另三个配置分别运行。默认单卡 FP32、seed=42、SGD 1e-3，前6步不计稳态中位时间。脚本先用同一预训练权重做推理，再训练；两个后端使用独立进程、相同初始权重和同一份落盘 target。输出目录必须不存在，原始失败记录不会被覆盖。

输入为固定四原子结构、64个网格查询点；训练 target 为初始 eager 密度加0.01。**这是使用真实权重的合成输入数值/执行测试，不是 MD17/QM9/MP 数据集收敛测试。** 未缩小模型，不需要额外交付缩层权重。CINN 使用 `full_graph=False` 的 SOT 捕获；FFT 谱卷积仍在 eager 执行。

产物含 `input.npz`、`target.npy`，每后端的 `loss.jsonl`（连续1—36步）、原始 `run.log`、`predictions.npz`、首步 `gradients.npz`、训练后 `parameters.npz` 和 `result.json`。CINN trace 要求出现真实 `cinn_jit` 执行。配置、checkpoint、模型源码、输入、target 均有 SHA256。`comparison.json` 对照推理、首步梯度、完整 loss 曲线和训练后参数，阈值固定为 rtol=2e-3、atol=2e-6。

可用 `--optimizer adam` 复现 YAML 所设 Adam 参数，也可显式 `--learning-rate`。2026-12-06 的 benzene Adam 36步试验中，推理、首步梯度、loss曲线通过，但最终参数严格逐元素对照失败，最大绝对差约9.47e-5。该记录保留为失败诊断，不将 SGD 结果作为 Adam 已验收的证明。

只复核已有产物、不重新跑 GPU：

```bash
python benchmark/cinn/gpwno_delivery.py --compare-only \
  --package /path/to/gpwno_md17_benzene --output output/cinn/gpwno_md17_benzene
```

AIStudio 默认 benzene 逐步日志放 `scripts/train_log/{dy.log,cinn.log}`，四配置原始日志各放 `scripts/train_log/<配置名>/`，推理资料各放 `scripts/infer_log/<配置名>/`；使用说明放 `scripts/readme.md`。对应现有仓库实际拼写为 `yubb/GPOWN`。

## AIStudio log filenames

AIStudio rejects the `.log` suffix. As confirmed by the model publisher on 2026-12-06,
upload each log with an extra `.txt`: `scripts/train_log/dy.log.txt`,
`scripts/train_log/cinn.log.txt`, and `run.log.txt` for raw inference logs.
Locally generated logs retain their original names and contents.
The published `aistudio_file_mapping.json` records every renamed path.
