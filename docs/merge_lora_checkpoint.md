# 导出合并后的 PyTorch 权重

`scripts/merge_lora_checkpoint.py` 用于本项目 `train_pytorch.py` 保存的完整 LoRA checkpoint
（同时包含基座权重、`lora_A` 和 `lora_B`）。不支持仅含适配器的 `adapter.safetensors`。

在项目根目录运行：

```bash
python scripts/merge_lora_checkpoint.py \
  --checkpoint-dir checkpoints/pi05_panthera_lora/pillbottle_lora_6gpu_bs24_20261028_210555/16000 \
  --output-dir checkpoints/pi05_panthera_merged/pillbottle_lora_6gpu_bs24_20261028_210555/16000 \
  --lora-alpha 32
```

`--checkpoint-dir` 也可以指向实验目录；脚本会选择其中含 `model.safetensors` 的最大数字步数目录，
忽略 `tmp_*`。训练程序在完整保存后才将临时目录改为数字目录。导出会固定使用启动时选中的一步。
`--lora-alpha` 必须与训练时一致，当前 `pi05_panthera_lora` 配置为 32；rank 从每层矩阵形状读取。
脚本不读取 pickle 格式的训练元数据，也不猜测 alpha。

脚本仅使用 CPU，默认使用 4 个线程，可用 `--num-threads` 调整。合并公式为
`W_merged = W + (alpha / rank) * (B @ A)`，乘法和加法在 FP32 中完成。
默认 `--dtype preserve` 保留每个基座张量原有精度，BF16 权重会产生正常的舍入误差；
`--dtype float32` 可保留 FP32 合并结果，但文件和内存占用会增大。
本项目的 policy 加载流程还会将部分参数转为 BF16，FP32 导出不代表推理全程使用 FP32。

输出目录包含：

- `model.safetensors`：移除所有 LoRA 参数的完整权重，保留共享权重映射。
- `assets/`：原 checkpoint 的归一化数据（如果存在）。
- `export_manifest.json`：来源步数、alpha、各层 rank、精度和导出统计。

原 checkpoint 不会被修改；输出目录已存在时会报错。写入成功后才发布输出目录。
训练用的 `optimizer.pt` 和 `metadata.pt` 不会复制到推理目录。

## 加载

合并后的权重需要关闭 LoRA。对于当前 Panthera pillbottle 任务，可直接使用已有的普通模型配置：

```bash
python scripts/serve_policy.py policy:checkpoint \
  --policy.config pi05_panthera \
  --policy.dir checkpoints/pi05_panthera_merged/pillbottle_lora_6gpu_bs24_20261028_210555/16000
```

如果训练时自定义过模型或数据参数，应沿用同样的配置，仅将 `pytorch_lora_rank` 设为 0：

```python
import dataclasses
from openpi.training import config
from openpi.policies import policy_config

train_config = config.get_config("pi05_panthera_lora")
train_config = dataclasses.replace(
    train_config,
    model=dataclasses.replace(train_config.model, pytorch_lora_rank=0),
)
policy = policy_config.create_trained_policy(train_config, "/absolute/path/to/export")
```

`export_manifest.json` 供查阅使用，现有加载器不会自动读取它来覆盖模型配置。
输出兼容本项目的普通 PyTorch 模型结构，不是 Hugging Face `AutoModel` 模型包或 JAX checkpoint。
