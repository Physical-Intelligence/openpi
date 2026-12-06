# Training-time RTC（PyTorch π0 / π0.5）

RTC 训练让模型在已知动作前缀的条件下预测后续动作。每个样本独立采样
`d ∈ [0, max_delay)`，前 d 步保留真实动作，时间条件设为 0（OpenPI 的干净端）。
后续动作按原 Flow Matching 方法加噪。前缀不计入损失，每个样本按剩余步数
归一化，因此训练脚本仍可直接使用 `losses.mean()`。

实现参考 FluxVLA 的训练时 RTC 方法。支持 PyTorch π0 和 π0.5，包括 LoRA；
JAX 配置开启此功能会明确报错。默认 `pytorch_rtc_config=None`，原配置行为不变。

## 环境

逐动作时间条件需要更新仓库自带的 Transformers 补丁。在仓库根目录运行：

```bash
cp src/openpi/models_pytorch/transformers_replace/models/gemma/modeling_gemma.py \
  .venv/lib/python3.11/site-packages/transformers/models/gemma/modeling_gemma.py
```

当前工作区已同步该文件。新环境仍需按 README 安装完整的 transformers_replace。
补丁让 adaRMSNorm 同时支持 [B, D] 和 [B, H, D] 条件，不改变权重名称或形状。

## 药瓶 LoRA 微调

新增配置 `pi05_panthera_lora_rtc` 复用原药瓶数据、归一化统计、基础权重和 LoRA 参数。
默认最大延迟为 7（实际采样 0～6），使用偏向小延迟的指数分布，temperature=1。
最大延迟不超过 action_horizon，保证至少保留一个预测目标。

```bash
HF_LEROBOT_HOME=/path/to/lerobot_home \
JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=0 python scripts/train_pytorch.py \
  pi05_panthera_lora_rtc \
  --exp-name pillbottle_lora_rtc \
  --batch-size 1 \
  --model.pytorch-rtc-config.max-delay 7 \
  --model.pytorch-rtc-config.distribution exponential \
  --model.pytorch-rtc-config.temperature 1.0
```

这些是起始参数，尚未根据机器人推理耗时调优。可以使用 uniform 分布；
指数分布的 temperature 越大，较长延迟的采样概率越高。

要从已有 LoRA 微调权重继续学习，可另起实验并添加
`--pytorch-weight-path /绝对路径/原checkpoint步数目录`，目录内应有
`model.safetensors`。这会加载已有权重并重新建立优化器与学习率调度；
它不同于 `--resume` 恢复同一实验的训练状态。已有 checkpoint 不会因代码修改
自动获得 RTC 训练；必须执行新的训练。

## 推理接口

模型级 `PI0Pytorch.sample_actions` 新增可选参数：

```python
actions = model.sample_actions(
    device, observation,
    prev_actions=aligned_model_actions,  # [B, H, A]，与新观测对齐的动作
    prefix_len=delay_steps,
)
```

采样过程每一步都锁定前缀，并给这些位置传入零时间条件；最终输出也保留前缀。
不传前缀时使用原采样路径。训练的 forward 还支持 `rtc_delays` 参数，
用于可复现测试；正常训练由模型自动采样。

`prev_actions` 必须是模型使用的归一化、补齐维度后的动作，不能直接传机器人命令。
尤其对于相对当前状态的 delta actions，旧 chunk 必须先转换到新观测对应的
动作坐标系，再归一化。该接口不包含机器人异步执行循环、延迟估计或
WebSocket 协议扩展；部署接入需另外处理这些部分。

## 验证

```bash
JAX_PLATFORMS=cpu pytest -q \
  src/openpi/models_pytorch/rtc_test.py src/openpi/models_pytorch/lora_test.py
HF_LEROBOT_HOME=/path/to/lerobot_home \
JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=0 python scripts/smoke_pi05_lora.py \
  --config pi05_panthera_lora_rtc --steps 2 --data real \
  --output-dir work/pi05_rtc_smoke
```

单元测试覆盖延迟分布、干净前缀、损失屏蔽及梯度、损失归一化、逐位置
adaRMSNorm 和配置校验。完整模型冒烟测试检查非零前缀训练、LoRA 两个矩阵的
梯度与更新、零延迟兼容性、推理前缀锁定、基础权重不变和 adapter 保存恢复。
这不替代完整收敛实验或机器人成功率评估。

本地已通过 11 项 RTC/LoRA 单元测试，以及 RTX 5090 上使用真实药瓶数据的
两步完整 π0.5 LoRA 冒烟测试。零延迟数学等价性用完整 FP32 验证；
BF16 下标量与逐位置条件采用不同矩阵运算形状，结果存在舍入差异。
训练更新使用原 BF16 混合精度，冻结基础参数的 SHA256 在测试前后完全一致。
