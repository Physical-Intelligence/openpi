# Panthera 仿真＋真机 RTC 联合训练

配置名：`pi05_panthera_sim_real_rtc`。训练接入已经实现，但真机动作标定值尚未获得。
默认不会假定真机与仿真同坐标，也不会用数据 min/max 代替夹爪开合标定。

## 数据流

- 仿真：`local/panthera_pillbottle`，LeRobot v2.1。
- 真机：通过 `--data.mixture.real-root /path/to/real_clean_v2` 或环境变量 `PANTHERA_REAL_ROOT` 指定。
- 仓库内的 `CleanRealDataset` 读取 HDF5 原始绝对 state/action，严格使用
  `training_samples.csv` 的合法起点，检查 50 步边界和 valid_sample_start。
  不导入数据目录里已经做过 delta 的读取器。
- 真机绝对 state/action 映射到仿真坐标后，两路统一经过 LiberoInputs、一次
  DeltaActions（前六维）、联合归一化、tokenizer 和 32 维补齐。
- 保留真机实测 state。仿真现有 state 是上一步指令；此差异仍需通过评估确认影响。
- 默认两域各 50% 的抽样概率，有放回采样，不保证每个 batch 恰好各一半。
  DDP 各 rank 从同一随机索引流按位置分片；数据重复是有放回采样的预期行为。
  每轮内部迭代推进种子；恢复 checkpoint 不恢复精确的数据游标。

## 原始演示划分

split_seed=42，validation_fraction=0.2，按原始演示划分，不按帧划分。
真机同源切片不会跨集合；两域都仅使用完整 50 步 chunk，不补齐末尾。

| 集合 | 仿真演示 | 仿真合法起点 | 真机原始演示 | 真机合法起点 |
|---|---:|---:|---:|---:|
| train | 240 | 35236 | 16 | 4091 |
| validation | 60 | 8786 | 4 | 1046 |

真机验证原始演示编号为 7、9、14、15。验证读取使用
`dataclasses.replace(cfg.data.mixture, split="validation")`；共享训练统计量。
训练脚本仍未增加自动验证 loss 或 early stopping，应另外评估保存的 checkpoint。
已有 35000 步模型见过全部 300 条仿真演示；从它续训时，这 60 条不能被称为
模型从未见过的仿真验证集。新配置默认从 pi05_base 初始化 LoRA。

## 动作映射文件

将 `docs/panthera_real_mapping.example.json` 复制到
`assets/panthera_real_mapping.json`，填写从控制代码或实测标定获得的值。

- `arm_indices`：按仿真 joint1..6 顺序列出真机原始维度。
- `arm_scale`：对应六轴的单位换算及方向，例如度转弧度为 π/180。
- `arm_offset`：换算后的零位偏移（弧度）。公式：canonical = raw[indices] * scale + offset。
- `gripper_state_closed_open`：真机反馈值的全闭、全开端点。
- `gripper_action_closed_open`：真机命令值的全闭、全开端点，两者不必相同。
- `evidence`：控制代码位置或标定依据；核实后再将 `verified` 设为 true。

模板中的 identity 和 null 均不是已确认标定。当前实现支持可逆仿射六轴映射，
夹爪使用线性端点映射且不自动 clip。若实际 SDK 为非线性夹爪关系，需扩展映射后再训练。
`verified` 是数据来源声明，代码校验不能代替物理标定。

部署时 Policy 输入 state 必须先映射到 canonical，输出绝对 action 再用
`ActionMapping.inverse_actions()` 转回真机命令。当前 Policy/WebSocket 不自动执行此转换。
模型级 RTC prev_actions 同样需要正确的坐标对齐。

## 生成联合统计量

在仓库根目录运行（映射必须已填写）：

```bash
HF_LEROBOT_HOME=/path/to/lerobot_home \
PANTHERA_REAL_ROOT=/path/to/real_clean_v2 \
JAX_PLATFORMS=cpu python scripts/compute_panthera_mixture_norms.py \
  --mapping-path "$PWD/assets/panthera_real_mapping.json" \
  --real-fraction 0.5 --samples 20000 --seed 42
```

只从训练集合各抽 10000 个起点，按混合比例近似计算统计；不解码图像。
两路均在映射和一次 delta 之后统计 state/actions。统计保存在
`assets/pi05_panthera_sim_real_rtc/local/panthera_sim_real/`。
同时保存划分、样本数、映射和元数据哈希；加载时检查一致性。
修改映射、划分或比例后必须重新计算，不会覆盖已有统计文件。
普通 `compute_norm_stats.py` 会拒绝这个混合配置，防止误用自然数据量比例。

## 两步冒烟与正式训练

先生成统计，再跑真实混合数据的 GPU 冒烟检查：

```bash
HF_LEROBOT_HOME=/path/to/lerobot_home \
PANTHERA_REAL_ROOT=/path/to/real_clean_v2 \
JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=0 \
python scripts/smoke_pi05_lora.py \
  --config pi05_panthera_sim_real_rtc --data real --steps 2 \
  --output-dir work/pi05_sim_real_rtc_smoke
```

这里 `--data real` 是冒烟脚本“使用配置数据加载器”的历史参数名；实际读取混合数据。
该脚本 batch=1，不保证同时覆盖两域；数据管线测试另行检查两域采样与变换。

```bash
HF_LEROBOT_HOME=/path/to/lerobot_home \
PANTHERA_REAL_ROOT=/path/to/real_clean_v2 \
JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=0,1 \
torchrun --standalone --nproc_per_node=2 \
  scripts/train_pytorch.py pi05_panthera_sim_real_rtc \
  --exp-name pillbottle_sim_real_rtc_v1 \
  --data.mixture.mapping-path "$PWD/assets/panthera_real_mapping.json" \
  --data.mixture.real-fraction 0.5 \
  --batch-size 8 --num-workers 2 --num-train-steps 1000 \
  --save-interval 250 --no-wandb-enabled
```

默认学习率 warmup=100、peak=1e-5、末尾 1e-6；LoRA rank=16、alpha=32；
RTC horizon=50、max_delay=7（采样 0..6）、指数分布 temperature=1。

若加载已有模型权重，可追加 `--pytorch-weight-path /checkpoint/step`，会重建优化器和学习率。
新的归一化统计改变了模型输入输出尺度，因此继续使用旧 LoRA 的效果需要重新验证。

Checkpoint 除 norm_stats 外，会复制 action_mapping.json、mixture_provenance.json 和
统计生成报告，便于部署复核。此版本不自动接管真机，也未开始正式联合训练。
