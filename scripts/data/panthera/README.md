# Panthera 数据工具

以下命令从 openpi 项目根目录运行；两个 shell 启动脚本也可通过绝对路径从任意目录调用。

## 转换与校验

```bash
bash scripts/data/panthera/run_convert.sh --raw /path/to/raw --out /path/to/lerobot
python scripts/data/panthera/validate_lerobot.py --raw /path/to/raw --lerobot /path/to/lerobot --episodes 300
python scripts/data/panthera/replay_data.py compare --raw /path/to/raw --lerobot /path/to/lerobot --ep 0
```

转换脚本会删除已存在的输出数据目录后重建。校验脚本适用于从原始 episode 0 开始、连续编号的数据，不支持转换时使用非零 `--start` 的结果。

## 归一化统计量

```bash
HF_LEROBOT_HOME=/path/to/lerobot_home \
  bash scripts/data/panthera/run_norm.sh --config-name pi05_panthera_lora
```

无参数时沿用 `pi05_panthera`，也可以通过 `CONFIG_NAME` 设置默认配置。数据读取位置由 `HF_LEROBOT_HOME` 控制；转换输出需要按 LeRobot 的 repo ID 放置到数据加载器可访问的位置。

启动脚本默认优先使用项目 `.venv/bin/python`，未找到时回退到当前环境的 `python`，也可通过 `PYTHON_BIN` 显式指定。
