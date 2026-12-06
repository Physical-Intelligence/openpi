"""校验 LeRobot 转换是否正确：元数据 / 逐帧等价 / 对齐 / 标注 / 训练管线。"""
import argparse
import io
import json
import os
from pathlib import Path

import h5py
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

N_EP = 300


def dec(b):
    return np.array(Image.open(io.BytesIO(bytes(b))).convert("RGB"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", required=True)
    parser.add_argument("--lerobot", required=True)
    parser.add_argument("--episodes", type=int, default=N_EP)
    args = parser.parse_args()
    provenance_path = Path(args.lerobot) / "meta/dataset_provenance.json"
    provenance = json.loads(provenance_path.read_text()) if provenance_path.exists() else None
    records = {r["episode_index"]: r for r in provenance["episodes"]} if provenance else {}
    if (Path(args.lerobot) / "INCOMPLETE").exists():
        raise ValueError("Export is INCOMPLETE")
    fails = []
    info = json.load(open(f"{args.lerobot}/meta/info.json"))
    eps = [json.loads(line) for line in open(f"{args.lerobot}/meta/episodes.jsonl")]
    tasks = [json.loads(line) for line in open(f"{args.lerobot}/meta/tasks.jsonl")]
    task_strs = {t["task_index"]: t["task"] for t in tasks}

    print("== 1. 元数据 ==")
    print("  info: episodes=%s frames=%s tasks=%s fps=%s" % (
        info["total_episodes"], info["total_frames"], info["total_tasks"], info["fps"]))
    if info["total_episodes"] != args.episodes:
        fails.append(f"total_episodes != {args.episodes}")
    if len(eps) != args.episodes:
        fails.append(f"episodes.jsonl 行数不是 {args.episodes}")
    if sum(e["length"] for e in eps) != info["total_frames"]:
        fails.append("episodes 长度之和 != total_frames")

    seen, unseen = set(), set()
    for e in range(args.episodes):
        source_ep = records[e]["source_episode"] if records else e
        d = json.load(open(f"{args.raw}/instructions/episode{source_ep}.json"))
        seen.update(d["seen"])
        unseen.update(d["unseen"])
    print("  指令池: seen=%d unseen=%d" % (len(seen), len(unseen)))
    # Same text may be seen in one episode and unseen in another. New exports
    # bind language to the source episode; a global intersection is not leakage.
    bad = [t for t in task_strs.values() if t not in seen or (not provenance and t in unseen)]
    if bad:
        fails.append("%d 条任务不在 seen 池或命中 unseen" % len(bad))
    else:
        print("  ✓ 所有 task 均来自 seen 池；版本化导出另逐轨迹核对指令来源")

    print("== 2. 逐集校验（帧数/动作/state/时间戳/图像抽样） ==")
    gidx = 0
    for ep in range(args.episodes):
        pf = str(Path(args.lerobot) / info["data_path"].format(
            episode_chunk=ep // info["chunks_size"], episode_index=ep
        ))
        if not os.path.exists(pf):
            fails.append("ep%d parquet 缺失" % ep)
            continue
        t = pq.read_table(pf)
        record = records.get(ep)
        source_ep = record["source_episode"] if record else ep
        h = h5py.File(f"{args.raw}/data/episode{source_ep}.hdf5", "r")
        act_raw = h["joint_action/vector"][:].astype(np.float32)
        T = act_raw.shape[0]
        if t.num_rows != T:
            fails.append("ep%d 帧数 %d != raw %d" % (ep, t.num_rows, T))
        if eps[ep]["length"] != T:
            fails.append("ep%d meta length 不符" % ep)

        act = np.array(t.column("actions").to_pylist(), dtype=np.float32)
        st = np.array(t.column("state").to_pylist(), dtype=np.float32)
        ts = np.array(t.column("timestamp").to_pylist())
        fi = np.array(t.column("frame_index").to_pylist())
        ei = np.array(t.column("episode_index").to_pylist())
        gi = np.array(t.column("index").to_pylist())

        aligned = provenance is not None and provenance["timing"] == "current-next"
        expected_actions = np.concatenate([act_raw[1:], act_raw[-1:]]) if aligned else act_raw
        if np.abs(act - expected_actions).max() > 1e-6:
            fails.append("ep%d actions 不一致" % ep)
        exp_state = act_raw if aligned else np.vstack([act_raw[0], act_raw[:-1]])
        if np.abs(st - exp_state).max() > 1e-6:
            fails.append("ep%d state 与声明时序不一致" % ep)
        if record:
            own_seen = json.load(open(f"{args.raw}/instructions/episode{source_ep}.json"))["seen"]
            if any(task_strs[i] not in own_seen or task_strs[i] != record["prompt"] for i in t.column("task_index").to_pylist()):
                fails.append("ep%d 指令不属于当前轨迹或与来源记录不一致" % ep)
        if not np.allclose(ts, np.arange(T) / info["fps"], atol=1e-6):
            fails.append("ep%d timestamp 不是 i/fps" % ep)
        if not np.array_equal(fi, np.arange(T)):
            fails.append("ep%d frame_index 不连续" % ep)
        if not np.all(ei == ep):
            fails.append("ep%d episode_index 错" % ep)
        if gi[0] != gidx or gi[-1] - gi[0] != T - 1:
            fails.append("ep%d 全局 index 不连续" % ep)
        gidx += T

        head_p = [r["bytes"] for r in t.column("image").to_pylist()]
        wrist_p = [r["bytes"] for r in t.column("wrist_image").to_pylist()]
        for j in sorted({0, T // 4, T // 2, 3 * T // 4, T - 1}):
            expected_head = dec(h["observation/head_camera/rgb"][j])
            expected_wrist = dec(h["observation/wrist_camera/rgb"][j])
            if record and record["source_color"]["head_camera"] == "legacy-rb-swapped":
                expected_head = expected_head[..., ::-1]
            if record and record["source_color"]["wrist_camera"] == "legacy-rb-swapped":
                expected_wrist = expected_wrist[..., ::-1]
            if not np.array_equal(dec(head_p[j]), expected_head):
                fails.append("ep%d f%d head 图像不一致" % (ep, j))
            if not np.array_equal(dec(wrist_p[j]), expected_wrist):
                fails.append("ep%d f%d wrist 图像不一致" % (ep, j))
        h.close()
        if ep % 50 == 49:
            print("  ...已校验 %d 集" % (ep + 1), flush=True)

    print("== 3. 结果 ==")
    if fails:
        print("  ✗ 失败 %d 项，前 10 条:" % len(fails))
        for f in fails[:10]:
            print("   -", f)
        raise SystemExit(1)
    else:
        print(f"  ✓ 全部通过：{args.episodes} 集帧数、动作、state、时间戳、全局索引、图像抽样均与原始一致")


if __name__ == "__main__":
    main()
