"""离线回放 + 格式对比：RoboTwin hdf5  vs  LeRobot parquet。

用法:
  python replay_data.py hdf5   --raw <raw_root> --ep 0 --out /path/ep0_raw.mp4
  python replay_data.py lerobot --lerobot <lerobot_root> --ep 0 --out /path/ep0_lr.mp4
  python replay_data.py compare --raw <raw_root> --lerobot <lerobot_root> --ep 0
"""
import argparse, io, json, os
import numpy as np
import cv2
from PIL import Image

H, W = 240, 320


def _decode(blob):
    return np.array(Image.open(io.BytesIO(bytes(blob))).convert("RGB"))


def load_hdf5(raw_root, ep):
    import h5py
    f = h5py.File(os.path.join(raw_root, "data", f"episode{ep}.hdf5"), "r")
    head = [_decode(b) for b in f["observation/head_camera/rgb"][:]]
    wrist = [_decode(b) for b in f["observation/wrist_camera/rgb"][:]]
    act = f["joint_action/vector"][:].astype(np.float32)
    f.close()
    return head, wrist, act, None


def load_lerobot(lr_root, ep):
    import pyarrow.parquet as pq
    t = pq.read_table(os.path.join(lr_root, "data", "chunk-000", f"episode_{ep:06d}.parquet"))
    head = [_decode(r["bytes"]) for r in t.column("image").to_pylist()]
    wrist = [_decode(r["bytes"]) for r in t.column("wrist_image").to_pylist()]
    act = np.array(t.column("actions").to_pylist(), dtype=np.float32)
    state = np.array(t.column("state").to_pylist(), dtype=np.float32)
    tasks = {}
    with open(os.path.join(lr_root, "meta", "tasks.jsonl")) as fh:
        for line in fh:
            d = json.loads(line); tasks[d["task_index"]] = d["task"]
    ti = t.column("task_index").to_pylist()[0]
    return head, wrist, act, (state, tasks.get(ti, ""))


def _curve_panel(act, i, h=H, w=W):
    panel = np.full((h, w, 3), 24, np.uint8)
    lo, hi = act.min(0), act.max(0)
    rng = np.where(hi - lo < 1e-6, 1.0, hi - lo)
    cols = [(80,160,255),(255,120,120),(120,255,140),(255,220,90),(200,140,255),(120,220,255),(230,230,230)]
    for j in range(act.shape[1]):
        pts = np.stack([np.linspace(6, w-6, len(act)),
                        h-8-(act[:, j]-lo[j])/rng[j]*(h-16)], 1).astype(np.int32)
        cv2.polylines(panel, [pts], False, cols[j % len(cols)], 1)
        cur = pts[min(i, len(pts)-1)]
        cv2.circle(panel, tuple(cur), 3, cols[j % len(cols)], -1)
    cv2.putText(panel, f"frame {i}  joint0..6", (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200,200,200), 1)
    return panel


def render(head, wrist, act, out, fps=30, title="replay"):
    vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W*2, H*2))
    for i in range(len(head)):
        top = np.hstack([head[i], cv2.resize(wrist[i], (W, H))])
        bot = np.hstack([_curve_panel(act, i), np.full((H, W, 3), 24, np.uint8)])
        cv2.putText(bot, title[:38], (W+10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (240,240,240), 1)
        vw.write(np.vstack([top, bot]))
    vw.release()
    return len(head)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["hdf5", "lerobot", "compare"])
    ap.add_argument("--raw"); ap.add_argument("--lerobot")
    ap.add_argument("--ep", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    if a.mode == "hdf5":
        head, wrist, act, _ = load_hdf5(a.raw, a.ep)
        out = a.out or f"ep{a.ep}_raw.mp4"
        n = render(head, wrist, act, out, title=f"RoboTwin hdf5 ep{a.ep}")
        print(f"[hdf5] {n} 帧 -> {out}")
    elif a.mode == "lerobot":
        head, wrist, act, extra = load_lerobot(a.lerobot, a.ep)
        state, task = extra
        out = a.out or f"ep{a.ep}_lerobot.mp4"
        n = render(head, wrist, act, out, title=f"LeRobot ep{a.ep} | {task}")
        print(f"[lerobot] {n} 帧 -> {out}")
    else:
        h1, w1, a1, _ = load_hdf5(a.raw, a.ep)
        h2, w2, a2, (st2, task) = load_lerobot(a.lerobot, a.ep)
        print(f"帧数: raw={len(h1)} lerobot={len(h2)}")
        n = min(len(h1), len(h2))
        diff = [float(np.abs(h1[i].astype(np.int16) - h2[i].astype(np.int16)).mean()) for i in range(n)]
        adiff = float(np.abs(a1[:n] - a2[:n]).max())
        print(f"图像平均绝对差: mean={np.mean(diff):.2f} max={np.max(diff):.2f} (JPEG->PNG 重编码的正常误差)")
        print(f"动作最大绝对差: {adiff:.6f}")
        print(f"lerobot 首帧 state : {np.round(st2[0], 3)}")
        print(f"raw     首帧 action: {np.round(a1[0], 3)}")
        print(f"任务: {task}")

if __name__ == "__main__":
    main()
