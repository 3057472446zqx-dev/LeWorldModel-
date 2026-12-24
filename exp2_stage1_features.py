"""
实验二 阶段一：提取真实画面-坐标配对 + 冻结 ViT-Tiny 特征
========================================================
数据来源：B同学三个原始证据 ZIP 中的 frames(真实观测) 与 trajectory(真实x,y)，逐帧对齐。
编码器：从官方 weights.pt 精确加载冻结 ViT-Tiny，取 [CLS] 192 维表示。
预处理：与 B 的评估脚本一致 —— ToDtype(float32,scale=True) + ImageNet 归一化 + Resize224。
输出：features.npz (features, positions, traj_ids, episode_ids, meta)
"""
import io
import json
import zipfile
import glob
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

B_DIR = Path(r"C:/Users/詹贻然/Desktop/机器学习期末大作业_实验一双轮复现材料/04_实验数据与日志")
WEIGHTS = Path(r"C:/Users/詹贻然/Desktop/weights.pt")
OUT = Path(__file__).resolve().parent / "实验二_结果"
OUT.mkdir(exist_ok=True)

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


# ---------- 1. 提取配对数据 ----------
def collect_pairs():
    frames_all, pos_all, traj_all, ep_all, meta = [], [], [], [], []
    tid = 0
    for zp in sorted(glob.glob(str(B_DIR / "*.zip"))):
        z = zipfile.ZipFile(zp)
        names = z.namelist()
        js = [n for n in names if n.endswith(".json") and "/task_" in n]
        fr = [n for n in names if n.endswith("_frames.npz")]
        pairs = sorted(set(j[:-5] for j in js) & set(f[:-len("_frames.npz")] for f in fr))
        src = Path(zp).stem
        for key in pairs:
            j = json.loads(z.read(key + ".json"))
            traj = np.asarray(j["trajectory"], dtype=np.float64)
            d = np.load(io.BytesIO(z.read(key + "_frames.npz")))
            fr_arr = d["frames"]  # (T,224,224,3) uint8
            if fr_arr.shape[0] != len(traj):
                continue
            policy = j.get("policy", key.split("/")[-2])
            unit = f"{src}|{policy}|task{j['task_id']}"
            frames_all.append(fr_arr)
            pos_all.append(traj)
            traj_all.append(np.full(len(traj), tid, dtype=np.int64))
            ep_all.append(np.full(len(traj), int(j.get("episode_idx", -1)), dtype=np.int64))
            meta.append(dict(unit=unit, source=src, policy=policy, task_id=int(j["task_id"]),
                             episode_idx=int(j.get("episode_idx", -1)), n_frames=len(traj),
                             traj_id=tid))
            tid += 1
    frames = np.concatenate(frames_all, 0)
    pos = np.concatenate(pos_all, 0)
    traj_ids = np.concatenate(traj_all, 0)
    ep_ids = np.concatenate(ep_all, 0)
    return frames, pos, traj_ids, ep_ids, meta


# ---------- 2. 纯 PyTorch 复现 HF ViT-Tiny ----------
class SelfAttention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, D = x.shape
        q = self.query(x).view(B, N, self.heads, self.head_dim).transpose(1, 2)
        k = self.key(x).view(B, N, self.heads, self.head_dim).transpose(1, 2)
        v = self.value(x).view(B, N, self.heads, self.head_dim).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        att = att.softmax(dim=-1)
        ctx = (att @ v).transpose(1, 2).reshape(B, N, D)
        return ctx


class Layer(nn.Module):
    def __init__(self, dim, heads, inter):
        super().__init__()
        self.layernorm_before = nn.LayerNorm(dim)
        self.layernorm_after = nn.LayerNorm(dim)
        self.attention = nn.Module()
        self.attention.attention = SelfAttention(dim, heads)
        self.attention.output = nn.Module()
        self.attention.output.dense = nn.Linear(dim, dim)
        self.intermediate = nn.Module()
        self.intermediate.dense = nn.Linear(dim, inter)
        self.output = nn.Module()
        self.output.dense = nn.Linear(inter, dim)

    def forward(self, x):
        h = self.layernorm_before(x)
        h = self.attention.attention(h)
        h = self.attention.output.dense(h)
        x = x + h
        h = self.layernorm_after(x)
        h = self.intermediate.dense(h)
        h = F.gelu(h)
        h = self.output.dense(h)
        return x + h


class ViTTiny(nn.Module):
    def __init__(self, dim=192, heads=3, inter=768, depth=12, patch=14, img=224):
        super().__init__()
        self.patch = patch
        n_patch = (img // patch) ** 2
        self.embeddings = nn.Module()
        self.embeddings.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.embeddings.position_embeddings = nn.Parameter(torch.zeros(1, n_patch + 1, dim))
        self.embeddings.patch_embeddings = nn.Module()
        self.embeddings.patch_embeddings.projection = nn.Conv2d(3, dim, patch, patch)
        self.encoder = nn.Module()
        self.encoder.layer = nn.ModuleList([Layer(dim, heads, inter) for _ in range(depth)])
        self.layernorm = nn.LayerNorm(dim)

    def forward(self, pixel):
        B = pixel.shape[0]
        x = self.embeddings.patch_embeddings.projection(pixel)  # (B,dim,16,16)
        x = x.flatten(2).transpose(1, 2)  # (B,256,dim)
        cls = self.embeddings.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1) + self.embeddings.position_embeddings
        for layer in self.encoder.layer:
            x = layer(x)
        x = self.layernorm(x)
        return x[:, 0]  # [CLS] 192 dim


def load_encoder():
    sd = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    enc = {k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")}
    model = ViTTiny()
    missing, unexpected = model.load_state_dict(enc, strict=False)
    assert not unexpected, f"unexpected keys: {unexpected}"
    # 允许 cls/position 等已存在，检查无 missing（应全部匹配）
    assert not missing, f"missing keys: {missing}"
    model.eval().requires_grad_(False)
    return model


def main():
    torch.set_num_threads(max(1, (os.cpu_count() or 4) - 2))
    print("collecting pairs ...", flush=True)
    frames, pos, traj_ids, ep_ids, meta = collect_pairs()
    print("frames", frames.shape, "pos", pos.shape, "trajectories", len(meta), flush=True)

    model = load_encoder()
    nparam = sum(p.numel() for p in model.parameters())
    print("encoder loaded, params:", nparam, flush=True)

    feats = []
    bs = 64
    N = frames.shape[0]
    with torch.no_grad():
        for s in range(0, N, bs):
            batch = frames[s:s + bs].astype(np.float32) / 255.0
            t = torch.from_numpy(batch).permute(0, 3, 1, 2)  # (B,3,224,224)
            t = (t - IMAGENET_MEAN) / IMAGENET_STD
            z = model(t).numpy()
            feats.append(z)
            if (s // bs) % 20 == 0:
                print(f"  encoded {min(s+bs,N)}/{N}", flush=True)
    feats = np.concatenate(feats, 0)

    np.savez_compressed(OUT / "features.npz", features=feats, positions=pos,
                        traj_ids=traj_ids, episode_ids=ep_ids)
    (OUT / "data_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    info = dict(n_frames=int(N), n_trajectories=len(meta), feature_dim=int(feats.shape[1]),
                encoder_params=int(nparam), pos_x_range=[float(pos[:, 0].min()), float(pos[:, 0].max())],
                pos_y_range=[float(pos[:, 1].min()), float(pos[:, 1].max())],
                preprocessing="ToDtype(float32,scale=True)+ImageNet normalize+224 (same as B eval)")
    (OUT / "feature_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print("DONE", json.dumps(info, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
