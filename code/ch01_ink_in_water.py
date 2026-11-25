"""第 1 章 PyTorch 对照：墨水滴进水里：螺旋点云一小步一小步加噪，变成一团雪花。

讲义：diffusion-models/notes/lessons/01-ink-in-water.md
运行：uv run python ch01_ink_in_water.py
只演示"正着放"（加噪，不用学）；"倒着放"要训练网络，第 4、5 章再做。
"""

import math

import torch

T = 1000
BETAS = torch.linspace(1e-4, 0.02, T)  # 每步加多少噪声（DDPM §4 L318–L319）
PIXELS = 64 * 64 * 3  # 一张 64×64 彩色图 = 12288 个数


def make_spiral(n: int = 600, seed: int = 0) -> torch.Tensor:
    """600 张"只有 2 个数的图"排成一条螺旋（= 我们见过的猫）。"""
    g = torch.Generator().manual_seed(seed)
    th = 1.5 * math.pi * (1 + 2 * torch.rand(n, generator=g))
    return torch.stack([th * torch.cos(th), th * torch.sin(th)], 1) / 10


def add_noise_steps(x: torch.Tensor, steps: int, seed: int = 0) -> torch.Tensor:
    """一小步一小步加噪：每步先缩一点点，再加一点点随机数（加噪的规则写死，不用学）。"""
    g = torch.Generator().manual_seed(seed)
    for t in range(steps):
        b = float(BETAS[t])
        x = math.sqrt(1 - b) * x + math.sqrt(b) * torch.randn(x.shape, generator=g)
    return x


def spread(x: torch.Tensor) -> float:
    """整团点的散布：两个坐标标准差的平均。纯雪花 N(0, 1) 是 1。"""
    return float(x.std(0).mean())


def main():
    print("\n第一步 一张图是一个点")
    print(f"  64×64 彩色图 = 64 × 64 × 3 = {PIXELS} 个数；玩具版每张图只有 2 个数")

    print("\n第二步 正着放：每步只加一点点，一点点会累积")
    x0 = make_spiral()
    for t in (0, 50, 100, 500, 1000):
        x = add_noise_steps(x0, t)
        moved = float((x - x0).norm(dim=1).mean())
        print(f"  t = {t:4d}：点平均挪了 {moved:.3f}，整团点的散布 {spread(x):.3f}")
    print(f"  第 1 步 β = {float(BETAS[0]):.0e}，第 1000 步 β = {float(BETAS[-1]):.2f}")
    print("  螺旋相邻两圈相距约 0.6：挪动超过它的一半（t ≈ 100），圈和圈就糊到一起了")

    print("\n第三步 终点是一团雪花：均值约 0、标准差约 1，看不出原来是螺旋")
    x = add_noise_steps(x0, T)
    print(f"  均值 {[round(v, 3) for v in x.mean(0).tolist()]}，标准差 {[round(v, 3) for v in x.std(0).tolist()]}")


if __name__ == "__main__":
    main()
