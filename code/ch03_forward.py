"""第 3 章 PyTorch 对照：前向加噪：β 表、ᾱ、一步跳到第 t 步的闭式。

讲义：diffusion-models/notes/lessons/03-forward.md
运行：uv run python ch03_forward.py
"""

import math

import torch

T = 1000
BETAS = torch.linspace(1e-4, 0.02, T, dtype=torch.float64)  # DDPM §4 L318–L319
ALPHAS = 1 - BETAS
ALPHA_BARS = torch.cumprod(ALPHAS, 0)  # 下标 0 存 t = 1
SHOW_T = (1, 10, 100, 250, 500, 750, 1000)
X0 = torch.tensor([1.0, 0.5], dtype=torch.float64)  # 第三步一个点的例子（编的）
EPS = torch.tensor([0.3, -1.2], dtype=torch.float64)


def one_step(x_prev: torch.Tensor, t: int, eps: torch.Tensor) -> torch.Tensor:
    """前向一小步（DDPM 式 2）：x_t = √(1−β_t)·x_{t−1} + √β_t·ε。"""
    b = float(BETAS[t - 1])
    return math.sqrt(1 - b) * x_prev + math.sqrt(b) * eps


def jump(x0: torch.Tensor, t: int, eps: torch.Tensor) -> torch.Tensor:
    """闭式一步跳（DDPM 式 4）：x_t = √ᾱ_t·x0 + √(1−ᾱ_t)·ε。"""
    a = float(ALPHA_BARS[t - 1])
    return math.sqrt(a) * x0 + math.sqrt(1 - a) * eps


def table():
    """几个 t 的 β、ᾱ、原图还剩多少（√ᾱ）、噪声占多少（√(1−ᾱ)）。"""
    return [(t, float(BETAS[t - 1]), float(ALPHA_BARS[t - 1]), math.sqrt(float(ALPHA_BARS[t - 1])),
             math.sqrt(1 - float(ALPHA_BARS[t - 1]))) for t in SHOW_T]


def variance_stays_one(t_list=(1, 100, 1000)) -> list[float]:
    """数据方差为 1 时，加噪后方差 = ᾱ·1 + (1−ᾱ) = 1：不会越加越大。"""
    return [float(ALPHA_BARS[t - 1] + (1 - ALPHA_BARS[t - 1])) for t in t_list]


def stepwise_vs_jump(x0: torch.Tensor, t: int, n: int = 200000, seed: int = 0):
    """同一个 x0：逐步走 t 步 vs 一步跳，各抽 n 次，比均值和标准差。"""
    g = torch.Generator().manual_seed(seed)
    x = x0.expand(n, -1).clone()
    for s in range(1, t + 1):
        x = one_step(x, s, torch.randn(n, x0.numel(), generator=g, dtype=torch.float64))
    y = jump(x0.expand(n, -1), t, torch.randn(n, x0.numel(), generator=g, dtype=torch.float64))
    return x.mean(0), x.std(0), y.mean(0), y.std(0)


def first_t_below(threshold: float) -> int:
    """√ᾱ_t 第一次掉到 threshold 以下的 t：原图只剩这么点了。"""
    return int((ALPHA_BARS.sqrt() < threshold).nonzero()[0]) + 1


def main():
    print("\n第一步 每步加多少噪声：β 从 1e-4 线性涨到 0.02")
    print(f"  β_1 = {float(BETAS[0]):.6f}，β_500 = {float(BETAS[499]):.6f}，β_1000 = {float(BETAS[-1]):.6f}")

    print("\n第二步 连乘：ᾱ_t = (1−β_1)(1−β_2)…(1−β_t)")
    print("    t      β_t        ᾱ_t     √ᾱ（原图剩）  √(1−ᾱ)（噪声）")
    for t, b, a, sa, sn in table():
        print(f"  {t:4d}  {b:.6f}  {a:.6f}     {sa:.4f}        {sn:.4f}")
    print(f"  √ᾱ 第一次 < 0.5 在 t = {first_t_below(0.5)}；< 0.1 在 t = {first_t_below(0.1)}")
    print("  方差：", [round(v, 6) for v in variance_stays_one()], "← 数据方差为 1 时一直是 1")

    print("\n第三步 一步跳到 t = 100（一个点）")
    xt = jump(X0, 100, EPS)
    a = float(ALPHA_BARS[99])
    print(f"  √ᾱ_100 = {math.sqrt(a):.4f}，√(1−ᾱ_100) = {math.sqrt(1 - a):.4f}")
    print("  x_100 =", [round(v, 4) for v in xt.tolist()])

    print("\n第四步 逐步走 100 步 和 一步跳，结果的分布一样")
    m1, s1, m2, s2 = stepwise_vs_jump(X0, 100)
    print("  逐步：均值", [round(v, 3) for v in m1.tolist()], "标准差", [round(v, 3) for v in s1.tolist()])
    print("  一跳：均值", [round(v, 3) for v in m2.tolist()], "标准差", [round(v, 3) for v in s2.tolist()])
    print("  公式：均值 = √ᾱ·x0 =", [round(v, 3) for v in (math.sqrt(a) * X0).tolist()],
          f"标准差 = √(1−ᾱ) = {math.sqrt(1 - a):.3f}")


if __name__ == "__main__":
    main()
