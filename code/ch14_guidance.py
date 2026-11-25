"""第 14 章 PyTorch 对照：按条件生成：classifier guidance 与 classifier-free guidance（CFG）。

讲义：diffusion-models/notes/lessons/14-guidance.md
运行：uv run python ch14_guidance.py
数据取一维两类：类 0 ~ N(−1, 0.8²)、类 1 ~ N(+1, 0.8²)，各占一半（编的）。两类有重叠，加噪后的条件 / 无条件 score 都有精确公式。
"""

import math

import torch

MU = (-1.0, 1.0)
SD = 0.8
T = 1000
ALPHA_BARS = torch.cumprod(1 - torch.linspace(1e-4, 0.02, T, dtype=torch.float64), 0)


def eps_cond(x: torch.Tensor, ab: float, y: int) -> torch.Tensor:
    """只看类 y 时最好的 ε 预测：类 y 加噪后是 N(√ᾱ·μ_y, ᾱ·SD² + 1 − ᾱ)。"""
    var = ab * SD**2 + 1 - ab
    return math.sqrt(1 - ab) * (x - math.sqrt(ab) * MU[y]) / var


def posterior_y(x: torch.Tensor, ab: float) -> torch.Tensor:
    """p(y | x_t)：加噪后的点属于各类的概率，形状 (2, n)。这就是'分类器'。"""
    var = ab * SD**2 + 1 - ab
    logs = torch.stack([-0.5 * (x - math.sqrt(ab) * m) ** 2 / var for m in MU])
    return torch.softmax(logs, 0)


def eps_uncond(x: torch.Tensor, ab: float) -> torch.Tensor:
    """不给条件时最好的 ε 预测：两类按 p(y | x_t) 加权。"""
    p = posterior_y(x, ab)
    return p[0] * eps_cond(x, ab, 0) + p[1] * eps_cond(x, ab, 1)


def classifier_grad(x: torch.Tensor, ab: float, y: int) -> torch.Tensor:
    """∇_x log p(y | x_t)，用 autograd 求（ADM 里这一项来自另外训练的分类器）。"""
    x = x.clone().requires_grad_(True)
    torch.log(posterior_y(x, ab)[y]).sum().backward()
    return x.grad


def eps_classifier_guided(x, ab: float, y: int, s: float) -> torch.Tensor:
    """ADM 式 (14)：ε̂ = ε_无条件 − √(1−ᾱ)·s·∇ log p(y | x_t)。"""
    return eps_uncond(x, ab) - math.sqrt(1 - ab) * s * classifier_grad(x, ab, y)


def eps_cfg(x, ab: float, y: int, w: float) -> torch.Tensor:
    """CFG 式 (6)：ε̃ = (1 + w)·ε(x, c) − w·ε(x)。w = 0 就是普通的条件模型。"""
    return (1 + w) * eps_cond(x, ab, y) - w * eps_uncond(x, ab)


def ddim_sample(eps_fn, n: int = 20000, n_steps: int = 100, seed: int = 0) -> torch.Tensor:
    """确定性 DDIM（第 7 章）从 t = T 走到 0。"""
    x = torch.randn(n, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
    ts = torch.linspace(T, 1, n_steps).round().long().tolist()
    for i, t in enumerate(ts):
        ab = float(ALPHA_BARS[t - 1])
        ab_prev = float(ALPHA_BARS[ts[i + 1] - 1]) if i + 1 < len(ts) else 1.0
        e = eps_fn(x, ab)
        x0 = (x - math.sqrt(1 - ab) * e) / math.sqrt(ab)
        x = math.sqrt(ab_prev) * x0 + math.sqrt(1 - ab_prev) * e
    return x


def stats(x: torch.Tensor) -> tuple[float, float, float]:
    """均值、标准差、落在类 1 一侧（x > 0）的比例。"""
    return float(x.mean()), float(x.std()), float((x > 0).double().mean())


def main():
    print("\n第一步 无条件模型 = 两个条件模型按'像哪一类'加权")
    x = torch.tensor([0.3], dtype=torch.float64)
    ab = float(ALPHA_BARS[299])
    p = posterior_y(x, ab)
    print(f"  t = 300（ᾱ = {ab:.3f}），x_t = 0.3：p(类 0) = {float(p[0]):.3f}，p(类 1) = {float(p[1]):.3f}")
    e0, e1, eu = float(eps_cond(x, ab, 0)), float(eps_cond(x, ab, 1)), float(eps_uncond(x, ab))
    print(f"  ε(类 0) = {e0:.4f}，ε(类 1) = {e1:.4f}，ε(无条件) = {eu:.4f}")

    print("\n第二步 CFG：沿'条件 − 无条件'的方向多推一把")
    for w in (0.0, 1.0, 3.0):
        print(f"  w = {w}：ε̃ = (1 + w)·ε(类 1) − w·ε(无条件) = {float(eps_cfg(x, ab, 1, w)):.4f}")

    print("\n第三步 classifier guidance 和 CFG 是同一件事：分类器引导的 s = CFG 的 1 + w")
    for w in (0.0, 1.0, 3.0):
        a, b = float(eps_classifier_guided(x, ab, 1, 1 + w)), float(eps_cfg(x, ab, 1, w))
        print(f"  s = {1 + w}，w = {w}：分类器引导 {a:.4f}，CFG {b:.4f}")

    print("\n第四步 引导越强：越像类 1，但越挤（多样性下降）")
    print("   w     均值    标准差   x > 0 的比例")
    for w in (0.0, 1.0, 3.0, 7.0):
        m, s, f = stats(ddim_sample(lambda x, ab, w=w: eps_cfg(x, ab, 1, w)))
        print(f"  {w:3.0f}   {m:6.3f}   {s:6.3f}    {f:.3f}")
    m, s, f = stats(ddim_sample(eps_uncond))
    print(f"  无条件：均值 {m:.3f}，标准差 {s:.3f}，x > 0 的比例 {f:.3f}")

    print("\n第五步 两种刻度：CFG 论文写 w（w = 0 不引导），diffusers / DiT 的 guidance_scale 写 s = 1 + w（s = 1 不引导）")
    for w in (0.0, 3.0, 6.5):
        print(f"  w = {w} ⇔ ε_无条件 + {1 + w}·(ε_条件 − ε_无条件)")


if __name__ == "__main__":
    main()
