"""第 7 章 PyTorch 对照：DDIM：不重新训练，只换采样公式；σ = 0 变确定性，还能跳步。

讲义：diffusion-models/notes/lessons/07-ddim.md
运行：uv run python ch07_ddim.py
模型是第 4 章训练的同一个 ε 模型（DDIM 不需要重新训练）。
"""

import math

import torch

from ch04_ddpm_training import T, abar, spiral_distance, trained_model


def ddim_sigma(ab_t: float, ab_prev: float, eta: float) -> float:
    """DDIM 式 (16)：σ = η·√((1−ᾱ_prev)/(1−ᾱ_t))·√(1−ᾱ_t/ᾱ_prev)。η = 1 是 DDPM，η = 0 是 DDIM。"""
    return eta * math.sqrt((1 - ab_prev) / (1 - ab_t)) * math.sqrt(1 - ab_t / ab_prev)


def ddim_step(x, eps, ab_t: float, ab_prev: float, eta: float = 0.0, z=None):
    """DDIM 式 (12)：x_prev = √ᾱ_prev·x̂0 + √(1−ᾱ_prev−σ²)·ε + σ·z。"""
    x0_hat = (x - math.sqrt(1 - ab_t) * eps) / math.sqrt(ab_t)
    s = ddim_sigma(ab_t, ab_prev, eta)
    out = math.sqrt(ab_prev) * x0_hat + math.sqrt(1 - ab_prev - s**2) * eps
    if s > 0 and z is not None:
        out = out + s * z
    return out


def timesteps(n_steps: int) -> list[int]:
    """从 1..T 里均匀挑 n_steps 个（DDIM §4.2 的子序列 τ），倒着走。"""
    return sorted({round(1 + i * (T - 1) / (n_steps - 1)) for i in range(n_steps)}, reverse=True) if n_steps > 1 else [T]


@torch.no_grad()
def sample(model, n_steps: int, eta: float = 0.0, n: int = 2000, seed: int = 0, x_T=None) -> torch.Tensor:
    """沿子序列 τ 走 n_steps 步；最后一步落到 ᾱ = 1（t = 0），直接取 x̂0。"""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 2, generator=g) if x_T is None else x_T.clone()
    ts = timesteps(n_steps)
    for i, t in enumerate(ts):
        ab_t = abar(t)
        ab_prev = abar(ts[i + 1]) if i + 1 < len(ts) else 1.0
        eps = model(x, torch.full((len(x),), t))
        z = torch.randn(x.shape, generator=g)
        x = ddim_step(x, eps, ab_t, ab_prev, eta, z)
    return x


def main():
    print("\n第一步 同一个公式，η 一拧：η = 1 是 DDPM 的随机步，η = 0 不加随机数")
    ab_t, ab_prev = abar(500), abar(499)
    print(f"  t = 500 → 499：σ(η=1) = {ddim_sigma(ab_t, ab_prev, 1.0):.4f}，"
          f"DDPM 的 √β̃ = {math.sqrt((1 - ab_prev) / (1 - ab_t) * (1 - ab_t / ab_prev)):.4f}；σ(η=0) = 0")

    print("\n第二步 一个点手算 DDIM 的一步（t = 500 跳到 t = 250，ε 是编的）")
    x = torch.tensor([0.4, -0.9])
    eps = torch.tensor([0.5, -0.7])
    ab_t, ab_prev = abar(500), abar(250)
    x0_hat = (x - math.sqrt(1 - ab_t) * eps) / math.sqrt(ab_t)
    print(f"  ᾱ_500 = {ab_t:.4f}，ᾱ_250 = {ab_prev:.4f}")
    print("  先猜原图 x̂0 =", [round(v, 4) for v in x0_hat.tolist()])
    print("  再按 t = 250 的比例重新混：x_250 =", [round(v, 4) for v in ddim_step(x, eps, ab_t, ab_prev).tolist()])

    print("\n第三步 跳步：从 1000 个 t 里挑一个子序列")
    for n in (5, 20):
        print(f"  {n:2d} 步：τ =", timesteps(n)[:6], "…" if n > 6 else "")

    model = trained_model()
    print("\n第四步 同一个模型，步数 1000 / 100 / 20 / 5：DDIM（η = 0）vs DDPM 式随机步（η = 1）")
    for n in (1000, 100, 20, 5):
        d0 = spiral_distance(sample(model, n, eta=0.0))
        d1 = spiral_distance(sample(model, n, eta=1.0))
        print(f"  {n:4d} 步：η = 0 离螺旋 {d0:.3f}；η = 1 离螺旋 {d1:.3f}")

    print("\n第五步 η = 0 是确定性的：同一个起点 x_T，走两次结果一模一样")
    x_T = torch.randn(5, 2, generator=torch.Generator().manual_seed(42))
    a, b = sample(model, 20, x_T=x_T, seed=1), sample(model, 20, x_T=x_T, seed=2)
    print(f"  两次最大差 {float((a - b).abs().max()):.2e}；η = 1 时两次最大差 "
          f"{float((sample(model, 20, 1.0, x_T=x_T, seed=1) - sample(model, 20, 1.0, x_T=x_T, seed=2)).abs().max()):.3f}")


if __name__ == "__main__":
    main()
