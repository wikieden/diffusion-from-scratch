"""第 10 章 PyTorch 对照：把 1000 小步看成连续时间：VP / VE SDE、反向 SDE、概率流 ODE。

讲义：diffusion-models/notes/lessons/10-sde.md
运行：uv run python ch10_sde.py
数据仍是第 9 章的一维两峰混合（20% 在 −4、80% 在 +4），加噪后的 score 有精确公式。
"""

import math

import torch

from ch09_score_langevin import MEANS, STD, WEIGHTS, gauss_score

BETA_MIN, BETA_MAX = 0.1, 20.0  # Score SDE 里 VP SDE 的 β(t) 两端
SIGMA_MIN, SIGMA_MAX = 0.01, 50.0  # VE SDE 的 σ(t) 两端（CIFAR-10 的设定）


def beta(t: float) -> float:
    """VP SDE 的 β(t) = β_min + t·(β_max − β_min)，t ∈ [0, 1]。"""
    return BETA_MIN + t * (BETA_MAX - BETA_MIN)


def vp_alpha_bar(t: float) -> float:
    """VP SDE 下 x_t = √ᾱ(t)·x0 + √(1−ᾱ(t))·ε，ᾱ(t) = exp(−∫₀ᵗ β(s) ds)。"""
    return math.exp(-(BETA_MIN * t + 0.5 * (BETA_MAX - BETA_MIN) * t**2))


def ddpm_alpha_bar(i: int, n: int = 1000) -> float:
    """DDPM 离散版：β_i = β_min/N + (i−1)/(N−1)·(β_max − β_min)/N 连乘。"""
    b = torch.linspace(BETA_MIN / n, BETA_MAX / n, n, dtype=torch.float64)
    return float(torch.prod(1 - b[:i]))


def ve_sigma(t: float) -> float:
    """VE SDE 的 σ(t) = σ_min·(σ_max/σ_min)^t：只加噪声，不缩小信号。"""
    return SIGMA_MIN * (SIGMA_MAX / SIGMA_MIN) ** t


def vp_score(x: torch.Tensor, t: float) -> torch.Tensor:
    """两峰混合在 VP SDE 第 t 时刻的精确 score：每峰变成 N(√ᾱ·μ, ᾱ·STD² + 1 − ᾱ)。"""
    ab = vp_alpha_bar(t)
    var = ab * STD**2 + 1 - ab
    logs = torch.stack([math.log(w) - 0.5 * (x - math.sqrt(ab) * m) ** 2 / var for w, m in zip(WEIGHTS, MEANS)])
    resp = torch.softmax(logs, 0)
    return sum(r * gauss_score(x, math.sqrt(ab) * m, var) for r, m in zip(resp, MEANS))


def reverse(x: torch.Tensor, n_steps: int, ode: bool, g: torch.Generator, t_end: float = 1e-3) -> torch.Tensor:
    """从 t = 1 倒着走到 t_end（欧拉 / 欧拉–丸山）。

    VP 前向：dx = −½β x dt + √β dW
    反向 SDE（式 6）：dx = [−½β x − β·score] dt + √β dW̄
    概率流 ODE（式 13）：dx = [−½β x − ½β·score] dt，没有随机项
    """
    ts = torch.linspace(1.0, t_end, n_steps + 1, dtype=torch.float64)
    for t0, t1 in zip(ts[:-1].tolist(), ts[1:].tolist()):
        dt = t1 - t0  # 负数：时间往回走
        b = beta(t0)
        k = 0.5 if ode else 1.0
        drift = -0.5 * b * x - k * b * vp_score(x, t0)
        x = x + drift * dt
        if not ode:
            x = x + math.sqrt(b * -dt) * torch.randn(x.shape, generator=g, dtype=x.dtype)
    return x


def summary(x: torch.Tensor) -> tuple[float, float]:
    """右峰比例（应为 0.8）和右峰标准差（应为 1）。"""
    return float((x > 0).double().mean()), float(x[x > 0].std())


def main():
    print("\n第一步 DDPM 的 1000 小步 = VP SDE 在 t = i/1000 处的离散")
    for i in (100, 500, 1000):
        print(f"  i = {i:4d}：DDPM ᾱ = {ddpm_alpha_bar(i):.5f}；VP SDE ᾱ(t = {i / 1000}) = {vp_alpha_bar(i / 1000):.5f}")

    print("\n第二步 VE SDE：只往上加噪声，σ 从 0.01 涨到 50")
    for t in (0.0, 0.25, 0.5, 1.0):
        print(f"  t = {t}：σ(t) = {ve_sigma(t):.3f}")

    print("\n第三步 反向 SDE 和概率流 ODE，用精确 score 从 N(0, 1) 走回两峰")
    g = torch.Generator().manual_seed(0)
    x_T = torch.randn(20000, generator=g, dtype=torch.float64)
    for ode in (False, True):
        frac, sd = summary(reverse(x_T.clone(), 1000, ode, g))
        print(f"  {'概率流 ODE' if ode else '反向 SDE  '}（1000 步）：右峰比例 {frac:.3f}，右峰标准差 {sd:.3f}")

    print("\n第四步 ODE 是确定性的：起点排好序，终点也按同样的顺序排")
    starts = torch.tensor([-2.0, -0.9, -0.85, 0.0, 1.5], dtype=torch.float64)
    ends = reverse(starts.clone(), 1000, True, g)
    print("  起点", starts.tolist())
    print("  终点", [round(v, 3) for v in ends.tolist()])
    ends_sde = reverse(starts.clone(), 1000, False, g)
    print("  同样的起点走反向 SDE：", [round(v, 3) for v in ends_sde.tolist()], "（每次都不一样）")

    print("\n第五步 步数少时 ODE 比 SDE 稳：各走 20 步")
    for ode in (False, True):
        frac, sd = summary(reverse(x_T.clone(), 20, ode, g))
        print(f"  {'概率流 ODE' if ode else '反向 SDE  '}（20 步）：右峰比例 {frac:.3f}，右峰标准差 {sd:.3f}")


if __name__ == "__main__":
    main()
