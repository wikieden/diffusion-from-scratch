"""第 17 章 PyTorch 对照：少步生成：渐进蒸馏（两步并一步）与一致性模型（一步回到起点）。

讲义：diffusion-models/notes/lessons/17-few-step.md
运行：uv run python ch17_few_step.py
用一维高斯数据 N(M, S²)：老师（最好的去噪器）、概率流 ODE 的轨迹和一致性函数都有精确公式。
"""

import math

import torch

M, S = 0.3, 0.5  # 数据 N(0.3, 0.5²)（编的）
SIGMA_DATA = 0.5
EPS, SIGMA_MAX = 0.002, 80.0  # 一致性模型的 ε 和 T（照 EDM 的设定）


def halvings(start: int, end: int) -> int:
    """渐进蒸馏：每一轮步数减半，从 start 到 end 要几轮。"""
    return int(math.log2(start // end))


def x0_teacher(z: torch.Tensor, ab: float) -> torch.Tensor:
    """老师 = 数据是 N(M, S²) 时最好的去噪器，在 VP 写法 z = α·x + σ·ε 下猜 x。"""
    a, s2 = math.sqrt(ab), 1 - ab
    return M + a * S**2 * (z - a * M) / (ab * S**2 + s2)


def ddim(z: torch.Tensor, ab_t: float, ab_s: float, x_hat: torch.Tensor) -> torch.Tensor:
    """确定性 DDIM 一步：z_s = α_s·x̂ + σ_s·(z_t − α_t·x̂)/σ_t。"""
    a_t, s_t, a_s, s_s = math.sqrt(ab_t), math.sqrt(1 - ab_t), math.sqrt(ab_s), math.sqrt(1 - ab_s)
    return a_s * x_hat + s_s * (z - a_t * x_hat) / s_t


def distill_target(z: torch.Tensor, ab_t: float, ab_mid: float, ab_s: float) -> tuple[torch.Tensor, torch.Tensor]:
    """渐进蒸馏 Algorithm 2：老师走两步 t → mid → s 到 z''；反推学生一步要用的 x̃，使学生一步也落到 z''。

    x̃ = (z'' − (σ_s/σ_t)·z_t) / (α_s − (σ_s/σ_t)·α_t)。返回 (x̃, z'')。
    """
    z_mid = ddim(z, ab_t, ab_mid, x0_teacher(z, ab_t))
    z2 = ddim(z_mid, ab_mid, ab_s, x0_teacher(z_mid, ab_mid))
    r = math.sqrt(1 - ab_s) / math.sqrt(1 - ab_t)
    x_tilde = (z2 - r * z) / (math.sqrt(ab_s) - r * math.sqrt(ab_t))
    return x_tilde, z2


def c_skip(sigma: float) -> float:
    """一致性模型的跳连系数：σ_data² / ((σ − ε)² + σ_data²)，σ = ε 时正好是 1。"""
    return SIGMA_DATA**2 / ((sigma - EPS) ** 2 + SIGMA_DATA**2)


def c_out(sigma: float) -> float:
    """一致性模型的输出系数：σ_data·(σ − ε)/√(σ_data² + σ²)，σ = ε 时正好是 0。"""
    return SIGMA_DATA * (sigma - EPS) / math.sqrt(SIGMA_DATA**2 + sigma**2)


def ode_point(x_eps: torch.Tensor, sigma: float) -> torch.Tensor:
    """EDM 写法（x = y + σ·n）下，从 ε 处的点沿概率流 ODE 走到 σ 处：(x − M)/√(S² + σ²) 不变。"""
    return M + (x_eps - M) * math.sqrt(S**2 + sigma**2) / math.sqrt(S**2 + EPS**2)


def consistency_fn(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """精确的一致性函数：轨迹上任何一点都映回同一个起点 x_ε。"""
    return M + (x - M) * math.sqrt(S**2 + EPS**2) / math.sqrt(S**2 + sigma**2)


def multistep(z: torch.Tensor, sigmas, g: torch.Generator) -> torch.Tensor:
    """一致性模型 Algorithm 1：先一步映回，再加噪到较小的 σ、再映回……"""
    x = consistency_fn(z, sigmas[0])
    for s in sigmas[1:]:
        noisy = x + math.sqrt(s**2 - EPS**2) * torch.randn(x.shape, generator=g, dtype=x.dtype)
        x = consistency_fn(noisy, s)
    return x


def main():
    print("\n第一步 渐进蒸馏：每轮步数减半")
    for start in (8192, 1024):
        print(f"  {start} 步 → 4 步：{halvings(start, 4)} 轮；→ 1 步：{halvings(start, 1)} 轮")

    print("\n第二步 学生一步 = 老师两步：反推出学生该猜的 x̃")
    ab = torch.cumprod(1 - torch.linspace(1e-4, 0.02, 1000, dtype=torch.float64), 0)
    ab_t, ab_mid, ab_s = float(ab[799]), float(ab[599]), float(ab[399])
    z = torch.tensor([0.7, -1.3], dtype=torch.float64)
    x_tilde, z2 = distill_target(z, ab_t, ab_mid, ab_s)
    one = ddim(z, ab_t, ab_s, x_tilde)
    plain = ddim(z, ab_t, ab_s, x0_teacher(z, ab_t))
    print(f"  t = 800 → 600 → 400：老师两步落到 {[round(v, 4) for v in z2.tolist()]}")
    print(f"  学生用 x̃ = {[round(v, 4) for v in x_tilde.tolist()]} 走一步落到 {[round(v, 4) for v in one.tolist()]}")
    print(f"  如果学生直接用老师的 x̂ 走一大步：{[round(v, 4) for v in plain.tolist()]}（差了一点：两步路是弯的，一步直走走不到）")

    print("\n第三步 一致性模型的边界条件：σ = ε 时 f(x) = x")
    for s in (EPS, 0.5, SIGMA_MAX):
        print(f"  σ = {s}：c_skip = {c_skip(s):.4f}，c_out = {c_out(s):.4f}")

    print("\n第四步 同一条轨迹上的点，都映回同一个起点（自洽性）")
    x_eps = torch.tensor([1.1], dtype=torch.float64)
    for s in (0.1, 1.0, 10.0, SIGMA_MAX):
        x = ode_point(x_eps, s)
        print(f"  σ = {s:5.1f}：轨迹上的点 {float(x):8.3f} → f = {float(consistency_fn(x, s)):.4f}")

    print("\n第五步 一步生成 vs 多步：分布都对，多步还能修正网络的误差（这里网络是精确的）")
    g = torch.Generator().manual_seed(0)
    z = SIGMA_MAX * torch.randn(100000, generator=g, dtype=torch.float64)
    for sig in ([SIGMA_MAX], [SIGMA_MAX, 0.8]):
        x = multistep(z, sig, g)
        print(f"  σ 序列 {sig}：均值 {float(x.mean()):.3f}，标准差 {float(x.std()):.3f}（应为 {M}、{S}）")


if __name__ == "__main__":
    main()
