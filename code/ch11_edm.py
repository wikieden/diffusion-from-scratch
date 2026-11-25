"""第 11 章 PyTorch 对照：EDM：用噪声大小 σ 当时间；预处理 c_skip / c_out / c_in；ρ = 7 的步子；Heun 二阶。

讲义：diffusion-models/notes/lessons/11-edm.md
运行：uv run python ch11_edm.py
误差对比用一维高斯数据 N(M, S²)：最好的去噪器 D 和 ODE 终点都有精确公式。
"""

import math

import torch

SIGMA_MIN, SIGMA_MAX, RHO = 0.002, 80.0, 7.0  # EDM 表 1 / 式 (5)
SIGMA_DATA = 0.5  # 数据的标准差 σ_data
P_MEAN, P_STD = -1.2, 1.2  # 训练时 ln σ ~ N(P_mean, P_std²)
M, S = 0.3, 0.5  # 误差对比用的数据 N(0.3, 0.5²)（编的；S 取成和 σ_data 一样）


def sigma_steps(n: int, rho: float = RHO) -> list[float]:
    """EDM 式 (5)：σ_i = (σ_max^{1/ρ} + i/(N−1)·(σ_min^{1/ρ} − σ_max^{1/ρ}))^ρ，最后补一个 0。"""
    a, b = SIGMA_MAX ** (1 / rho), SIGMA_MIN ** (1 / rho)
    return [(a + i / (n - 1) * (b - a)) ** rho for i in range(n)] + [0.0]


def precond(sigma: float, sd: float = SIGMA_DATA) -> dict[str, float]:
    """EDM 表 1 的预处理：D(x; σ) = c_skip·x + c_out·F(c_in·x; c_noise)。"""
    return {
        "c_skip": sd**2 / (sigma**2 + sd**2),
        "c_out": sigma * sd / math.sqrt(sigma**2 + sd**2),
        "c_in": 1 / math.sqrt(sigma**2 + sd**2),
        "c_noise": 0.25 * math.log(sigma),
        "weight": (sigma**2 + sd**2) / (sigma * sd) ** 2,  # λ(σ)
    }


def target_std(sigma: float, n: int = 200000, seed: int = 0) -> tuple[float, float]:
    """网络 F 真正要学的目标 (y − c_skip·x)/c_out 的标准差：预处理后不管 σ 多大都约为 1。

    返回 (不预处理时直接猜 y 的输入 x 的标准差, 预处理后 F 目标的标准差)。数据 y ~ N(0, σ_data²)。
    """
    g = torch.Generator().manual_seed(seed)
    y = SIGMA_DATA * torch.randn(n, generator=g, dtype=torch.float64)
    x = y + sigma * torch.randn(n, generator=g, dtype=torch.float64)
    p = precond(sigma)
    return float(x.std()), float(((y - p["c_skip"] * x) / p["c_out"]).std())


def d_star(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """数据是 N(M, S²) 时最好的去噪器：D(x; σ) = (S²·x + σ²·M)/(S² + σ²)。"""
    return (S**2 * x + sigma**2 * M) / (S**2 + sigma**2)


def exact(x_start: torch.Tensor, s0: float, s1: float) -> torch.Tensor:
    """ODE dx/dσ = (x − D)/σ 的精确解：(x − M)/√(S² + σ²) 一路不变。"""
    return M + (x_start - M) * math.sqrt(S**2 + s1**2) / math.sqrt(S**2 + s0**2)


def sample(x: torch.Tensor, n: int, heun: bool, rho: float = RHO) -> tuple[torch.Tensor, int]:
    """EDM Algorithm 1（确定性）：欧拉一步，Heun 再用终点的斜率修正（最后一步到 0 不修正）。返回 (终点, NFE)。"""
    sig = sigma_steps(n, rho)
    nfe = 0
    for s0, s1 in zip(sig[:-1], sig[1:]):
        d0 = (x - d_star(x, s0)) / s0
        nfe += 1
        x_next = x + (s1 - s0) * d0
        if heun and s1 > 0:
            d1 = (x_next - d_star(x_next, s1)) / s1
            nfe += 1
            x_next = x + (s1 - s0) * 0.5 * (d0 + d1)
        x = x_next
    return x, nfe


def main():
    print("\n第一步 用 σ 当时间：x = y + σ·n，σ 就是噪声有多大")
    for n in (5, 18):
        print(f"  N = {n:2d}：σ =", [round(v, 3) for v in sigma_steps(n)])

    print("\n第二步 ρ 决定步子挤在哪：ρ = 1 均匀，ρ = 7 挤到小 σ 那头")
    for rho in (1.0, 3.0, 7.0):
        sig = sigma_steps(18, rho)
        print(f"  ρ = {rho:.0f}：σ < 1 的步数 {sum(1 for s in sig[:-1] if s < 1):2d} / 18，σ_min 前一个 σ = {sig[-3]:.4f}")

    print("\n第三步 预处理：σ 从 0.002 到 80，网络的输入和目标都保持差不多大")
    print("      σ     c_skip   c_out    c_in    c_noise   x 的标准差  F 目标的标准差")
    for s in (0.002, 0.5, 80.0):
        p = precond(s)
        xs, fs = target_std(s)
        print(f"  {s:6.3f}  {p['c_skip']:.4f}  {p['c_out']:.4f}  {p['c_in']:.4f}  {p['c_noise']:7.3f}   "
              f"{xs:8.3f}      {fs:.3f}")
    lo, hi = math.exp(P_MEAN - 2 * P_STD), math.exp(P_MEAN + 2 * P_STD)
    print(f"  训练时 ln σ ~ N(−1.2, 1.2²)：95% 的 σ 落在 {lo:.3f} 到 {hi:.3f}")

    print("\n第四步 Heun 二阶 vs 欧拉：σ 从 80 走到 0，离精确终点多远")
    x0 = torch.linspace(-4, 4, 9, dtype=torch.float64) * SIGMA_MAX
    ref = exact(x0, SIGMA_MAX, 0.0)
    for n, heun in ((18, False), (36, False), (72, False), (18, True), (36, True)):
        out, nfe = sample(x0.clone(), n, heun)
        print(f"  {'Heun' if heun else '欧拉'} N = {n:2d}（NFE = {nfe:2d}）：最大误差 {float((out - ref).abs().max()):.2e}")

    print("\n第五步 同样 Heun 18 步，ρ 不同")
    for rho in (1.0, 3.0, 7.0):
        out, _ = sample(x0.clone(), 18, True, rho)
        print(f"  ρ = {rho:.0f}：最大误差 {float((out - ref).abs().max()):.2e}")

if __name__ == "__main__":
    main()
