"""第 9 章 PyTorch 对照：score = 往密度高处走的方向；去噪就是在估 score；Langevin 和退火 Langevin。

讲义：diffusion-models/notes/lessons/09-score-langevin.md
运行：uv run python ch09_score_langevin.py
数据取一维两峰混合：20% 在 −4、80% 在 +4，每峰标准差 1（照 NCSN 图 3 的设定缩成一维）。加噪后的 score 有精确公式。
"""

import math

import torch

WEIGHTS = (0.2, 0.8)
MEANS = (-4.0, 4.0)
STD = 1.0


def gauss_score(x: torch.Tensor, mu: float, var: float) -> torch.Tensor:
    """高斯 N(μ, var) 的 score：∇ log p = −(x − μ)/var。"""
    return -(x - mu) / var


def mixture_score(x: torch.Tensor, sigma: float = 0.0) -> torch.Tensor:
    """两峰混合加上 N(0, σ²) 噪声以后的 score（每峰方差变成 1 + σ²）。"""
    var = STD**2 + sigma**2
    logs = torch.stack([math.log(w) - 0.5 * (x - m) ** 2 / var for w, m in zip(WEIGHTS, MEANS)])
    resp = torch.softmax(logs, 0)  # 每个点属于哪个峰的概率
    return sum(r * gauss_score(x, m, var) for r, m in zip(resp, MEANS))


def tweedie(x_noisy: torch.Tensor, sigma: float, score: torch.Tensor) -> torch.Tensor:
    """Tweedie 公式：E[x | x̃] = x̃ + σ²·score(x̃)：沿 score 走 σ² 那么远，就是"最可能的干净点"的平均。"""
    return x_noisy + sigma**2 * score


def langevin(x: torch.Tensor, score_fn, step: float, n_steps: int, g: torch.Generator) -> torch.Tensor:
    """Langevin：x ← x + (δ/2)·score(x) + √δ·z。只要 score，不要密度本身。"""
    for _ in range(n_steps):
        x = x + step / 2 * score_fn(x) + math.sqrt(step) * torch.randn(x.shape, generator=g, dtype=x.dtype)
    return x


def annealed_langevin(x: torch.Tensor, sigmas, steps_per_level: int, eps: float, g: torch.Generator) -> torch.Tensor:
    """NCSN Algorithm 1：噪声从大到小，每一档跑几步 Langevin，步长 α_i = ε·σ_i²/σ_L²。"""
    for s in sigmas:
        a = eps * s**2 / sigmas[-1] ** 2
        x = langevin(x, lambda y, s=s: mixture_score(y, s), a, steps_per_level, g)
    return x


def right_fraction(x: torch.Tensor) -> float:
    """落在右峰（x > 0）的比例；正确答案是 0.8。"""
    return float((x > 0).double().mean())


def geometric_sigmas(hi: float, lo: float, n: int) -> list[float]:
    """σ_1 > … > σ_L，等比数列。"""
    return [hi * (lo / hi) ** (i / (n - 1)) for i in range(n)]


def main():
    print("\n第一步 score 是一个箭头：指向密度更高的地方，越远越长")
    x = torch.tensor([-1.0, 0.0, 2.0, 3.0], dtype=torch.float64)
    print("  N(0, 1) 在 x = -1, 0, 2, 3 的 score：", gauss_score(x, 0.0, 1.0).tolist())

    print("\n第二步 加噪以后，score = −ε/σ 的平均：去噪网络就在估 score")
    x_clean, sigma, eps = 1.0, 0.5, 0.8
    x_noisy = x_clean + sigma * eps
    print(f"  干净点 {x_clean}，σ = {sigma}，ε = {eps}：加噪后 {x_noisy}；这一次的 −ε/σ = {-eps / sigma}")
    xn = torch.tensor([x_noisy], dtype=torch.float64)
    s = gauss_score(xn, 0.0, 1.0 + sigma**2)  # 数据 N(0, 1) 加噪后是 N(0, 1 + σ²)
    print(f"  数据是 N(0, 1) 时加噪分布 N(0, 1.25) 的 score = {float(s):.4f}")
    print(f"  Tweedie：E[x | x̃ = {x_noisy}] = {float(tweedie(xn, sigma, s)):.4f}（= x̃/(1 + σ²)）")

    print("\n第三步 Langevin：跟着 score 走 + 每步加一点噪声，就能从分布里抽样")
    g = torch.Generator().manual_seed(0)
    x0 = torch.randn(5000, generator=g, dtype=torch.float64) * 0.5 + 4.0  # 从右峰附近出发
    out = langevin(x0, lambda y: gauss_score(y, 4.0, 1.0), 0.1, 500, g)
    print(f"  单个高斯 N(4, 1)：均值 {float(out.mean()):.3f}，标准差 {float(out.std()):.3f}")

    print("\n第四步 两峰混合：只用干净数据的 score，Langevin 分不对两峰的比例")
    x_init = torch.rand(5000, generator=g, dtype=torch.float64) * 16 - 8  # 从 [-8, 8] 均匀出发
    print(f"  出发时右峰比例 {right_fraction(x_init):.3f}")
    out = langevin(x_init, mixture_score, 0.1, 1000, g)
    print(f"  Langevin 1000 步后右峰比例 {right_fraction(out):.3f}（正确答案 0.8）")

    print("\n第五步 退火 Langevin（NCSN）：先用大噪声的 score 把比例分对，再一档档减小噪声")
    sig = geometric_sigmas(20.0, 0.1, 10)
    print("  σ：", [round(v, 3) for v in sig])
    out = annealed_langevin(x_init.clone(), sig, 100, 0.01, g)
    print(f"  退火后右峰比例 {right_fraction(out):.3f}；右峰的标准差 {float(out[out > 0].std()):.3f}（应为 1）")


if __name__ == "__main__":
    main()
