"""第 5 章 PyTorch 对照：DDPM 怎么采样：Algorithm 2、两种方差、中途猜原图 x̂0。

讲义：diffusion-models/notes/lessons/05-ddpm-sampling.md
运行：uv run python ch05_ddpm_sampling.py
模型用第 4 章 Algorithm 1 训练的那个小 MLP（每次运行重新训练，约几秒）。
"""

import math

import torch

from ch04_ddpm_training import BETAS, T, abar, make_spiral, spiral_distance, trained_model


def sigma_choice(t: int, kind: str) -> float:
    """§3.2 两种固定方差：σ_t² = β_t（大），或 σ_t² = β̃_t（小）。返回 σ_t。"""
    b = float(BETAS[t - 1])
    if kind == "beta" or t == 1:
        return math.sqrt(b) if kind == "beta" else 0.0
    return math.sqrt((1 - abar(t - 1)) / (1 - abar(t)) * b)


@torch.no_grad()
def ddpm_sample(model, n: int = 2000, seed: int = 0, kind: str = "beta", keep=()) -> tuple[torch.Tensor, dict]:
    """Algorithm 2：从 x_T ~ N(0, I) 出发，t = T..1 每步 x_{t−1} = (x_t − β_t/√(1−ᾱ_t)·ε_θ)/√α_t + σ_t z。

    keep 里列的 t 会记下当时的 x_t 和网络猜的原图 x̂0，用来画"生成过程"。
    """
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 2, generator=g)
    snaps = {}
    for t in range(T, 0, -1):
        tt = torch.full((n,), t)
        eps = model(x, tt)
        b, ab = float(BETAS[t - 1]), abar(t)
        if t in keep:
            snaps[t] = (x.clone(), (x - math.sqrt(1 - ab) * eps) / math.sqrt(ab))
        z = torch.randn(n, 2, generator=g) if t > 1 else torch.zeros(n, 2)
        x = (x - b / math.sqrt(1 - ab) * eps) / math.sqrt(1 - b) + sigma_choice(t, kind) * z
    return x, snaps


def predict_x0(xt: torch.Tensor, eps: torch.Tensor, t: int) -> torch.Tensor:
    """把式 (4) 倒过来：x̂0 = (x_t − √(1−ᾱ_t)·ε)/√ᾱ_t。"""
    return (xt - math.sqrt(1 - abar(t)) * eps) / math.sqrt(abar(t))


def one_step_by_hand(xt, eps_hat, z, t):
    """Algorithm 2 第 4 行，一个点手算：返回 (均值, σ_t, x_{t−1})。"""
    b = float(BETAS[t - 1])
    mean = (xt - b / math.sqrt(1 - abar(t)) * eps_hat) / math.sqrt(1 - b)
    s = math.sqrt(b)
    return mean, s, mean + s * z


def main():
    print("\n第一步 Algorithm 2 第 4 行，一个点手算（t = 1000，数是编的）")
    xt, eps_hat, z = torch.tensor([0.8, -0.3]), torch.tensor([0.5, -0.2]), torch.tensor([0.1, 0.4])
    mean, s, x_prev = one_step_by_hand(xt, eps_hat, z, 1000)
    print("  均值 =", [round(v, 4) for v in mean.tolist()], f" σ_t = √β_t = {s:.4f}")
    print("  x_999 =", [round(v, 4) for v in x_prev.tolist()])

    print("\n第二步 训练一个模型（第 4 章 Algorithm 1），再从纯噪声走 1000 步")
    model = trained_model()
    noise = torch.randn(2000, 2, generator=torch.Generator().manual_seed(9))
    print(f"  纯噪声离螺旋的平均距离 {spiral_distance(noise):.3f}；真螺旋 {spiral_distance(make_spiral(2000, 5)):.3f}")
    keep = (1000, 750, 500, 250, 100, 1)
    x, snaps = ddpm_sample(model, keep=keep)
    for t in keep:
        xt_, x0_ = snaps[t]
        print(f"  t = {t:4d}：x_t 离螺旋 {spiral_distance(xt_):.3f}，网络猜的 x̂0 离螺旋 {spiral_distance(x0_):.3f}")
    print(f"  走完 1000 步：x_0 离螺旋 {spiral_distance(x):.3f}")

    print("\n第三步 两种方差：σ² = β 和 σ² = β̃，生成质量差不多（DDPM §3.2）")
    for kind in ("beta", "beta_tilde"):
        x, _ = ddpm_sample(model, kind=kind)
        print(f"  σ² = {'β ' if kind == 'beta' else 'β̃'}：离螺旋 {spiral_distance(x):.3f}")
    print(f"  t = 2 时 √β = {sigma_choice(2, 'beta'):.4f}，√β̃ = {sigma_choice(2, 'beta_tilde'):.4f}；"
          f"t = 1000 时两者都 ≈ {sigma_choice(1000, 'beta'):.4f}")

    print("\n第四步 去掉随机项 z（σ = 0）会怎样：点挤到一起，不再铺满螺旋")
    g = torch.Generator().manual_seed(0)
    x = torch.randn(2000, 2, generator=g)
    with torch.no_grad():
        for t in range(T, 0, -1):
            b, ab = float(BETAS[t - 1]), abar(t)
            x = (x - b / math.sqrt(1 - ab) * model(x, torch.full((2000,), t))) / math.sqrt(1 - b)
    spread = float(x.std(0).mean())
    ref = float(make_spiral(2000, 5).std(0).mean())
    print(f"  σ = 0：离螺旋 {spiral_distance(x):.3f}，点的散布（标准差）{spread:.3f}；真螺旋散布 {ref:.3f}")


if __name__ == "__main__":
    main()
