"""第 6 章 PyTorch 对照：噪声表：线性 vs 余弦、信噪比 SNR、后段在浪费步数。

讲义：diffusion-models/notes/lessons/06-noise-schedule.md
运行：uv run python ch06_noise_schedule.py
"""

import math

import torch

T = 1000
S_OFFSET = 0.008  # Improved DDPM 式 (17) 的小偏移 s
MAX_BETA = 0.999  # 余弦表的 β 截到 0.999，防止最后几步出问题


def linear_alpha_bars(T: int = T) -> torch.Tensor:
    """DDPM 的线性表：β 从 1e-4 到 0.02，ᾱ 是连乘。"""
    return torch.cumprod(1 - torch.linspace(1e-4, 0.02, T, dtype=torch.float64), 0)


def cosine_alpha_bars(T: int = T, s: float = S_OFFSET) -> torch.Tensor:
    """Improved DDPM 式 (17)：ᾱ_t = f(t)/f(0)，f(t) = cos²((t/T + s)/(1 + s) · π/2)；β 截到 0.999。"""
    t = torch.arange(T + 1, dtype=torch.float64)
    f = torch.cos((t / T + s) / (1 + s) * math.pi / 2) ** 2
    ab = f / f[0]
    betas = (1 - ab[1:] / ab[:-1]).clamp(max=MAX_BETA)
    return torch.cumprod(1 - betas, 0)


def snr(ab: torch.Tensor) -> torch.Tensor:
    """信噪比 SNR = ᾱ / (1 − ᾱ)：信号的方差比噪声的方差（VDM 式 2 的写法 α²/σ²）。"""
    return ab / (1 - ab)


def first_t(ab: torch.Tensor, cond) -> int:
    """第一个满足条件的 t（从 1 数）。"""
    return int(cond(ab).nonzero()[0]) + 1


def wasted_tail(ab: torch.Tensor, keep: float = 0.05) -> float:
    """√ᾱ 已经小于 keep（原图只剩 5%）以后的步数占比：这些步里几乎全是噪声。"""
    return float((ab.sqrt() < keep).double().mean())


def main():
    lin, cos = linear_alpha_bars(), cosine_alpha_bars()
    print("\n第一步 两张表的 ᾱ_t（原图还剩 √ᾱ）")
    print("    t     线性 ᾱ     余弦 ᾱ")
    for t in (1, 100, 250, 500, 750, 900, 1000):
        print(f"  {t:4d}  {float(lin[t - 1]):.5f}   {float(cos[t - 1]):.5f}")

    print("\n第二步 信噪比 SNR = ᾱ/(1−ᾱ)，取 log 看更清楚")
    for t in (1, 250, 500, 750, 1000):
        print(f"  t = {t:4d}：线性 log SNR = {math.log(float(snr(lin)[t - 1])):7.2f}，"
              f"余弦 log SNR = {math.log(float(snr(cos)[t - 1])):7.2f}")
    print(f"  SNR 掉到 1（信号和噪声一样大）：线性在 t = {first_t(lin, lambda a: a < 0.5)}，"
          f"余弦在 t = {first_t(cos, lambda a: a < 0.5)}")

    print("\n第三步 后段浪费：√ᾱ < 0.05 以后几乎全是噪声")
    print(f"  线性表 {wasted_tail(lin):.1%} 的步数在这一段；余弦表 {wasted_tail(cos):.1%}")
    print(f"  最后一步 ᾱ_T：线性 {float(lin[-1]):.2e}，余弦 {float(cos[-1]):.2e}")

    print("\n第四步 T 变小时线性表会出问题：T = 100 时 ᾱ_T 不够小，终点不是纯噪声")
    for t_total in (1000, 100):
        print(f"  T = {t_total:4d}：线性 ᾱ_T = {float(linear_alpha_bars(t_total)[-1]):.4f}，"
              f"余弦 ᾱ_T = {float(cosine_alpha_bars(t_total)[-1]):.2e}")


if __name__ == "__main__":
    main()
