"""第 2 章 PyTorch 对照：VAE = 压缩再还原 + 一团雾 + KL + 重参数化。

讲义：diffusion-models/notes/lessons/02-vae.md
运行：uv run python ch02_vae.py
"""

import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Normal, kl_divergence

W = torch.tensor([0.6, 0.8])  # 第一步编的权重：编码 z = w·x，解码 x̂ = z·w
IMAGES = torch.tensor([[3.0, 4.0], [1.0, 0.0]])  # 两张"只有 2 个数的图"
KL_CASES = [(0.0, 1.0), (2.0, 1.0), (0.0, 0.1), (5.0, 0.5)]  # 第三步表里的四团雾 (μ, σ)


def encode_point(x: torch.Tensor) -> torch.Tensor:
    """普通自编码器的编码：2 个数压成 1 个数，z = 0.6·x1 + 0.8·x2。"""
    return x @ W


def decode_point(z: torch.Tensor) -> torch.Tensor:
    """普通自编码器的解码：1 个数变回 2 个数，x̂ = z × [0.6, 0.8]。"""
    return z * W


def recon_error(x: torch.Tensor, x_hat: torch.Tensor) -> torch.Tensor:
    """重建误差：对位相减、平方、加起来。"""
    return F.mse_loss(x_hat, x, reduction="sum")


def fraction_within_two_sigma(mu: float, sigma: float, n: int = 10000) -> float:
    """从 N(μ, σ²) 抽 n 个数，数一数有多少落在 μ ± 2σ 里。"""
    torch.manual_seed(0)
    z = Normal(mu, sigma).sample((n,))
    return float(((z >= mu - 2 * sigma) & (z <= mu + 2 * sigma)).float().mean())


def kl_to_standard(mu: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """一维高斯 N(μ, σ²) 到 N(0, 1) 的 KL：½(μ² + σ² − 1 − ln σ²)。"""
    return 0.5 * (mu**2 + sigma**2 - 1 - torch.log(sigma**2))


def kl_by_torch(mu: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """同一个 KL，用 torch.distributions 现成的函数算。"""
    return kl_divergence(Normal(mu, sigma), Normal(torch.tensor(0.0), torch.tensor(1.0)))


def reparameterize(mu: torch.Tensor, sigma: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
    """重参数化：z = μ + σ·ε，随机数 ε 从外面送进来。"""
    return mu + sigma * eps


def reparam_grads(mu: float, sigma: float, eps: float) -> tuple[float, float, float]:
    """算 z，再问 μ、σ 各挪一点 z 怎么变（导数）。返回 (z, dz/dμ, dz/dσ)。"""
    m = torch.tensor(mu, requires_grad=True)
    s = torch.tensor(sigma, requires_grad=True)
    z = reparameterize(m, s, torch.tensor(eps))
    z.backward()
    return float(z.detach()), float(m.grad), float(s.grad)


class TinyVAE(nn.Module):
    """一个最小的 VAE：2 个数进，编成 1 个 z 的雾（μ、log σ²），再解码回 2 个数。"""

    def __init__(self, beta: float = 1.0) -> None:
        super().__init__()
        self.enc = nn.Linear(2, 2)  # 输出两个数：μ 和 log σ²
        self.dec = nn.Sequential(nn.Linear(1, 16), nn.ReLU(), nn.Linear(16, 2))
        self.beta = beta  # KL 项的权重；LDM 里大约是 1e-6

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mu, logvar = self.enc(x).unbind(-1)
        return mu, logvar

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        sigma = torch.exp(0.5 * logvar)  # log σ² → σ，保证是正数
        z = reparameterize(mu, sigma, torch.randn_like(mu))
        x_hat = self.dec(z[:, None])
        recon = ((x_hat - x) ** 2).sum(-1).mean()  # 每张图求和，再对一批取平均
        kl = (0.5 * (mu**2 + logvar.exp() - 1 - logvar)).mean()  # 每张图（这里 z 只有 1 个数），再取平均
        return x_hat, recon, kl


def main() -> None:
    print("\n第一步：普通自编码器，2 个数压成 1 个再还原")
    for x in IMAGES:
        z = encode_point(x)
        x_hat = decode_point(z)
        print(
            f"  x = {x.tolist()} → z = {float(z):.1f} → x̂ = {[round(v, 2) for v in x_hat.tolist()]}"
            f"，重建误差 {float(recon_error(x, x_hat)):.2f}"
        )

    print("\n第二步：一团雾 N(5.0, 0.5²)，大约 95% 落在 μ ± 2σ = [4.0, 6.0]")
    print(f"  抽 10000 个，落在 [4.0, 6.0] 里的比例：{fraction_within_two_sigma(5.0, 0.5):.3f}")

    print("\n第三步：KL = ½(μ² + σ² − 1 − ln σ²)，手写和 torch 现成函数对一对")
    for mu, s in KL_CASES:
        m, sg = torch.tensor(mu), torch.tensor(s)
        print(f"  μ = {mu}, σ = {s}：手写 {float(kl_to_standard(m, sg)):.2f}，torch {float(kl_by_torch(m, sg)):.2f}")

    print("\n第四步：重参数化 z = μ + σ·ε，μ = 5.0、σ = 0.5、ε = −1.2")
    z, dmu, dsigma = reparam_grads(5.0, 0.5, -1.2)
    print(f"  z = {z:.1f}；dz/dμ = {dmu:.1f}，dz/dσ = {dsigma:.1f}（就是 ε）")
    m = torch.tensor(5.0, requires_grad=True)
    s = torch.tensor(0.5, requires_grad=True)
    print("  Normal(μ, σ).sample() 能求导吗：", Normal(m, s).sample().grad_fn is not None)
    print("  Normal(μ, σ).rsample() 能求导吗：", Normal(m, s).rsample().grad_fn is not None)

    print("\n第三、四步合在一起：TinyVAE 跑一次前向，看两项 loss")
    torch.manual_seed(0)
    vae = TinyVAE(beta=1.0)
    with torch.no_grad():  # 只看数，不训练
        _, recon, kl = vae(IMAGES)
    print(
        f"  重建 {float(recon):.3f} + {vae.beta} × KL {float(kl):.3f} = loss {float(recon + vae.beta * kl):.3f}"
        "（网络还没训练，数是随机初始化给的）"
    )


if __name__ == "__main__":
    main()
