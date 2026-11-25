"""第 4 章 PyTorch 对照：DDPM 怎么训练：后验均值、预测噪声 ε、Algorithm 1。

讲义：diffusion-models/notes/lessons/04-ddpm-training.md
运行：uv run python ch04_ddpm_training.py
螺旋数据、时间嵌入和小 MLP 在第 5、7 章也会用到。
"""

import functools
import math

import torch
from torch import nn

T = 1000
BETAS = torch.linspace(1e-4, 0.02, T, dtype=torch.float64)  # DDPM §4：β 从 1e-4 线性涨到 0.02
ALPHAS = 1 - BETAS
ALPHA_BARS = torch.cumprod(ALPHAS, 0)  # ᾱ_t，下标 0 存的是 t = 1


def abar(t: int) -> float:
    """ᾱ_t（t 从 1 数，和论文一致）。"""
    return float(ALPHA_BARS[t - 1])


def make_spiral(n: int, seed: int = 0) -> torch.Tensor:
    """n 个点排成一条螺旋（第 1 章那条），坐标大致在 ±1.3 以内。"""
    g = torch.Generator().manual_seed(seed)
    u = torch.rand(n, generator=g)
    th = 1.5 * math.pi * (1 + 2 * u)
    pts = torch.stack([th * torch.cos(th), th * torch.sin(th)], 1) / 10
    return pts + 0.02 * torch.randn(n, 2, generator=g)


SPIRAL_CURVE = make_spiral(4000, seed=123)  # 量"离螺旋多远"用的参考点


def spiral_distance(x: torch.Tensor) -> float:
    """每个点到螺旋参考点的最近距离，取平均。越小越像螺旋；纯噪声约 0.3。"""
    return float(torch.cdist(x.float(), SPIRAL_CURVE).min(1).values.mean())


def posterior_coefs(t: int) -> tuple[float, float, float]:
    """DDPM 式 (7)：q(x_{t−1} | x_t, x_0) 的均值 = c0·x0 + ct·xt，方差 β̃_t。"""
    ab, ab_prev, b = abar(t), abar(t - 1) if t > 1 else 1.0, float(BETAS[t - 1])
    c0 = math.sqrt(ab_prev) * b / (1 - ab)
    ct = math.sqrt(1 - b) * (1 - ab_prev) / (1 - ab)
    return c0, ct, (1 - ab_prev) / (1 - ab) * b


def mean_from_eps(xt: torch.Tensor, eps: torch.Tensor, t: int) -> torch.Tensor:
    """DDPM 式 (11)：知道噪声 ε，就能写出后验均值 μ = (x_t − β_t/√(1−ᾱ_t)·ε)/√α_t。"""
    b = float(BETAS[t - 1])
    return (xt - b / math.sqrt(1 - abar(t)) * eps) / math.sqrt(1 - b)


def time_embedding(t: torch.Tensor, dim: int = 16) -> torch.Tensor:
    """把步数 t 变成 dim 个 sin / cos（和 Transformer 的位置编码同一个写法）。"""
    half = dim // 2
    freqs = torch.exp(-math.log(1000.0) * torch.arange(half) / half)
    ang = t.float()[:, None] * freqs[None]
    return torch.cat([torch.sin(ang), torch.cos(ang)], 1)


class EpsMLP(nn.Module):
    """输入 (x_t, t)，输出和 x_t 一样形状的预测噪声 ε_θ。2D 玩具版，三层 128 宽。"""

    def __init__(self, width: int = 128, out: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 + 16, width), nn.SiLU(),
            nn.Linear(width, width), nn.SiLU(),
            nn.Linear(width, width), nn.SiLU(),
            nn.Linear(width, out),
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([x, time_embedding(t)], 1))


def train_eps_model(steps: int = 4000, batch: int = 1024, seed: int = 0, log_every: int = 0):
    """Algorithm 1：抽 x0、抽 t、抽 ε，拼出 x_t，让网络猜 ε，loss = ‖ε − ε_θ‖²。返回 (模型, loss 记录)。

    loss 记录是每 log_every 步的平均值（单个 batch 的 loss 抖得厉害）。小网络用太多线程反而慢，训练时临时最多用 4 个线程。
    """
    threads = torch.get_num_threads()
    torch.set_num_threads(min(4, threads))
    torch.manual_seed(seed)
    data = make_spiral(20000, seed=seed)
    model = EpsMLP()
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    ab = ALPHA_BARS.float()
    history, running = [], []
    for step in range(1, steps + 1):
        x0 = data[torch.randint(len(data), (batch,))]                 # 第 2 行：x0 ~ q(x0)
        t = torch.randint(1, T + 1, (batch,))                         # 第 3 行：t ~ Uniform{1..T}
        eps = torch.randn_like(x0)                                    # 第 4 行：ε ~ N(0, I)
        a = ab[t - 1][:, None]
        xt = a.sqrt() * x0 + (1 - a).sqrt() * eps                     # 第 3 章的闭式一步跳到 x_t
        loss = ((eps - model(xt, t)) ** 2).sum(1).mean()              # 第 5 行：‖ε − ε_θ(x_t, t)‖²
        opt.zero_grad()
        loss.backward()
        opt.step()
        running.append(float(loss.detach()))
        if log_every and step % log_every == 0:
            history.append((step, sum(running) / len(running)))
            running = []
    torch.set_num_threads(threads)
    return model, history


@functools.cache
def trained_model():
    """训练好的 ε 模型（默认设置），同一次运行里只训练一次；第 5、7 章直接拿来采样。"""
    return train_eps_model()[0]


def eps_coef(t: int) -> float:
    """式 (11) 里 ε 前面的系数 β_t / (√α_t · √(1−ᾱ_t))：均值 = x_t/√α_t − 这个数 × ε。"""
    b = float(BETAS[t - 1])
    return b / (math.sqrt(1 - b) * math.sqrt(1 - abar(t)))


def main():
    print("\n第一步 后验：知道 x0 时，x_{t−1} 落在哪（DDPM 式 7）")
    for t in (2, 100, 1000):
        c0, ct, var = posterior_coefs(t)
        print(f"  t = {t:4d}：均值 = {c0:.4f}·x0 + {ct:.4f}·x_t，方差 β̃ = {var:.6f}（β_t = {float(BETAS[t - 1]):.6f}）")

    print("\n第二步 只要猜出 ε，均值就能写出来（式 11）")
    x0 = torch.tensor([1.0, 0.5], dtype=torch.float64)
    eps = torch.tensor([0.3, -1.2], dtype=torch.float64)
    t = 100
    xt = math.sqrt(abar(t)) * x0 + math.sqrt(1 - abar(t)) * eps
    c0, ct, _ = posterior_coefs(t)
    print("  x_t =", [round(v, 4) for v in xt.tolist()])
    print("  用 x0 算的均值 =", [round(v, 4) for v in (c0 * x0 + ct * xt).tolist()])
    print("  用 ε 算的均值  =", [round(v, 4) for v in mean_from_eps(xt, eps, t).tolist()], "← 两个一样")

    print("\n第三步 为什么猜 ε：ε 永远是标准正态，大小不随 t 变；均值只是 x_t 减一点点 ε")
    for t in (1, 10, 100, 500, 1000):
        print(f"  t = {t:4d}：均值 = x_t/{math.sqrt(1 - float(BETAS[t - 1])):.5f} − {eps_coef(t):.4f} × ε")

    print("\n第四步 Algorithm 1：在螺旋上训练一个猜噪声的小网络")
    model, hist = train_eps_model(log_every=500)
    for step, loss in hist:
        print(f"  第 {step - 499:4d}–{step:4d} 步平均 loss = {loss:.3f}")
    print(f"  参数量 {sum(p.numel() for p in model.parameters())}；纯猜 0 的 loss = 2（两个维度各 1）")


if __name__ == "__main__":
    main()
