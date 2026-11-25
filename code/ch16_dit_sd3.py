"""第 16 章 PyTorch 对照：DiT 与 SD3：把 z 切成 patch 当 token；adaLN-Zero；logit-normal 抽 t；分辨率平移。

讲义：diffusion-models/notes/lessons/16-dit-sd3.md
运行：uv run python ch16_dit_sd3.py
"""

import math

import torch
from torch import nn


def patchify(z: torch.Tensor, p: int) -> torch.Tensor:
    """(B, C, I, I) → (B, (I/p)², p·p·C)：每 p×p 一块拉平成一个 token（DiT 图 4）。"""
    b, c, h, w = z.shape
    z = z.reshape(b, c, h // p, p, w // p, p).permute(0, 2, 4, 3, 5, 1)
    return z.reshape(b, (h // p) * (w // p), p * p * c)


def unpatchify(tok: torch.Tensor, p: int, c: int, size: int) -> torch.Tensor:
    """patchify 的逆：token 拼回 (B, C, I, I)。"""
    b, n, _ = tok.shape
    g = size // p
    return tok.reshape(b, g, g, p, p, c).permute(0, 5, 1, 3, 2, 4).reshape(b, c, size, size)


class AdaLNZeroBlock(nn.Module):
    """DiT 块：条件 c（时间 + 类别）回归出 γ、β、α 各两组；α 初始化成 0，整块一开始就是恒等映射。"""

    def __init__(self, d: int, heads: int = 4):
        super().__init__()
        self.norm1 = nn.LayerNorm(d, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(d, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.ada = nn.Linear(d, 6 * d)
        nn.init.zeros_(self.ada.weight)  # "adaLN-Zero"：调制网络输出全 0
        nn.init.zeros_(self.ada.bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        g1, b1, a1, g2, b2, a2 = self.ada(c)[:, None].chunk(6, -1)
        h = self.norm1(x) * (1 + g1) + b1
        x = x + a1 * self.attn(h, h, h, need_weights=False)[0]
        h = self.norm2(x) * (1 + g2) + b2
        return x + a2 * self.mlp(h)


def logit_normal_pdf(t: torch.Tensor, m: float = 0.0, s: float = 1.0) -> torch.Tensor:
    """SD3 式 (19)：π(t) = 1/(s√(2π)) · 1/(t(1−t)) · exp(−(logit t − m)²/(2s²))。"""
    lg = torch.log(t / (1 - t))
    return torch.exp(-((lg - m) ** 2) / (2 * s**2)) / (s * math.sqrt(2 * math.pi) * t * (1 - t))


def sample_logit_normal(n: int, m: float = 0.0, s: float = 1.0, seed: int = 0) -> torch.Tensor:
    """u ~ N(m, s²)，t = sigmoid(u)：中间的 t 抽得多，两头抽得少。"""
    return torch.sigmoid(m + s * torch.randn(n, generator=torch.Generator().manual_seed(seed)))


def shift(t: float, alpha: float) -> float:
    """SD3 式 (23)：t_m = α·t_n / (1 + (α − 1)·t_n)，α = √(m/n)；α > 1 把 t 往噪声那头推。"""
    return alpha * t / (1 + (alpha - 1) * t)


def main():
    print("\n第一步 patchify：32×32×4 的 z 切成 p×p 的块，每块一个 token")
    z = torch.arange(2 * 4 * 32 * 32, dtype=torch.float32).reshape(2, 4, 32, 32)
    for p in (2, 4, 8):
        tok = patchify(z, p)
        print(f"  p = {p}：{tuple(tok.shape)}，token 数 (32/{p})² = {(32 // p) ** 2}，每个 token {p * p * 4} 个数")
    print("  拼回去和原来一样：", bool(torch.equal(unpatchify(patchify(z, 2), 2, 4, 32), z)))

    print("\n第二步 token 数翻 4 倍，自注意力的计算量约翻 16 倍")
    for p in (8, 4, 2):
        n = (32 // p) ** 2
        print(f"  p = {p}：{n:4d} 个 token，注意力分数矩阵 {n}×{n} = {n * n:,} 个数")

    print("\n第三步 adaLN-Zero：调制输出全 0，块一开始什么都不改（恒等映射）")
    torch.manual_seed(0)
    blk = AdaLNZeroBlock(64)
    x, c = torch.randn(2, 16, 64), torch.randn(2, 64)
    with torch.no_grad():
        print(f"  输出和输入的最大差：{float((blk(x, c) - x).abs().max()):.1e}")
        blk.ada.weight.normal_(0, 0.02)
        print(f"  调制层有了权重以后：{float((blk(x, c) - x).abs().max()):.3f}")

    print("\n第四步 SD3 的 logit-normal：t 不再均匀抽，中间抽得多")
    t = sample_logit_normal(100000)
    mid = float(((t > 0.25) & (t < 0.75)).float().mean())
    ends = float(((t < 0.05) | (t > 0.95)).float().mean())
    print(f"  lognorm(0, 1)：t 在 (0.25, 0.75) 的比例 {mid:.3f}（均匀抽是 0.5）；t 在两头 5% 以内的比例 {ends:.3f}（均匀是 0.1）")
    print(f"  密度 π(0.5) = {float(logit_normal_pdf(torch.tensor(0.5))):.3f}，π(0.1) = {float(logit_normal_pdf(torch.tensor(0.1))):.3f}")

    print("\n第五步 分辨率越高，t 往噪声那头平移（SD3 里 t = 1 是噪声；1024² 用 α = 3）")
    for tn in (0.25, 0.5, 0.75):
        print(f"  t = {tn}：α = 3 平移后 {shift(tn, 3.0):.3f}")


if __name__ == "__main__":
    main()
