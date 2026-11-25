"""第 15 章 PyTorch 对照：图片上的去噪网络：U-Net、时间嵌入；潜空间扩散 LDM 省在哪。

讲义：diffusion-models/notes/lessons/15-unet-ldm.md
运行：uv run python ch15_unet_ldm.py
"""

import math

import torch
from torch import nn

SD_SCALE = 0.18215  # Stable Diffusion v1 配置里的 scale_factor：把 VAE 的 z 缩到标准差约 1


def time_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """DDPM 用 Transformer 的正弦位置编码表示 t：前一半 sin，后一半 cos，频率从 1 到 1/10000。"""
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half) / half)
    ang = t.float()[:, None] * freqs[None]
    return torch.cat([torch.sin(ang), torch.cos(ang)], 1)


class ResBlock(nn.Module):
    """两层 3×3 卷积 + 残差；时间嵌入经过一个线性层，按通道加到中间。"""

    def __init__(self, c_in: int, c_out: int, t_dim: int):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, padding=1)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, padding=1)
        self.t_proj = nn.Linear(t_dim, c_out)
        self.norm1, self.norm2 = nn.GroupNorm(8, c_in), nn.GroupNorm(8, c_out)
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x, temb):
        h = self.conv1(torch.nn.functional.silu(self.norm1(x)))
        h = h + self.t_proj(temb)[:, :, None, None]          # 每个通道加一个和 t 有关的数
        h = self.conv2(torch.nn.functional.silu(self.norm2(h)))
        return h + self.skip(x)


class TinyUNet(nn.Module):
    """32×32 → 16×16 → 8×8 再回来；下采样路上的特征通过跳连直接送到同尺寸的上采样路。"""

    def __init__(self, c: int = 3, base: int = 32, t_dim: int = 64):
        super().__init__()
        self.t_dim = t_dim
        self.t_mlp = nn.Sequential(nn.Linear(t_dim, t_dim), nn.SiLU(), nn.Linear(t_dim, t_dim))
        self.inp = nn.Conv2d(c, base, 3, padding=1)
        self.down1, self.down2 = ResBlock(base, base, t_dim), ResBlock(base, 2 * base, t_dim)
        self.pool = nn.AvgPool2d(2)
        self.mid = ResBlock(2 * base, 2 * base, t_dim)
        self.up = nn.Upsample(scale_factor=2)
        self.up2 = ResBlock(4 * base, base, t_dim)            # 拼上跳连：2·base + 2·base
        self.up1 = ResBlock(2 * base, base, t_dim)            # base + base
        self.out = nn.Conv2d(base, c, 3, padding=1)

    def forward(self, x, t, trace: list | None = None):
        temb = self.t_mlp(time_embedding(t, self.t_dim))
        h0 = self.inp(x)
        h1 = self.down1(h0, temb)                             # 32×32
        h2 = self.down2(self.pool(h1), temb)                  # 16×16
        m = self.mid(self.pool(h2), temb)                     # 8×8
        u2 = self.up2(torch.cat([self.up(m), h2], 1), temb)   # 回到 16×16，拼上 h2
        u1 = self.up1(torch.cat([self.up(u2), h1], 1), temb)  # 回到 32×32，拼上 h1
        if trace is not None:
            trace += [("输入", x), ("下 1", h1), ("下 2", h2), ("中间", m), ("上 2", u2), ("上 1", u1)]
        return self.out(u1)


def latent_shape(h: int, w: int, f: int, c: int) -> tuple[int, int, int]:
    """LDM 第一阶段：H×W×3 的图压成 (H/f)×(W/f)×c 的 z。"""
    return h // f, w // f, c


def compression(h: int, w: int, f: int, c: int) -> float:
    """压缩倍数：像素数 H·W·3 比 z 的数 (H/f)·(W/f)·c。"""
    lh, lw, lc = latent_shape(h, w, f, c)
    return h * w * 3 / (lh * lw * lc)


def main():
    print("\n第一步 时间嵌入：t 变成一串 sin / cos，不同的 t 一眼能分开")
    e = time_embedding(torch.tensor([1, 2, 500]), 8)
    for t, row in zip((1, 2, 500), e.tolist()):
        print(f"  t = {t:3d}：", [round(v, 3) for v in row])

    print("\n第二步 U-Net：先缩小看全局，再放大补细节；跳连把同尺寸的细节直接送过去")
    torch.manual_seed(0)
    net = TinyUNet()
    trace: list = []
    out = net(torch.randn(2, 3, 32, 32), torch.tensor([10, 900]), trace)
    for name, h in trace:
        print(f"  {name:4s}：{tuple(h.shape)}")
    print(f"  输出 {tuple(out.shape)}（和输入一样大：每个像素一个预测噪声）；参数量 {sum(p.numel() for p in net.parameters()):,}")

    print("\n第三步 LDM：先用 VAE 压小，再在 z 上做扩散")
    for f, c in ((1, 3), (4, 3), (8, 4), (16, 16)):
        lh, lw, lc = latent_shape(512, 512, f, c)
        print(f"  f = {f:2d}、c = {c:2d}：512×512×3 → {lh}×{lw}×{lc}，数少 {compression(512, 512, f, c):.0f} 倍，"
              f"自注意力的位置数 {lh * lw:,}")

    print("\n第四步 缩放：VAE 的 z 标准差不是 1，乘一个常数再交给扩散")
    g = torch.Generator().manual_seed(0)
    z = torch.randn(4, 64, 64, generator=g) / SD_SCALE  # 假装这是 VAE 出来的 z：标准差约 1/0.18215
    print(f"  z 的标准差 {float(z.std()):.3f}；乘 {SD_SCALE} 后 {float((z * SD_SCALE).std()):.3f}")


if __name__ == "__main__":
    main()
