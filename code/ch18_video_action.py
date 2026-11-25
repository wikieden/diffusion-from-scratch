"""第 18 章 PyTorch 对照：同一套方法换画布：视频扩散数 token，动作扩散算延迟。

讲义：diffusion-models/notes/lessons/18-video-action.md
运行：uv run python ch18_video_action.py
视频的压缩倍数按 Wan 2.1 VAE（时间 4 倍、空间 8 倍，GR00T 2 第 2 章）；动作的步数按 Diffusion Policy（训练 100 步、DDIM 10 步）和 π0（flow matching 10 步、一段 50 步）。
"""

import torch

from ch16_dit_sd3 import patchify


def latent_frames(frames: int, k: int = 4) -> int:
    """因果视频 VAE：第 1 帧单独编，之后每 k 帧压成 1 帧：T 帧 → 1 + (T − 1)/k 帧。"""
    return 1 + (frames - 1) // k


def video_tokens(frames: int, h: int, w: int, f: int = 8, k: int = 4, p: int = 2) -> int:
    """视频 → latent 帧 × (H/f/p) × (W/f/p) 个 token（时间方向不再切）。"""
    return latent_frames(frames, k) * (h // f // p) * (w // f // p)


def image_tokens(h: int, w: int, f: int = 8, p: int = 2) -> int:
    """同样的压缩下，一张图的 token 数。"""
    return (h // f // p) * (w // f // p)


def action_numbers(horizon: int, dim: int) -> int:
    """一段动作 = horizon 步 × 每步 dim 个数，整段当成一个点去噪。"""
    return horizon * dim


def denoise_calls(steps: int, execute: int, seconds: float, hz: float) -> int:
    """滚动执行：每生成一段（steps 次网络调用）只执行前 execute 步。seconds 秒内总共调几次网络。"""
    actions_needed = int(seconds * hz)
    chunks = -(-actions_needed // execute)  # 向上取整
    return chunks * steps


def main():
    print("\n第一步 视频 = 多了一根时间轴的图：先压时间、再压空间、再切 patch")
    for frames in (1, 33, 81, 93):
        print(f"  {frames:3d} 帧 → {latent_frames(frames):2d} 个 latent 帧")
    for frames, h, w in ((1, 480, 832), (81, 480, 832)):
        print(f"  {frames:2d} 帧 {h}×{w}：{video_tokens(frames, h, w):,} 个 token")
    print(f"  同样大小一张图 {image_tokens(480, 832):,} 个 token；81 帧是它的 {video_tokens(81, 480, 832) // image_tokens(480, 832)} 倍")

    print("\n第二步 用代码切一次：latent (C=16, T=21, 60, 104) 按 2×2 切 patch")
    z = torch.zeros(1, 16, 21, 60, 104)
    per_frame = patchify(z[:, :, 0], 2)
    print(f"  每帧 {per_frame.shape[1]} 个 token，21 帧共 {per_frame.shape[1] * 21:,} 个，每个 token {per_frame.shape[2]} 个数")

    print("\n第三步 动作也是一个点：一段动作的数比一张图少得多")
    for name, hz_, d in (("Diffusion Policy（16 步 × 7 维）", 16, 7), ("π0（50 步 × 7 维，单臂举例）", 50, 7)):
        print(f"  {name}：{action_numbers(hz_, d)} 个数")
    print(f"  对比：64×64×4 的图像 latent 有 {64 * 64 * 4:,} 个数")

    print("\n第四步 去噪步数直接变成延迟：10 秒、10 Hz 的任务，网络要调多少次")
    for name, steps, ex in (("DDPM 100 步、每段执行 8 步", 100, 8),
                            ("DDIM 10 步、每段执行 8 步", 10, 8),
                            ("flow 10 步、每段执行 50 步", 10, 50)):
        print(f"  {name}：{denoise_calls(steps, ex, 10, 10):4d} 次")


if __name__ == "__main__":
    main()
