"""第 13 章 PyTorch 对照：Rectified Flow：路径为什么会弯、reflow 把它拉直、和扩散的换算。

讲义：diffusion-models/notes/lessons/13-rectified-flow.md
运行：uv run python ch13_rectified_flow.py
1-rectified flow 就是第 12 章训练的模型；2-rectified flow 用它生成的 (噪声, 终点) 对再训一遍。
"""

import functools

import torch

from ch12_flow_matching import euler_sample, interpolate, train_flow, trained_flow
from ch04_ddpm_training import spiral_distance

N_PAIRS = 20000  # reflow 用的配对数


@torch.no_grad()
def straightness(model, n: int = 2000, n_steps: int = 100, seed: int = 1) -> float:
    """弯曲程度 S = E ∫ ‖(x_1 − x_0) − v(x_t, t)‖² dt：路径是直线时为 0（Rectified Flow 式 9 的写法）。"""
    x_end, path = euler_sample(model, n_steps, n=n, seed=seed, keep_path=True)
    x_start = path[0]
    total = 0.0
    for i, x in enumerate(path[:-1]):
        v = model(x, torch.full((n,), i / n_steps))
        total += float(((x_end - x_start - v) ** 2).sum(1).mean()) / n_steps
    return total


@torch.no_grad()
def make_pairs(model, n: int = N_PAIRS, n_steps: int = 100, seed: int = 7):
    """reflow 的数据：抽噪声 x0，用当前模型走 100 步得到终点 x1，(x0, x1) 就是一对。"""
    x0 = torch.randn(n, 2, generator=torch.Generator().manual_seed(seed))
    return x0, euler_sample(model, n_steps, x0=x0)


@functools.cache
def reflowed():
    """2-rectified flow：用 1-rectified 的配对再训练一遍。"""
    return train_flow(pairs=make_pairs(trained_flow()), seed=1)[0]


def eps_v_from_flow(x_t: torch.Tensor, v: torch.Tensor, t: float):
    """直线路径 x_t = (1 − t)·噪声 + t·数据 下，从速度 v 换出"猜噪声"和"猜数据"：

    噪声 = x_t − t·v，数据 = x_t + (1 − t)·v。
    """
    return x_t - t * v, x_t + (1 - t) * v


def crossing_example():
    """两对 (噪声, 数据) 的直线在中间相交：交点处网络只能给一个速度，只好取平均，路径就弯了。"""
    a0, a1 = torch.tensor([-1.0, 0.0]), torch.tensor([1.0, 1.0])
    b0, b1 = torch.tensor([-1.0, 1.0]), torch.tensor([1.0, 0.0])
    t = 0.5
    return interpolate(a0, a1, t), interpolate(b0, b1, t), (a1 - a0), (b1 - b0)


def main():
    print("\n第一步 两条直线在 t = 0.5 相交：同一个点，两个不同的速度")
    pa, pb, va, vb = crossing_example()
    print("  A 线在 t = 0.5：", pa.tolist(), "速度", va.tolist())
    print("  B 线在 t = 0.5：", pb.tolist(), "速度", vb.tolist())
    print("  网络在这一点只能给一个速度：平均", ((va + vb) / 2).tolist(), "→ 两条线都被掰弯")

    flow1 = trained_flow()
    print("\n第二步 1-rectified flow（第 12 章的模型）的弯曲程度")
    s1 = straightness(flow1)
    print(f"  S = {s1:.4f}")

    print("\n第三步 reflow：用它生成的 (噪声, 终点) 对再训一遍")
    flow2 = reflowed()
    s2 = straightness(flow2)
    print(f"  2-rectified flow：S = {s2:.4f}（原来 {s1:.4f}）")

    print("\n第四步 拉直以后，步数少也能走对")
    print("   步数   1-rectified   2-rectified")
    for n in (100, 5, 2, 1):
        d1 = spiral_distance(euler_sample(flow1, n))
        d2 = spiral_distance(euler_sample(flow2, n))
        print(f"  {n:4d}     {d1:.3f}        {d2:.3f}")

    print("\n第五步 flow 和扩散是同一族：速度 v 能换成'猜噪声'和'猜数据'")
    x_t, v, t = torch.tensor([0.5, -0.2]), torch.tensor([1.0, 0.4]), 0.25
    e, d = eps_v_from_flow(x_t, v, t)
    print(f"  x_t = {[round(u, 3) for u in x_t.tolist()]}，v = {[round(u, 3) for u in v.tolist()]}，t = {t}：猜噪声 {[round(u, 3) for u in e.tolist()]}，"
          f"猜数据 {[round(u, 3) for u in d.tolist()]}")
    print("  核对：(1 − t)·噪声 + t·数据 =", [round(u, 3) for u in interpolate(e, d, t).tolist()])


if __name__ == "__main__":
    main()
