"""第 12 章 PyTorch 对照：Flow Matching：噪声和数据连直线，网络学速度 v = x1 − x0。

讲义：diffusion-models/notes/lessons/12-flow-matching.md
运行：uv run python ch12_flow_matching.py
约定和 Lipman / Rectified Flow 一致：t = 0 是噪声 x0，t = 1 是数据 x1（SD3 反过来，第 16 章再说）。
"""

import functools

import torch

from ch04_ddpm_training import EpsMLP, make_spiral, spiral_distance

X0_EX = torch.tensor([0.2, -1.0])  # 第一步的例子：一个噪声点（编的）
X1_EX = torch.tensor([1.0, 0.5])  # 一个数据点（编的）


def interpolate(x0: torch.Tensor, x1: torch.Tensor, t: float | torch.Tensor) -> torch.Tensor:
    """直线路径：x_t = (1 − t)·x0 + t·x1。"""
    return (1 - t) * x0 + t * x1


class VelocityMLP(EpsMLP):
    """和第 4 章同一个小 MLP，只是时间 t ∈ [0, 1] 先乘 1000 再做 sin / cos，输出当成速度 v。"""

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return super().forward(x, t * 1000)


def train_flow(steps: int = 4000, batch: int = 1024, seed: int = 0, pairs=None, log_every: int = 0):
    """Flow Matching 训练：抽噪声 x0、数据 x1、t ~ U(0, 1)，让 v_θ(x_t, t) 去猜 x1 − x0。

    pairs = (噪声, 数据) 时用配好的对（第 13 章 reflow），否则每次随便配。返回 (模型, loss 记录)。
    """
    threads = torch.get_num_threads()
    torch.set_num_threads(min(4, threads))
    torch.manual_seed(seed)
    data = make_spiral(20000, seed=seed) if pairs is None else None
    model = VelocityMLP()
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    history, running = [], []
    for step in range(1, steps + 1):
        if pairs is None:
            x1 = data[torch.randint(len(data), (batch,))]
            x0 = torch.randn_like(x1)                                  # 噪声和数据随便配
        else:
            idx = torch.randint(len(pairs[0]), (batch,))
            x0, x1 = pairs[0][idx], pairs[1][idx]                      # reflow：用配好的对
        t = torch.rand(batch)
        xt = interpolate(x0, x1, t[:, None])
        loss = ((model(xt, t) - (x1 - x0)) ** 2).sum(1).mean()       # ‖v_θ − (x1 − x0)‖²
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
def trained_flow():
    """训练好的 flow 模型（默认设置），同一次运行只训练一次；第 13 章拿来做 reflow。"""
    return train_flow()[0]


@torch.no_grad()
def euler_sample(model, n_steps: int, n: int = 2000, seed: int = 0, x0=None, keep_path: bool = False):
    """从噪声 x0 出发，沿 dx/dt = v_θ(x, t) 用欧拉法走 n_steps 步到 t = 1。"""
    x = torch.randn(n, 2, generator=torch.Generator().manual_seed(seed)) if x0 is None else x0.clone()
    path = [x.clone()]
    for i in range(n_steps):
        t = torch.full((len(x),), i / n_steps)
        x = x + model(x, t) / n_steps
        if keep_path:
            path.append(x.clone())
    return (x, path) if keep_path else x


def main():
    print("\n第一步 连一条直线：x_t = (1 − t)·x0 + t·x1，速度处处是 x1 − x0")
    for t in (0.0, 0.3, 1.0):
        print(f"  t = {t}：x_t =", [round(v, 3) for v in interpolate(X0_EX, X1_EX, t).tolist()])
    print("  速度 v = x1 − x0 =", [round(v, 3) for v in (X1_EX - X0_EX).tolist()])

    print("\n第二步 训练：网络看 (x_t, t)，猜 x1 − x0")
    model, hist = train_flow(log_every=500)
    for step, loss in hist:
        print(f"  第 {step - 499:4d}–{step:4d} 步平均 loss = {loss:.3f}")

    print("\n第三步 生成：从噪声出发，按网络给的速度走（欧拉法）")
    for n in (100, 20, 5, 1):
        print(f"  {n:3d} 步：离螺旋 {spiral_distance(euler_sample(model, n)):.3f}")

    print("\n第四步 loss 降不到 0：同一个 x_t 可能来自很多对 (x0, x1)，网络只能猜它们的平均")
    x_t = torch.zeros(1, 2)
    t = 0.5
    g = torch.Generator().manual_seed(3)
    data = make_spiral(200000, seed=3)
    x0 = torch.randn(200000, 2, generator=g)
    near = (interpolate(x0, data, t) - x_t).norm(dim=1) < 0.05
    v = (data - x0)[near]
    with torch.no_grad():
        pred = model(x_t, torch.tensor([t]))[0]
    print(f"  经过 (0, 0)、t = 0.5 的直线有 {int(near.sum())} 条，速度各不相同：标准差 {[round(u, 3) for u in v.std(0).tolist()]}")
    print("  它们的平均速度", [round(u, 3) for u in v.mean(0).tolist()], "；网络猜的", [round(u, 3) for u in pred.tolist()])


if __name__ == "__main__":
    main()
