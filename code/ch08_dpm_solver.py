"""第 8 章 PyTorch 对照：DPM-Solver：换成 λ（半个 log SNR）当时间，用二阶公式少走几步；DPM-Solver++(2M) 换成猜原图、复用上一步。

讲义：diffusion-models/notes/lessons/08-dpm-solver.md
运行：uv run python ch08_dpm_solver.py
数据取一维高斯 N(M, S²)，这时最好的去噪网络有精确公式，概率流 ODE 的终点也有精确答案，误差能算准。
"""

import math

import torch

M, S = 1.5, 0.5  # 数据 = 一维高斯 N(1.5, 0.5²)（编的）
T = 1000
ALPHA_BARS = torch.cumprod(1 - torch.linspace(1e-4, 0.02, T, dtype=torch.float64), 0)


def ab_of(t: float) -> float:
    """ᾱ 在任意（可以带小数的）t 上：对 log ᾱ 线性插值。t 从 1 数。"""
    t = min(max(t, 1.0), float(T))
    lo = int(math.floor(t))
    hi = min(lo + 1, T)
    w = t - lo
    la, lb = math.log(float(ALPHA_BARS[lo - 1])), math.log(float(ALPHA_BARS[hi - 1]))
    return math.exp((1 - w) * la + w * lb)


def lam(ab: float) -> float:
    """λ = log(α/σ) = ½ log SNR，α = √ᾱ，σ = √(1−ᾱ)。"""
    return 0.5 * math.log(ab / (1 - ab))


def ab_from_lam(l: float) -> float:
    """λ 反过来求 ᾱ：ᾱ = e^{2λ}/(1 + e^{2λ})。"""
    return 1 / (1 + math.exp(-2 * l))


def eps_star(x: torch.Tensor, ab: float) -> torch.Tensor:
    """数据是 N(M, S²) 时最好的 ε 预测：E[ε | x_t] = √(1−ᾱ)·(x − √ᾱ·M)/(ᾱS² + 1 − ᾱ)。"""
    return math.sqrt(1 - ab) * (x - math.sqrt(ab) * M) / (ab * S**2 + 1 - ab)


def exact_endpoint(x_T: torch.Tensor, ab_T: float, ab_0: float) -> torch.Tensor:
    """概率流 ODE 的精确终点：高斯情况下"标准化后的位置"一路不变。"""
    z = (x_T - math.sqrt(ab_T) * M) / math.sqrt(ab_T * S**2 + 1 - ab_T)
    return math.sqrt(ab_0) * M + z * math.sqrt(ab_0 * S**2 + 1 - ab_0)


def ddim_update(x, ab_s: float, ab_t: float, eps_fn=eps_star):
    """一阶（= DDIM，η = 0）：x_t = (α_t/α_s)·x_s − σ_t·(e^h − 1)·ε(x_s)，h = λ_t − λ_s。"""
    a_s, a_t, s_t = math.sqrt(ab_s), math.sqrt(ab_t), math.sqrt(1 - ab_t)
    h = lam(ab_t) - lam(ab_s)
    return a_t / a_s * x - s_t * math.expm1(h) * eps_fn(x, ab_s)


def dpm2_update(x, ab_s: float, ab_t: float, eps_fn=eps_star):
    """二阶（DPM-Solver-2，r = ½）：先走半步到 λ 的中点看一眼 ε，再用中点的 ε 走整步。"""
    l_s, l_t = lam(ab_s), lam(ab_t)
    h = l_t - l_s
    ab_m = ab_from_lam(l_s + h / 2)
    a_s, a_m, s_m = math.sqrt(ab_s), math.sqrt(ab_m), math.sqrt(1 - ab_m)
    u = a_m / a_s * x - s_m * math.expm1(h / 2) * eps_fn(x, ab_s)
    a_t, s_t = math.sqrt(ab_t), math.sqrt(1 - ab_t)
    return a_t / a_s * x - s_t * math.expm1(h) * eps_fn(u, ab_m)


def x0_star(x: torch.Tensor, ab: float) -> torch.Tensor:
    """同一个最好的网络，换成"猜原图"的说法：x̂0 = (x − √(1−ᾱ)·ε)/√ᾱ。"""
    return (x - math.sqrt(1 - ab) * eps_star(x, ab)) / math.sqrt(ab)


def dpmpp_2m(x_T, n_steps: int, t_end: int = 1):
    """DPM-Solver++(2M)：猜原图 x̂0 的说法 + 多步法，每步只调 1 次网络，用上一步的 x̂0 补出二阶。

    一阶：x_t = (σ_t/σ_s)·x_s − α_t·(e^{−h} − 1)·D；二阶把 D 换成 (1 + 1/(2r))·D_s − 1/(2r)·D_prev，r = h_prev/h。
    """
    l0, l1 = lam(ab_of(T)), lam(ab_of(t_end))
    abs_ = [ab_from_lam(l0 + i * (l1 - l0) / n_steps) for i in range(n_steps + 1)]
    x, d_prev, h_prev = x_T.clone(), None, None
    for a, b in zip(abs_[:-1], abs_[1:]):
        h = lam(b) - lam(a)
        d = x0_star(x, a)
        use = d if d_prev is None else (1 + 1 / (2 * h_prev / h)) * d - 1 / (2 * h_prev / h) * d_prev
        x = math.sqrt(1 - b) / math.sqrt(1 - a) * x - math.sqrt(b) * math.expm1(-h) * use
        d_prev, h_prev = d, h
    return x


def euler_update(x, ab_s: float, ab_t: float, eps_fn=eps_star):
    """对照：在 ᾱ 上直接用欧拉法走概率流 ODE（不利用"线性部分能精确算"）。

    ODE：dx/dᾱ = x/(2ᾱ) − ε/(2ᾱ√(1−ᾱ))，从 ᾱ_s 走到 ᾱ_t 一步。
    """
    d = x / (2 * ab_s) - eps_fn(x, ab_s) / (2 * ab_s * math.sqrt(1 - ab_s))
    return x + (ab_t - ab_s) * d


def solve(x_T, n_steps: int, method: str, spacing: str = "lambda", t_end: int = 1):
    """从 t = T 走到 t = t_end。spacing = "t" 时步数在 t 上均匀，"lambda" 时在 λ 上均匀。"""
    if spacing == "t":
        ts = [T - i * (T - t_end) / n_steps for i in range(n_steps + 1)]
        abs_ = [ab_of(t) for t in ts]
    else:
        l0, l1 = lam(ab_of(T)), lam(ab_of(t_end))
        abs_ = [ab_from_lam(l0 + i * (l1 - l0) / n_steps) for i in range(n_steps + 1)]
    upd = {"ddim": ddim_update, "dpm2": dpm2_update, "euler": euler_update}[method]
    x = x_T.clone()
    for a, b in zip(abs_[:-1], abs_[1:]):
        x = upd(x, a, b)
    return x


def error_vs_nfe(budgets=(10, 20, 50), spacing: str = "lambda"):
    """同样的网络调用次数（NFE）下，四种走法离精确终点多远（最大误差）。DPM-Solver-2 每步调 2 次网络。"""
    x_T = torch.linspace(-3, 3, 13, dtype=torch.float64)
    ref = exact_endpoint(x_T, ab_of(T), ab_of(1))
    rows = []
    for nfe in budgets:
        e = {m: float((solve(x_T, nfe // k, m, spacing) - ref).abs().max())
             for m, k in (("euler", 1), ("ddim", 1), ("dpm2", 2))}
        e["pp2m"] = float((dpmpp_2m(x_T, nfe) - ref).abs().max())
        rows.append((nfe, e["euler"], e["ddim"], e["dpm2"], e["pp2m"]))
    return rows


def main():
    print("\n第一步 换一个时间轴：λ = log(α/σ) = ½ log SNR")
    for t in (1, 250, 500, 1000):
        a = ab_of(t)
        print(f"  t = {t:4d}：ᾱ = {a:.6f}，λ = {lam(a):6.3f}")

    print("\n第二步 数据是 N(1.5, 0.5²) 时有精确答案：一个点从 x_T = 1 出发")
    x_T = torch.tensor([1.0], dtype=torch.float64)
    print(f"  精确终点 x_1 = {float(exact_endpoint(x_T, ab_of(T), ab_of(1))):.4f}")
    for n in (1, 2, 5):
        print(f"  {n} 步：DDIM {float(solve(x_T, n, 'ddim')):.4f}，DPM-Solver-2 {float(solve(x_T, n, 'dpm2')):.4f}，"
              f"DPM-Solver++(2M) {float(dpmpp_2m(x_T, n)):.4f}")

    print("\n第三步 同样的网络调用次数（NFE），谁离精确终点更近（λ 均匀分步）")
    print("   NFE   欧拉(ᾱ)    DDIM     DPM-Solver-2  DPM-Solver++(2M)")
    for nfe, e1, e2, e3, e4 in error_vs_nfe():
        print(f"  {nfe:4d}  {e1:.2e}  {e2:.2e}  {e3:.2e}      {e4:.2e}")

    print("\n第四步 步子怎么分也有讲究：DDIM 20 步，在 t 上均匀 vs 在 λ 上均匀")
    x_T = torch.linspace(-3, 3, 13, dtype=torch.float64)
    ref = exact_endpoint(x_T, ab_of(T), ab_of(1))
    for sp in ("t", "lambda"):
        print(f"  {sp:>6} 均匀：最大误差 {float((solve(x_T, 20, 'ddim', sp) - ref).abs().max()):.2e}")


if __name__ == "__main__":
    main()
