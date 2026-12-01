# 从零读懂扩散模型

**在线阅读：<https://wikieden.github.io/diffusion-from-scratch/>** · [讲义目录](https://wikieden.github.io/diffusion-from-scratch/lessons/index.html) · [全部动画](https://wikieden.github.io/diffusion-from-scratch/animations/index.html) · [复习卡片](https://wikieden.github.io/diffusion-from-scratch/review.html) · [全部讲义书](https://wikieden.github.io/ai-books/)

> 18 章 · 18 个动画（GIF + 可交互页面）· 36 张静态图 · 38 张复习卡片 · 覆盖 DDPM、DDIM、DPM-Solver、Score SDE、EDM、Flow Matching、Rectified Flow、CFG、LDM、DiT / SD3、蒸馏与一致性模型，最后落到视频和机器人动作

## 这本书讲什么

从"墨水滴进水里再倒放"这个直觉讲起：加噪不用学，去噪要学。先用 DDPM 把"加噪 → 学去噪 → 采样"走通，再看同一件事的三种说法（离散的马尔可夫链 / 连续的 SDE / 确定的 ODE 与 flow），然后看工程上怎么让它又快（DDIM、DPM-Solver、EDM、reflow、蒸馏）、又听话（引导）、又能生成大图（U-Net、潜空间、DiT），最后换到视频和机器人动作上。

- **适合谁**：会一点 Python 和概率（知道均值、方差、正态分布）；用到的 VAE、ELBO、score、SDE 都在用到的那一章现场补。
- **读完能做什么**：读懂 DDPM / DDIM / Score SDE / EDM / Flow Matching / SD3 这几篇原文的方法节；看懂 diffusers、LeRobot Diffusion Policy、π0 里采样器和训练循环的代码；知道换一个采样器、改一个噪声表、调一个 guidance scale 会发生什么。
- **怎么读**：按章顺序读。每章先看讲解和动画，再自己做练习，最后用复习卡片隔几天考自己。

## 讲解的特点

- **一次一小步**：每个概念按"白话类比 → 公式（每个符号说清楚怎么读）→ 小数字亲手算一遍"讲。
- **关键机制都有图和动画**：每章 2 张静态图（流程图、曲线、对比柱状图），每章一个可交互动画；采样类动画用"理想去噪器"现场算，不用下载模型。
- **对照原文**：讲到论文的地方标本地文本行号（如 DDPM 式 (4) L114–L118），引用原句；场景代码取自本地的 LeRobot Diffusion Policy / π0 源码（标行号），diffusers 的写法注明"没在本机跑过"。
- **玩具能跑、数字能验**：2D 螺旋上真的训练一个小网络（CPU 约 10 秒）做 DDPM、DDIM、Flow Matching、reflow；需要精确答案的地方（DPM-Solver、EDM、一致性模型、引导）用高斯数据，误差能算准。
- **保留真实的学习过程**：练习与作答记录里是学习时的原话、对错和点评。
- **术语不设门槛**：缩写第一次出现就给英文全称并逐词解释，全书缩写见 [缩写与术语表](https://wikieden.github.io/diffusion-from-scratch/lessons/appendix-glossary.html)。
- **每章都有代码对照**：`solutions/chapter-code/` 一章一个 PyTorch 模块、配测试（47 个）和 notebook；只算讲过的例子，不提前给练习答案。
- **每章收尾有口诀**：全部口诀汇总在本页末尾。

## 示例动画

| | | |
|---|---|---|
| ![](https://wikieden.github.io/diffusion-from-scratch/animations/01-ink-in-water.gif) | ![](https://wikieden.github.io/diffusion-from-scratch/animations/05-ddpm-sampling.gif) | ![](https://wikieden.github.io/diffusion-from-scratch/animations/07-ddim.gif) |
| **第 1 章 墨水倒放**：螺旋散成雪花，再倒放回来 · [讲义](https://wikieden.github.io/diffusion-from-scratch/lessons/01-ink-in-water.html) · [▶ 交互](https://wikieden.github.io/diffusion-from-scratch/animations/01-ink-in-water.html) | **第 5 章 DDPM 采样**：x_t 和网络猜的 x̂₀，轮廓先出 · [讲义](https://wikieden.github.io/diffusion-from-scratch/lessons/05-ddpm-sampling.html) · [▶ 交互](https://wikieden.github.io/diffusion-from-scratch/animations/05-ddpm-sampling.html) | **第 7 章 DDIM**：只停大站，η 从 1 拧到 0 · [讲义](https://wikieden.github.io/diffusion-from-scratch/lessons/07-ddim.html) · [▶ 交互](https://wikieden.github.io/diffusion-from-scratch/animations/07-ddim.html) |
| ![](https://wikieden.github.io/diffusion-from-scratch/animations/10-sde.gif) | ![](https://wikieden.github.io/diffusion-from-scratch/animations/13-rectified-flow.gif) | ![](https://wikieden.github.io/diffusion-from-scratch/animations/14-guidance.gif) |
| **第 10 章 SDE 与 ODE**：同一批起点两种走法 · [讲义](https://wikieden.github.io/diffusion-from-scratch/lessons/10-sde.html) · [▶ 交互](https://wikieden.github.io/diffusion-from-scratch/animations/10-sde.html) | **第 13 章 reflow**：弯路拉直，一步走到 · [讲义](https://wikieden.github.io/diffusion-from-scratch/lessons/13-rectified-flow.html) · [▶ 交互](https://wikieden.github.io/diffusion-from-scratch/animations/13-rectified-flow.html) | **第 14 章 引导**：w 越大越像、越挤 · [讲义](https://wikieden.github.io/diffusion-from-scratch/lessons/14-guidance.html) · [▶ 交互](https://wikieden.github.io/diffusion-from-scratch/animations/14-guidance.html) |

## 目录

| 章 | 主题 | 一句话精要 | 动画 | 卡片 | 状态 |
|---|---|---|---|---|---|
| [01](https://wikieden.github.io/diffusion-from-scratch/lessons/01-ink-in-water.html) | 墨水滴进水里，再倒放 | 加噪不用学、去噪要学；拆成 1000 小步 | [GIF](https://wikieden.github.io/diffusion-from-scratch/animations/01-ink-in-water.gif) · [▶](https://wikieden.github.io/diffusion-from-scratch/animations/01-ink-in-water.html) | D05–D06 | ✅ 已讲，练习已答 |
| [02](https://wikieden.github.io/diffusion-from-scratch/lessons/02-vae.html) | VAE | 压成一团雾；loss = 重建 + KL；重参数化；扩散 = 编码器固定成加噪的多层 VAE | [GIF](https://wikieden.github.io/diffusion-from-scratch/animations/02-vae.gif) · [▶](https://wikieden.github.io/diffusion-from-scratch/animations/02-vae.html) | D02–D04 | 🟡 正文完成，练习待作答 |
| [03](https://wikieden.github.io/diffusion-from-scratch/lessons/03-forward.html) | 前向加噪 | 一小步先缩再加；ᾱ 连乘；闭式一步跳到第 t 步 | [GIF](https://wikieden.github.io/diffusion-from-scratch/animations/03-forward.gif) · [▶](https://wikieden.github.io/diffusion-from-scratch/animations/03-forward.html) | D07–D08 | ✅ 正文完成，练习待作答 |
| [04](https://wikieden.github.io/diffusion-from-scratch/lessons/04-ddpm-training.html) | DDPM 怎么训练 | 后验均值；猜噪声 ε；L_simple 与 Algorithm 1 | [GIF](https://wikieden.github.io/diffusion-from-scratch/animations/04-ddpm-training.gif) · [▶](https://wikieden.github.io/diffusion-from-scratch/animations/04-ddpm-training.html) | D09–D10 | ✅ 正文完成，练习待作答 |
| [05](https://wikieden.github.io/diffusion-from-scratch/lessons/05-ddpm-sampling.html) | DDPM 怎么采样 | Algorithm 2；为什么每步再抖一下；中途猜原图 x̂₀ | [GIF](https://wikieden.github.io/diffusion-from-scratch/animations/05-ddpm-sampling.gif) · [▶](https://wikieden.github.io/diffusion-from-scratch/animations/05-ddpm-sampling.html) | D11–D13 | ✅ 正文完成，练习待作答 |
| [06](https://wikieden.github.io/diffusion-from-scratch/lessons/06-noise-schedule.html) | 噪声表 | 线性表 vs 余弦表；SNR；线性表后段在看雾 | [GIF](https://wikieden.github.io/diffusion-from-scratch/animations/06-noise-schedule.gif) · [▶](https://wikieden.github.io/diffusion-from-scratch/animations/06-noise-schedule.html) | D14–D15 | ✅ 正文完成，练习待作答 |
| [07](https://wikieden.github.io/diffusion-from-scratch/lessons/07-ddim.html) | DDIM | 不重训，换采样公式；η 旋钮；跳步与确定性 | [GIF](https://wikieden.github.io/diffusion-from-scratch/animations/07-ddim.gif) · [▶](https://wikieden.github.io/diffusion-from-scratch/animations/07-ddim.html) | D16–D17 | ✅ 正文完成，练习待作答 |
| [08](https://wikieden.github.io/diffusion-from-scratch/lessons/08-dpm-solver.html) | DPM-Solver | λ = ½ log SNR；精确算线性部分；二阶与多步法 | [GIF](https://wikieden.github.io/diffusion-from-scratch/animations/08-dpm-solver.gif) · [▶](https://wikieden.github.io/diffusion-from-scratch/animations/08-dpm-solver.html) | D18–D19 | ✅ 正文完成，练习待作答 |
| [09](https://wikieden.github.io/diffusion-from-scratch/lessons/09-score-langevin.html) | score 与 Langevin | score = 往密度高处的箭头；猜噪声就是估 score；退火 Langevin | [GIF](https://wikieden.github.io/diffusion-from-scratch/animations/09-score-langevin.gif) · [▶](https://wikieden.github.io/diffusion-from-scratch/animations/09-score-langevin.html) | D20–D21 | ✅ 正文完成，练习待作答 |
| [10](https://wikieden.github.io/diffusion-from-scratch/lessons/10-sde.html) | SDE 与概率流 ODE | VP / VE SDE；反向 SDE；概率流 ODE | [GIF](https://wikieden.github.io/diffusion-from-scratch/animations/10-sde.gif) · [▶](https://wikieden.github.io/diffusion-from-scratch/animations/10-sde.html) | D22–D23 | ✅ 正文完成，练习待作答 |
| [11](https://wikieden.github.io/diffusion-from-scratch/lessons/11-edm.html) | EDM | σ 当时间；ρ = 7 步长；Heun；预处理 | [GIF](https://wikieden.github.io/diffusion-from-scratch/animations/11-edm.gif) · [▶](https://wikieden.github.io/diffusion-from-scratch/animations/11-edm.html) | D24–D25 | ✅ 正文完成，练习待作答 |
| [12](https://wikieden.github.io/diffusion-from-scratch/lessons/12-flow-matching.html) | Flow Matching | 噪声数据连直线，学速度；loss 的底 | [GIF](https://wikieden.github.io/diffusion-from-scratch/animations/12-flow-matching.gif) · [▶](https://wikieden.github.io/diffusion-from-scratch/animations/12-flow-matching.html) | D26–D27 | ✅ 正文完成，练习待作答 |
| [13](https://wikieden.github.io/diffusion-from-scratch/lessons/13-rectified-flow.html) | Rectified Flow 与 reflow | 路为什么弯；reflow 拉直；速度、噪声、原图互换 | [GIF](https://wikieden.github.io/diffusion-from-scratch/animations/13-rectified-flow.gif) · [▶](https://wikieden.github.io/diffusion-from-scratch/animations/13-rectified-flow.html) | D28–D29 | ✅ 正文完成，练习待作答 |
| [14](https://wikieden.github.io/diffusion-from-scratch/lessons/14-guidance.html) | 引导 | 条件生成；分类器引导；CFG 与 w 的权衡 | [GIF](https://wikieden.github.io/diffusion-from-scratch/animations/14-guidance.gif) · [▶](https://wikieden.github.io/diffusion-from-scratch/animations/14-guidance.html) | D30–D31 | ✅ 正文完成，练习待作答 |
| [15](https://wikieden.github.io/diffusion-from-scratch/lessons/15-unet-ldm.html) | U-Net 与潜空间扩散 | 时间嵌入；U-Net；潜空间扩散与交叉注意力 | [GIF](https://wikieden.github.io/diffusion-from-scratch/animations/15-unet-ldm.gif) · [▶](https://wikieden.github.io/diffusion-from-scratch/animations/15-unet-ldm.html) | D32–D33 | ✅ 正文完成，练习待作答 |
| [16](https://wikieden.github.io/diffusion-from-scratch/lessons/16-dit-sd3.html) | DiT 与 SD3 | patchify；adaLN-Zero；logit-normal 抽 t；分辨率平移 | [GIF](https://wikieden.github.io/diffusion-from-scratch/animations/16-dit-sd3.gif) · [▶](https://wikieden.github.io/diffusion-from-scratch/animations/16-dit-sd3.html) | D34–D35 | ✅ 正文完成，练习待作答 |
| [17](https://wikieden.github.io/diffusion-from-scratch/lessons/17-few-step.html) | 少步生成 | 渐进蒸馏；一致性模型 | [GIF](https://wikieden.github.io/diffusion-from-scratch/animations/17-few-step.gif) · [▶](https://wikieden.github.io/diffusion-from-scratch/animations/17-few-step.html) | D36–D37 | ✅ 正文完成，练习待作答 |
| [18](https://wikieden.github.io/diffusion-from-scratch/lessons/18-video-action.html) | 换画布 | 视频 token；动作扩散；步数就是延迟 | [GIF](https://wikieden.github.io/diffusion-from-scratch/animations/18-video-action.gif) · [▶](https://wikieden.github.io/diffusion-from-scratch/animations/18-video-action.html) | D38 | ✅ 正文完成，练习待作答 |
| [附录](https://wikieden.github.io/diffusion-from-scratch/lessons/appendix-diffusion-vs-policy.html) | Diffusion Model vs Diffusion Policy | 同一套方法，图片换成动作、多了观测条件、10 步要快 | — | D01 | ✅ |

## 联系与合作

欢迎来信：<wikieden@gmail.com>。可以合作的方向：

- 讲义勘误与建议
- 课程 / 企业内训
- 内容合作与转载授权
- 赞助本系列持续更新

赞助请发邮件联系。

---

本仓库由私有学习仓库里的脚本 `tools/publish-transformer/build.py` 自动生成，内容摘自讲义目录，不要直接修改这里的文件。
