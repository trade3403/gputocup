# GPUtoCPU — CPU 分布式 AI 研发项目

> **研发接续入口 / Project handoff** · 状态快照：2026-11-29  
> 此 README 是跨会话接续研发的入口，不是实时状态仪表盘。每次恢复任务时先查询下方 CI 的最新结果和对应分支源码；不要把历史快照当成当前状态。

## 1. 项目目标与约束

- 利用已有的 8GB / 16GB / 32GB x86 普通电脑，纯 CPU、局域网分布式计算，不购买 GPU。
- 图片、视频质量优先；1024px 图片已有约 15 分钟基准，视频可以接受长时间运行，不以牺牲画质换速度。
- 同时支持推理、低内存训练、高清生图、图生视频、AI 漫剧，以及 IM 专业编程模型。
- Python + PyTorch 用于算法验证；C++20 用于实测后确认的热点算子及运行引擎，优先复用成熟开源库。不引入 Rust 作为当前必需依赖。
- 同机多进程、独立云 VM、真实物理 LAN 三种测试环境必须明确区分。聚合内存并非直接共享内存。
- 每次比较固定模型版本、提示词、随机种子、分辨率、采样步数和计算精度；量化结果单独记录。记录原图、视频、训练损失、峰值 RSS、耗时、错误日志和数值差异。
- CI 仅用于有界的研发、编译与测试，不作为长期免费生产计算集群。新模型 workflow 最多 2 个并发 Job；不随意取消核心任务或重复提交运行中的任务。
- 未经验证不宣称 GPU 等效速度、生产级画质、8GB 真机适配或分布式训练成功；所有待验证结果保留为待办。
- 节点控制需认证；不得执行任意远程代码或不可信 pickle；生成的 UI 代码仅在无凭据、受限网络的隔离环境测试。

需求原文：[docs/REQUIREMENTS.md](https://github.com/trade3403/gputocup/blob/dev/cpu-cluster-mvp/docs/REQUIREMENTS.md)。

## 2. 三条独立研发线路

| 线路 | 当前重点 | 下一个可执行任务 |
|---|---|---|
| A：核心算法（P0） | SDXL 低内存、自动模型分片、跨机通信、原生 C++ 后端 | 验证 7 GiB 限制；设计双节点真实模型分片和受认证的直接传输 |
| B：图片视频（P1） | SDXL、Wan、FLUX、Z-Image、LTX 对照 | 查看原始输出；修复失败；2K/4K 分块重绘、人物一致性、图生视频 |
| C：专业 AI（P1） | Qwen Coder / DeepSeek CPU LoRA 与 IM UI | 完成 4096 token 对照；增加可执行 UI 测试和专业样本；低内存分布式训练 |

线路使用独立分支、PR 与 CI Job；账户并发额度仍共享。不要等待 B/C 完成才推进 A。

## 3. 可直接恢复的分支、PR 与 CI

下表为 **2026-11-29 本次查询的状态快照**。研发代码分布在下列分支，不应误以为 main 已包含所有实现；尚未审查合并的分支保持独立。PR 之间有依赖，合并前需核对 base/head，不要盲目全部合并。

| PR / 分支 | 功能 | CI（点击查看实时状态） | 快照状态 |
|---|---|---|---|
| [#1](https://github.com/trade3403/gputocup/pull/1) · `dev/cpu-cluster-mvp` | 基础分布式、SD1.5 | [基础](https://github.com/trade3403/gputocup/actions/runs/46229540551) · [SD1.5](https://github.com/trade3403/gputocup/actions/runs/46230211439) | 已成功 |
| [#2](https://github.com/trade3403/gputocup/pull/2) · `dev/gpt2-cpu-training` | GPT-2 DDP | [CI](https://github.com/trade3403/gputocup/actions/runs/46230573332) | 成功 |
| [#3](https://github.com/trade3403/gputocup/pull/3) · `dev/hd-manga-video` | SDXL、IP-Adapter、Wan 基线 | [CI](https://github.com/trade3403/gputocup/actions/runs/46232635239) | 三项成功；视频画质不合格 |
| [#4](https://github.com/trade3403/gputocup/pull/4) · `dev/qwen-ui-cpu` | 三模型 FP32 LoRA | [CI](https://github.com/trade3403/gputocup/actions/runs/46233648181) | 三项训练成功；512 token UI 均不完整 |
| [#5](https://github.com/trade3403/gputocup/pull/5) · `dev/wan-quality` | Wan 480p、50步、17/81帧 | [修复后 CI](https://github.com/trade3403/gputocup/actions/runs/46236786388) · [首次失败](https://github.com/trade3403/gputocup/actions/runs/46234499411) | 两项运行中 |
| [#6](https://github.com/trade3403/gputocup/pull/6) · `dev/sdxl-memory` | FP32 staged weights / chunked attention | [CI](https://github.com/trade3403/gputocup/actions/runs/46235175226) | 三组及数值比较成功 |
| [#7](https://github.com/trade3403/gputocup/pull/7) · `dev/im-ui-long-output` | 4096 token 对照 | [CI](https://github.com/trade3403/gputocup/actions/runs/46235439309) | Qwen 两组成功；DeepSeek 运行中 |
| [#8](https://github.com/trade3403/gputocup/pull/8) · `dev/upstream-cpu-benchmark` | stable-diffusion.cpp、Distributed Llama | [CI](https://github.com/trade3403/gputocup/actions/runs/46235844684) | Llama 成功；C++ SDXL 生图中 |
| [#9](https://github.com/trade3403/gputocup/pull/9) · `dev/cross-runner-smoke` | 两台独立 VM 张量交换 | [CI](https://github.com/trade3403/gputocup/actions/runs/46236507043) | 两项成功 |
| [#10](https://github.com/trade3403/gputocup/pull/10) · `dev/sdxl-8gb-validation` | 7 GiB 硬上限、禁用 swap | [修复后 CI](https://github.com/trade3403/gputocup/actions/runs/46237257054) · [首次失败](https://github.com/trade3403/gputocup/actions/runs/46236836992) | 运行中 |
| [#11](https://github.com/trade3403/gputocup/pull/11) · `dev/new-media-models` | FLUX.2 Klein 4B、Z-Image Turbo、LTX-Video 2B | [CI](https://github.com/trade3403/gputocup/actions/runs/46237774372) | FLUX/Z-Image 编译中，LTX 排队 |

辅助分支 `dev/deepseek-cpu` 曾创建但尚未独立开发；DeepSeek 对照已纳入 #4/#7，不必重复启动。

### 代码入口 / 分支依赖

- `main → dev/cpu-cluster-mvp`：`experiments/cpu_smoke.py`、`experiments/sd15_cpu.py`。
- `main → dev/gpt2-cpu-training → dev/qwen-ui-cpu → dev/im-ui-long-output`：`experiments/gpt2_cpu_train.py`、`experiments/im_ui_cpu.py`、`experiments/render_im_ui.py`。
- `dev/cpu-cluster-mvp → dev/hd-manga-video`：`experiments/manga_cpu.py`、`experiments/wan_cpu.py`。
- `dev/hd-manga-video → dev/sdxl-memory → dev/sdxl-8gb-validation`：`experiments/sdxl_memory.py`、`.github/workflows/sdxl-8gb.yml`。
- `dev/hd-manga-video → dev/wan-quality`：`experiments/wan_quality.py`。
- `dev/hd-manga-video → dev/upstream-cpu-benchmark`：`experiments/upstream_llama.py`、`.github/workflows/upstream-cpu.yml`。
- `dev/cpu-cluster-mvp → dev/cross-runner-smoke`：`experiments/cross_runner.py`。
- `dev/hd-manga-video → dev/new-media-models`：`experiments/new_media_cpu.py`。

## 4. 已验证结果与质量基准

实际标准 Ubuntu 24.04 Runner 日志：4 vCPU、系统识别约 15 GiB RAM、3 GiB swap（普通 Runner），无 GPU。不同 Job 的硬件及负载可能不同。

### A. 核心算法

| 实验 | 实测结果 | 边界 |
|---|---|---|
| 基础 CPU/Gloo | 矩阵分块、微型 Transformer 分层、梯度同步；分层误差 0.0 | 同一 VM 两进程 |
| GPT-2 | 124,439,808 参数，FP32 全参数 SGD/DDP 3 步，训练损失 4.321→4.276，峰值约 1.89 GiB/进程，参数同步误差 0 | 玩具数据，非正式训练 |
| SD1.5 | 512×512、20步、FP32；两进程分配文本编码/调度/VAE 与完整 UNet，约198秒；峰值约1.62/4.10 GiB；像素及 latent 误差 0 | 非 UNet 内部分片，非物理 LAN |
| SDXL 原始 | 1024×1024、20步、FP32，886.9秒、14.13 GiB | 单机 |
| SDXL 同批基准 | 914.45秒、14.15 GiB | 与优化组匹配 |
| SDXL chunked | 1145.02秒、14.35 GiB；最终像素/latent 误差 0 | 单独分块未节省峰值，速度更慢 |
| SDXL staged + chunked | **881.79秒、5.84 GiB；像素/latent 误差均 0** | 峰值 RSS 降约58.7%；仅单提示词/seed，尚无7 GiB硬限制成功记录 |
| 两 VM 跨机 | 524,554 字节/方向；SHA-256 校验；误差 0.0；往返 7.34秒 | Artifacts 中转、合成两层模型，非 TCP/LAN 性能 |
| Distributed Llama | Qwen3 8B Q40/Q80：单进程12.62 GiB、1.58 tok/s；双进程主10.80 GiB、辅2.18 GiB、1.74 tok/s | 同一 VM loopback，主节点不满足8GB；量化、非训练 |

SDXL 使用固定 checkpoint `462165984030d82259a11f4367a4eed129e94a7b`、官方 fp16 权重存储、FP32 计算、seed 42、20步、CFG 7、串行 CFG、分阶段编码、VAE tiling。优化组保留原 fp16 权重，按模块转换 FP32，执行后恢复存储；不要将这一技术误称为 FP16 计算。实际比较结果见 [#6 CI](https://github.com/trade3403/gputocup/actions/runs/46235175226)。

### B. 图片视频

- [SDXL 原图 artifact](https://github.com/trade3403/gputocup/actions/runs/46232635239/artifacts/15298674651)：此前已查看，用户认可该图。此图作为漫画画质基准。
- [人物一致性 artifact](https://github.com/trade3403/gputocup/actions/runs/46232635239/artifacts/15298762192)：IP-Adapter 参考图初步有效，新场景切换仍需改进。
- [Wan 基线 artifact](https://github.com/trade3403/gputocup/actions/runs/46232635239/artifacts/15298069931)：448×256、5帧、8步、约140秒、13.57 GiB；输出视频但画质模糊，未达标。
- Wan 480p 新参数：832×480、50步、17/81帧、16FPS、CFG 6、BF16文本/去噪、FP32 VAE。首次失败因 SDPA keyword 参数名不匹配；提交 `f7201c5bf0a67d6fd5d50a8f4a0dd93bd1f6eb63` 修复，重新运行待结果。不要把接口失败当作 OOM。
- 新模型独立测试：FLUX.2 Klein 4B 与 Z-Image Turbo 6B 为1024px、Q8权重、4/8步；LTX-Video 2B 为512×320、33帧、40步、BF16，具体 checkpoint/API 兼容性需看 CI。未取得结果。
- 2K/4K 计划：SDXL 1024px 起图 → Real-ESRGAN 超分 → 重叠分块重绘 → 拼接融合。2048×2048 / 4096×4096 是本项目方图实验规格；未实现。

### C. IM 专业编程

| 模型 | 实际参数 | FP32 4步 LoRA 峰值 RSS | 4步耗时 |
|---|---:|---:|---:|
| Qwen2.5-Coder-0.5B-Instruct | 494,032,768 | 3.24 GiB | 4.21秒 |
| Qwen2.5-Coder-1.5B-Instruct | 1,543,714,304 | 9.11 GiB | 12.55秒 |
| DeepSeek-R1-Distill-Qwen-1.5B | 1,777,088,000 | 10.38 GiB | 10.13秒 |

三个模型 adapter 重载误差均 0。仅4条自建训练样本、2道 held-out UI 题、rank 4 LoRA，属于 SFT 可行性测试而非蒸馏。512 token 均未生成完整 HTML。

4096 token 对照中，Qwen 0.5B/1.5B 已生成完整 HTML，消息页前后各五种尺寸运行截图；0.5B 消息页静态评分 6/9→6/9，1.5B 7/9→6/9；聊天页代码含 JavaScript，因第一轮静态安全规则未渲染。**不能据此宣称微调提高 UI 质量或完成正式产品。** DeepSeek 长输出仍待结果。

产品要求：参考微信式消息首页、聊天、群聊、朋友圈；先不加入 AI 功能；产品级真实界面、Open Design 正式规范、统一字体/间距/设计 tokens、五尺寸适配、运行截图及自动编译审查。现有320/375/390/430/768px只是暂定测试尺寸，不能声称已经核对 Open Design。正式 UI 应允许 JS/TS，在无凭据、受限网络的隔离浏览器中做交互测试；下一版尚未实现。借鉴 Claude Code 的上下文组织、工具调用、测试反馈和自动修正；独立视觉审核，不把纯文本 Coder 当作视觉模型。

## 5. 下一步任务清单（恢复研发时按优先级执行）

### A — 核心算法

- [x] 同机 Gloo 数值验证、真实 SD1.5/GPT-2 基础实验。
- [x] SDXL FP32 低内存优化及像素/latent 对照。
- [x] 两台独立 Runner Artifacts 张量交换。
- [ ] P0：检查 #10 修复后 CI，确认 7 GiB cgroup 上限、无 swap、OOM 状态、cgroup 峰值、生成图与基线的误差。首次失败是容器 uid 未注册，修复提交 `3113fdf3ceedf53524dbc7538d639391429eb881`；不要重复修复已修复问题。7 GiB 容器不等于真实8GB旧电脑。
- [ ] P0：实现自动分片规划器，输入每节点可用内存/CPU/网络，输出分层权重、激活及 skip connection 预算；先小模型数值验证，再 SDXL 真实 UNet。
- [ ] P0：双节点真实模型分片推理，先固定分层；保存各节点峰值内存、张量传输量、延迟和与单机参考的数值差异。
- [ ] P0：直接网络通信（WireGuard/Tailscale 或受认证的私有 TCP），需要用户提供或配置授权网络；无凭据时不得宣称已部署，不得公开无认证 RPC。
- [ ] P1：两台真实8GB电脑的 LAN 测试；再扩展4台异构节点，尝试 CFG 分支并行、张量并行和自适应调度。
- [ ] P1：对照 #8 的 stable-diffusion.cpp 结果，研究 Distributed Llama 主节点加载峰值；按实测热点决定 C++ 复用或优化。参考 llama.cpp、Hivemind、DiLoCo；训练支持单独验证。
- [ ] P1：低内存训练（激活重计算、优化器状态分片、梯度累积、低频同步、检查点）；先小模型验证收敛再真实模型。
- [ ] P2：统一计算接口及 ComfyUI 适配、长任务断点恢复。

### B — 图片视频

- [ ] 检查 #5 修复后的17/81帧视频；若失败先读日志，若 OOM 再做 staged weights/分块/分片，不盲降画质。
- [ ] 检查 #11 三种新模型下载、编译及生成结果；单独记录 Q8/BF16，不替换 FP32 基线。
- [ ] 保留原图、视频及报告；评价人物、场景、清晰度、动作、接缝。
- [ ] 2K/4K 超分及重叠分块扩散实验；然后跨节点并行。
- [ ] 角色参考图一致性、分镜、图生视频、Wan2.2 5B 等后续评估。

### C — 专业 AI

- [ ] 检查 #7 DeepSeek 长输出和三个模型的原始代码/截图，判定输出完整性与功能。
- [ ] 开设隔离 JS/TS UI 交互测试，不在带凭据的主机执行不可信生成代码；支持模拟发送、搜索、切页，自动编译及错误反馈。
- [ ] 核对 Open Design 正式规范后再冻结 design tokens 和五种尺寸。
- [ ] 增加有权使用的专业训练样本、独立测试集与视觉评分；迭代 SFT/蒸馏/反馈训练，禁止把小样本实验称作完整蒸馏。
- [ ] 千问/DeepSeek 低内存分片训练；比较模型质量和资源需求后选主模型，不预先断言胜负。

## 6. 接续操作规范（给下一次会话 / Codex / Work）

1. 打开此 README，再打开 [Actions](https://github.com/trade3403/gputocup/actions) 与 [Pull requests](https://github.com/trade3403/gputocup/pulls)。逐一检查运行中的 CI 与失败日志。
2. 根据任务选正确分支及其 PR，读取实际源代码和最新 commit；不要在 main 重新创建已存在的实现。
3. 优先处理 A 线路 P0；B/C 独立进行。新实验先复用现有基准，提交后确认实际 CI run ID。
4. 成功时记录真实指标、输出及边界；失败时记录报错与修复 commit。CI Job 成功不等于模型质量验收通过。
5. 每次里程碑、修复提交或状态更新后维护 main 的本 README，补充最新 run 链接和接续任务；保留历史基准与失败原因。
6. GitHub artifacts 当前多数仅保留7天（跨机请求/响应3天），并非永久档案。需要长期保留的原图、视频、报告及时下载到用户自有存储或另行归档；不要将未经验证的临时 sandbox 路径作为永久链接。
7. 所有实现尚需审查，禁止自动合并未经验证的 PR。不得声称后台持续研发；以真实已提交的代码及 CI 为准。

可直接复制给新会话的指令：

> 请打开 https://github.com/trade3403/gputocup 首页 README，按研发接续入口恢复三条独立线路。先检查最新 Actions/PR/分支及失败日志，不重复已经完成或运行中的实验；优先推进核心算法 P0，保持纯 CPU 和质量优先，不购买 GPU，完成实际提交后更新 README 任务状态、测试结果和下一步。


## 7. 追加接续记录 — 2026-11-29

- [PR #12](https://github.com/trade3403/gputocup/pull/12) · `dev/sdxl-cross-runner-shard`：已提交真实 SDXL UNet 分片单次预测实验。A 仅加载 down/mid/embedding，B 仅加载 up/output，FP32 safetensors 传输 skip connections、embedding、context；第三独立 VM 作为完整 UNet 参考。核对不同 boot ID、SHA256、数值误差、各节点权重及峰值 RSS。[CI 46238918764](https://github.com/trade3403/gputocup/actions/runs/46238918764)。注意：仅一次真实条件去噪预测，不是完整20步生图，不是直接 TCP 或 7GiB硬限制测试；CI 四项全部成功，最大绝对误差 9.5367431640625e-7，平均绝对误差 6.909607463967404e-8，非逐位相等。
- [PR #13](https://github.com/trade3403/gputocup/pull/13) · `dev/flux-public-vae`：FLUX 原 C++ 编译成功，下载 gated FLUX.2-dev VAE 报 HTTP 401。独立重试改用 Comfy-Org/Flux-2-Klein-4B 的公开 split_files/vae/flux2-vae.safetensors，保留 Q8 和 1024px 4步；不重复启动 #11 的 Z-Image/LTX。[CI 46238942224](https://github.com/trade3403/gputocup/actions/runs/46238942224)。兼容性待 CI 验证。

本次查询快照（最新状态仍以 CI 为准）：
- [CI 46237257054](https://github.com/trade3403/gputocup/actions/runs/46237257054): capped = in_progress
- [CI 46236786388](https://github.com/trade3403/gputocup/actions/runs/46236786388): Wan 480p CPU 17 frames = in_progress; Wan 480p CPU 81 frames = in_progress
- [CI 46235844684](https://github.com/trade3403/gputocup/actions/runs/46235844684): stable-diffusion.cpp SDXL CPU = in_progress; Distributed Llama Qwen3 8B CPU = success
- [CI 46235439309](https://github.com/trade3403/gputocup/actions/runs/46235439309): CPU qwen-coder-15b = success; CPU deepseek-15b = in_progress; CPU qwen-coder-05b = success
- [CI 46237774372](https://github.com/trade3403/gputocup/actions/runs/46237774372): Media CPU ltx-2b = in_progress; Media CPU flux-klein = failure; Media CPU z-image = in_progress

接续优先：检查 #10 的内存与误差、确认 #13 权重下载及输出；#12 已通过，接下来实现完整 CFG/20步循环与授权私有网络，之后进行真实 LAN 及低内存规划器。不要把一次去噪预测当作完整图片生成。未合并 PR。


### PR #12 最终实测（CI 46238918764，2026-11-29 07:41 UTC）

- A：down/mid，权重 2486734080 bytes，峰值 4545076 KiB（4.33 GiB），阶段耗时 34.2925s；B：up/output，权重 2648193288 bytes，峰值 3503988 KiB（3.34 GiB），阶段耗时 29.2350s。
- 独立参考 VM：完整 UNet，权重 5134927368 bytes，峰值 5958008 KiB（5.68 GiB），阶段耗时 60.9347s。
- 边界 FP32 safetensors 108115920 bytes（103.11 MiB）；SHA256 和三个独立启动实例校验通过。
- 最大绝对误差 9.5367431640625e-7，平均绝对误差 6.909607463967404e-8；allclose (rtol=1e-5, atol=1e-5) 通过，exact=false。仅一次真实条件 UNet 预测，未验证全程生图或最终像素相等。阶段耗时包含各自准备过程，不能据此宣称跨机加速。
- 下一项 P0：完整 20 步串行 CFG 分片、真实生成图与单机基准对照；直接私有网络需要授权配置。未提交完整循环，不重复 #12。


### PR #10 第二次实测（2026-11-29 07:51 UTC）

[CI 46237257054](https://github.com/trade3403/gputocup/actions/runs/46237257054) 完成，整体 failure 位于最终严格相等断言，非 OOM。7 GiB cgroup、禁用 swap 的容器内完成 SDXL 1024×1024、20步、FP32 staged 生成，峰值进程 RSS 6052516 KiB（约5.77 GiB），elapsed 2000.127s（33分20秒）。图像与此前基线 pixel_exact=false、latent_exact=false，pixel_max_abs=3（8-bit），latent_max_abs=0.00834229588508606。严格一致验收未通过，原因尚未确定；优先从已保存产物计算 MAE/PSNR、检查两次依赖版本、CPU 指令集、线程与 cgroup 统计，必要时同一环境做匹配对照。不要降低验收阈值来掩盖差异，不必因比较失败立即重新执行昂贵生成。真实8GB电脑仍待验证。完整双机20步生图尚未提交。


### PR #14：完整双机生图与7 GiB结果诊断（2026-11-29）

- [PR #14](https://github.com/trade3403/gputocup/pull/14)，分支 `dev/sdxl-full-cross-runner`，提交 `7e41fe8a283b24f9dc7c030252787dd0763ff9b5`。基于已通过的 #12，完整1024px、20 Euler steps、CFG7、seed42、原始fp16存储/FP32计算。两个独立 VM 各自常驻不同 UNet 权重，A负责文本编码、down/mid、调度与VAE，B负责up/output；每步串行正负条件预测，FP32 safetensors 双向交换，校验 SHA256、步数、运行ID和节点启动ID。严格比较最终像素/latent 与 #6 基线；保留原图与报告，即使严格一致检查失败。预计中间传输约4.3 GB，临时 artifact 仅保留1天，单 Job 上限150分钟，属于有界CI实验，不是生产计算、直接LAN或7GiB硬限制。 [完整生图 CI](https://github.com/trade3403/gputocup/actions/runs/46240403389) 已排队，尚无实测结果。
- [7 GiB 已有产物诊断 CI](https://github.com/trade3403/gputocup/actions/runs/46240403381) 已排队，下载 #6 baseline/staged 和 #10 capped 的现有 artifact，仅计算 MAE/RMSE/PSNR/差异比例、直方图、latent误差，收集 cgroup/容器状态，输出对照图和64倍放大差异图；不重新生图，不降低严格验收标准，不把诊断成功视为严格相等通过。误差成因需另行验证。

最新其他线路状态快照：
- [CI 46238942224](https://github.com/trade3403/gputocup/actions/runs/46238942224): Media CPU flux-klein = in_progress
- [CI 46236786388](https://github.com/trade3403/gputocup/actions/runs/46236786388): Wan 480p CPU 17 frames = in_progress; Wan 480p CPU 81 frames = in_progress
- [CI 46235844684](https://github.com/trade3403/gputocup/actions/runs/46235844684): stable-diffusion.cpp SDXL CPU = in_progress; Distributed Llama Qwen3 8B CPU = success
- [CI 46235439309](https://github.com/trade3403/gputocup/actions/runs/46235439309): CPU qwen-coder-15b = success; CPU deepseek-15b = in_progress; CPU qwen-coder-05b = success
- [CI 46237774372](https://github.com/trade3403/gputocup/actions/runs/46237774372): Media CPU ltx-2b = in_progress; Media CPU flux-klein = failure; Media CPU z-image = in_progress

接续任务：优先检查 #14 两个 CI 的结果和失败日志；全程生成通过后核查最终图像数值与实际质量，并记录节点峰值内存和通信时间。然后继续自动分片规划器、受授权的私有网络和真实物理 LAN 测试；尚未配置私有网络，不得宣称已部署。#14 尚未合并。


### 7 GiB 产物诊断结论（2026-11-29 07:58 UTC）

[诊断 CI 46240403381](https://github.com/trade3403/gputocup/actions/runs/46240403381) 成功。原始 baseline 与不设硬上限 staged 完全一致；7 GiB capped 与两者对照均为：pixel MAE 0.0056651433/255、RMSE 0.0753937452、PSNR 70.5841 dB、最大通道误差 3/255；98.3895% 像素所有通道相等、99.4344% 通道值相等；latent MAE 3.4796183e-5，最大误差 0.0083422959。严格一致仍未通过，不能宣称无损等价。cgroup memory.max 与 memory.peak 都为 7516192768 bytes（7 GiB），swap.max=0，memory.events max=1999、oom=0、oom_kill=0，容器 ExitCode=0。进程 RSS 5.77 GiB 不等于整个 cgroup 内存峰值；实际触及硬上限，需继续降低整体内存并评估更慢的原因。capped CPU 为 AMD EPYC 7763，硬件/算子及环境差异可能影响数值，尚未确认根因。原始数据诊断无新增生图。
- [sdxl-capped-numerical-diagnosis](https://github.com/trade3403/gputocup/actions/runs/46240403381/artifacts/15301418929)

#14 完整双机生图：A 正在准备第1步请求，B 等待接收，未完成任何完整步的确认。其他线路 FLUX 修复版、Z-Image、LTX、Wan 17/81帧、C++ SDXL、DeepSeek 长输出均运行中；Qwen 两个长输出实验及 Distributed Llama 已完成。下一步先取最终输出和报告，不重复运行中的任务。


### 新完成实验（2026-11-29 08:21 UTC 查询）

- DeepSeek #7 长输出 CI 已成功结束。消息页微调前后均用尽4096 token，HTML不完整，0/9；聊天页前后均完整、8/8静态检查，但含JS，现有静态安全门禁跳过截图；没有可用于视觉验收的DeepSeek截图。heldout loss 2.6528754→2.6431878，adapter reload error 0；4步训练22.554s，整个实验4725.745s（约78分46秒），峰值10885956 KiB（10.38 GiB）。不能认为产品级编程训练成功。下一步限制思考输出、完善训练样本和安全隔离JS渲染。
- FLUX #13 修复版 CI 成功，1024×1024、4步、Q8_0权重，生成1574.708s（26分15秒），子进程峰值8636860 KiB（8.24 GiB）。公开兼容VAE下载和引擎运行成功；画质待人工核查，未做8GB硬限制。
- #8 stable-diffusion.cpp SDXL CI 成功，生成进程墙钟时间1:09:27，峰值7839100 KiB（7.48 GiB），采样3594.33s。与PyTorch基准不同引擎，不能视为像素一致或8GB硬限制通过；Distributed Llama 同一CI已成功。
- #14 双机完整生成：主节点已收到第16步响应，第17步正在接收，辅节点已上传第17步响应；尚未完成最终VAE与精度检查。Wan 17/81帧、Z-Image、LTX仍运行中。

新增产物下载入口（有保留期限）：
- [im-ui-4096-deepseek-15b](https://github.com/trade3403/gputocup/actions/runs/46235439309/artifacts/15301453765)
- [im-ui-4096-qwen-coder-05b](https://github.com/trade3403/gputocup/actions/runs/46235439309/artifacts/15300455751)
- [im-ui-4096-qwen-coder-15b](https://github.com/trade3403/gputocup/actions/runs/46235439309/artifacts/15300052585)
- [media-cpu-flux-klein](https://github.com/trade3403/gputocup/actions/runs/46238942224/artifacts/15302446021)
- [upstream-sdxl](https://github.com/trade3403/gputocup/actions/runs/46235844684/artifacts/15302635142)
- [upstream-llama](https://github.com/trade3403/gputocup/actions/runs/46235844684/artifacts/15300336104)


### PR #14 完整双机 SDXL 生图最终结果（2026-11-29 08:26 UTC）

[CI 46240403389](https://github.com/trade3403/gputocup/actions/runs/46240403389) 三项 Job 全部成功。两个不同 boot ID 的独立 Runner 分别常驻 down/mid 与 up/output 权重，完成 20 步、40 次 UNet 条件预测及 VAE 解码，1024×1024，seed42，CFG7，官方 fp16 存储、FP32 计算。与 #6 单机基线对比：pixel_exact=true、latent_exact=true、pixel_max_abs=0、pixel_mae=0、latent_max_abs=0、latent_mae=0。仅此固定模型/提示词/随机种子条件下严格一致，不推广到任意环境。

| 指标 | A 主节点 | B 辅节点 |
|---|---:|---:|
| 常驻权重 bytes | 2486734080 | 2648193288 |
| 峰值进程 RSS KiB | 5531348 | 3540760 |
| 阶段总耗时 s | 1574.752 | 1533.380 |

每步请求 216231840 bytes、响应 524456 bytes；20步总请求 4324636800 bytes、总响应 10489120 bytes。主节点生成耗时约26分15秒，峰值约5.28 GiB；辅节点约3.38 GiB。Artifacts 中转、非直接 LAN、未施加双机7 GiB硬上限；各节点进程峰值不等于系统内存，未取得跨机加速。原图/报告 [主节点产物](https://github.com/trade3403/gputocup/actions/runs/46240403389/artifacts/15302547333)、[辅节点报告](https://github.com/trade3403/gputocup/actions/runs/46240403389/artifacts/15303025354)、[严格精度对照](https://github.com/trade3403/gputocup/actions/runs/46240403389/artifacts/15302477812)。

接续 P0：完整跨 VM 验证已通过，不重复该固定实验；下一步实现有界、受认证的直接张量传输及自动分片规划器，并测量实际 LAN 延迟、吞吐、内存及画质；网络授权尚未配置。可研究将高带宽 skip connections 留在同一节点以减少跨机通信。其他线路 Wan 17/81帧、LTX、Z-Image 仍运行中；FLUX修复版、C++ SDXL、三个长文本编程模型已结束。PR #14 未合并。


### 主线第8阶段（2026-11-29）
- 当前目标设备为4GB、8GB、16GB，预留系统和运行时内存；C++17及以上，Python仅用于导出验证。
- PR #52 调度器 CI [46263985817](https://github.com/trade3403/gputocup/actions/runs/46263985817) 成功，普通及 ASan/UBSan 各通过10000组穷举对照。
- 三节点 GPT-2 TCP loopback 执行及同 Runner 基准已提交（a05948c620577c4e8a9cdc2bf293fe21ba66380a），模拟3/6/12 GiB预算并由实际可用内存进一步限制。尚无执行CI结果，不代表真实异构硬件或物理LAN验收。下一步检查数值、token、RSS和吞吐；通过后进入第9阶段真实LAN。

- 三节点执行 CI 46264370465、46264354494 均成功。前者分片 ends=6,10,12，39.3864 tok/s，单机最快41.5682，RSS KiB 327916/117924/62372，单机494660，最大误差0.000411987，5/5 token。后者 ends=1,4,12，25.8694 tok/s，单机最快25.9664，RSS KiB 189620/90720/229808，单机495336，最大误差0.000350952，5/5 token。仅同机loopback短序列，未验证真实异构硬件，未强制cgroup预算；现有通信字节计数仅首链路。第8阶段功能测试通过，真实LAN第9阶段需要授权节点及网络配置，不能宣称已完成。PR保持未合并。

## Stage 9 isolated LAN CI
CI 46265257491 success. Three network namespaces, systemd MemoryMax 4/8/16 GiB, no swap, netem 0.25 ms egress and 100 Mbit/1 Gbit. GPT-2 ends 1,11,12. Same-run fastest baseline 38.573 tok/s, RSS 495444 KiB. 100 Mbit: 33.8332 tok/s, prefill 0.0734226 s, RSS 189580/285480/35108 KiB. 1 Gbit: 35.2383 tok/s, prefill 0.0705047 s, RSS 189580/285476/35236 KiB. Both 5/5 tokens, max error 0.000396729, application bytes 79992. Functional simulation passed; no explicit throughput gate, single short run per rate, loopback calibration, no physical heterogeneous hosts or aggregate 28 GiB RAM validation. Physical LAN acceptance remains outstanding. Proceed to stage 10 model validation without claiming physical acceptance.

## Stage 10 Qwen first gate
CI 46265665320 success. Qwen2.5-0.5B FP32 full prefix recompute: OpenBLAS 3.09026 tok/s, RSS 1939036 KiB, max abs 2.71797e-05; native strict 0.932556 tok/s, RSS 1938152 KiB, max abs 0.000115395. Both 5/5 tokens. Prefer BLAS for this workload. Next cached decode comparison, then distributed model acceptance. No hard memory cap or long context acceptance yet.

Qwen cached CI 46265927986 success: 3 GiB MemoryMax, no swap. BLAS 4.78028 tok/s RSS 1939520 KiB error 2.69413e-05; native 9.63681 RSS 1938320 error 0.000105858; hybrid 9.73481 RSS 1939516 error 3.71933e-05. All 5/5 tokens; four timed decode steps, one trial each. Hybrid 2.04x BLAS; not long-context or physical distributed acceptance. Next: partition Qwen weights and caches across nodes.

Qwen three-rank CI 46266244422 success: ends 1,2,24; BLAS 4.02246, native 11.1169, hybrid 10.9813, distributed 10.7711 tok/s. Hybrid RSS 1938732 KiB; ranks 598124/65184/1289188 KiB; max abs 4.1008e-05 identical to hybrid; 5/5 tokens, 100472 application bytes. Same runner loopback, estimated planner costs, four timed decode steps. Next larger Qwen model; physical LAN and long context pending.

Qwen 1.5B CI 46266527196 passed: BLAS 1.2916, native 2.84614, hybrid 2.76824, distributed 2.75568 tok/s; hybrid RSS 6039976 KiB; ranks 1103244/190592/4761704 KiB; ends 1,2,28; max abs 5.6278e-05, 5/5 tokens. Same runner, estimated planner, four timed decode steps. Next DeepSeek R1 Distill Qwen 1.5B.

DeepSeek R1 Distill Qwen 1.5B CI 46267427532 passed after untied output head fix. BLAS 1.30826, native 2.81696, hybrid 2.80682, distributed 2.80553 tok/s; hybrid RSS 6951412 KiB; ranks 2014900/190596/4761716 KiB; ends 1,2,28; 5/5 tokens, max abs 0.000166059. Same runner, estimated costs, four timed decode steps. Next Llama architecture acceptance.

TinyLlama 1.1B CI 46268199332 passed; BLAS 2.0502, native 6.20673, hybrid 6.12143, distributed 6.17454 tok/s; hybrid RSS 4305212 KiB, ranks 691368/179108/3449048 KiB; ends 1,2,22; 5/5 tokens, max abs 3.14713e-05. All Qwen and DeepSeek regression jobs passed. Same runner, estimated planner costs, four timed decode steps. Physical heterogeneous LAN, long context and models exceeding every individual node budget remain unverified.

Four independent hosted runner capacity CI 46268950585: four distinct boot IDs, overlapping execution, 16 vCPUs total, ~61.88 GiB VM memory, planned process caps 3/6/12/12 GiB. Overlay TCP CI 46272215851: 12/12 directed HTTP/TCP probes passed; Tailscale ping samples 1–196 ms, mixed direct and DERP paths. No throughput or distributed inference measured yet. Next: four-rank model inference over overlay, then 7B FP32 sharded loading.


### Four independent runner Qwen FP32 acceptance

CI [46272827180](https://github.com/trade3403/gputocup/actions/runs/46272827180): all four jobs passed over authenticated Tailscale TCP. Qwen2.5-0.5B, partition ends 1/2/3/24, 3/6/12/12 GiB caps, 5/5 greedy tokens, max absolute logit error 4.14848e-05, 4.72072 cached decode tokens/s (four timed steps), application wire bytes 150708. Rank peak RSS KiB: 598828/65412/65832/1231504. Functional cross-VM acceptance only; no same-run single-node baseline, physical LAN or aggregate large-model capacity proof. Each runner exports the small fixture locally; larger models require streamed rank-specific weights. Next target: 7B FP32 aggregate capacity acceptance.


### Four independent runner Qwen 7B FP32 acceptance

CI [46273801430](https://github.com/trade3403/gputocup/actions/runs/46273801430): four jobs passed, partition ends 1/2/15/28, 3/6/12/12 GiB inference caps, 5/5 greedy tokens, max absolute logit error 9.53674e-05, 0.507691 cached decode tokens/s (four timed steps), 602292 application wire bytes. Rank peak RSS KiB 932628/919096/11843640/11843700. Embedding and output head streamed from disk; rank-local export and disk-offloaded reference preparation outside inference caps. Not all weights resident, no long-context or GPU speed comparison. Separate network probe CI 46273801369 failed; other eight workflows passed including this inference run. Network reliability remains open.
