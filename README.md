# GPUtoCPU — CPU 分布式 AI 研发项目

> **研发接续入口 / Project handoff** · 状态快照：2026-11-29  
> 此 README 是跨会话接续研发的入口，不是实时状态仪表盘。每次恢复任务时先查询下方 CI 的最新结果和对应分支源码；不要把历史快照当成当前状态。

## 真机部署、局域网与实际性能测试（2026-12-01）

**接续入口：** 真机验证独立于云 CI，使用私有测试仓库 [gputocup-lab](https://github.com/trade3403/gputocup-lab)。物理节点地址、SSH 配置及详细硬件清单仅保留在私有仓库，不在公开首页披露。

| 阶段 | 任务 | 状态 |
|---|---|---|
| R03 | 三台 Linux 真机资源、编译工具、Runner 与 SSH 联合检查 | [通过](https://github.com/trade3403/gputocup-lab/actions/runs/46563705311) |
| R04 | 基础 FP32、AVX、FMA3 实际编译运行 | [通过](https://github.com/trade3403/gputocup-lab/actions/runs/46563826972)，8 项成功；不支持的 FMA 自动跳过 |
| R05a | 三台物理 Linux 正式 C++ FP32 后端编译及本地分片测试 | [108/108 通过](https://github.com/trade3403/gputocup-lab/actions/runs/46570129808)，非模型推理 |
| R05b | 正式 Linux C++ Worker 部署、本地 FP32 自测及独立 HMAC 注册 | [三台通过](https://github.com/trade3403/gputocup-lab/actions/runs/46571999137)，2/2 Job；跨机模型计算待验收 |
| R06 | Windows 原生 Worker 接入 | [两台通过](https://github.com/trade3403/gputocup-lab/actions/runs/46573241846)，2/2 Jobs；五机均完成独立部署与 HMAC 注册 |
| R07 | 五台异构物理机 FP32 模型推理及数值对照 | [真机通过](https://github.com/trade3403/gputocup-lab/actions/runs/46580326525)，Qwen 0.5B FP32 5/5 token，1.35539 tok/s，max_abs=9.91821e-05；手工分片、单次验收 |
| R08 | 动态资源识别、自动分片与调度 | R08a [通过](https://github.com/trade3403/gputocup-lab/actions/runs/46587854686)，R08b [真机通过](https://github.com/trade3403/gputocup-lab/actions/runs/46588450605)，1/20/1/1/1 层，5/5 token，1.55361 tok/s（单次 +14.63%） |
| R09 | 单机/三机/五机及局域网重复性能基线 | [R09a通过](https://github.com/trade3403/gputocup-lab/actions/runs/46591432486)、[R09b通过](https://github.com/trade3403/gputocup-lab/actions/runs/46593616965)；FP32 中位数1.17928/1.67084/1.55779 tok/s，三机组合最快 |
| R10 | 固定真机性能基线、自动回归验收 | [最终验收通过](https://github.com/trade3403/gputocup-lab/actions/runs/46595027640)，4/4 Jobs；FP32 中位数1.17955/1.65124/1.55332 tok/s，全部回归门槛通过；R01–R10 完成 |

### A4 Windows Worker 接入状态（2026-12-01，尚非真机验收）

- **正式开发**：[PR #55](https://github.com/trade3403/gputocup/pull/55) / `dev/windows-worker`，阶段性修复 [`87367fc`](https://github.com/trade3403/gputocup/commit/87367fc48b9e60eaaf012a66590b01d573333acf)。该版本针对跨节点启动竞态加入重试，Windows 增加 CPU SSE4.2/AVX2/FMA3 检测和网络监听诊断；正式 EXE 使用通用 x64 指令编译，**不强制 AVX2**，仍执行 FP32。
- **Windows 单 EXE 构建**：[CI 46565151468](https://github.com/trade3403/gputocup/actions/runs/46565151468) 构建成功，包含模型推理入口；[GPUtoCPU-windows-x64 下载（GitHub artifact，有保留期限）](https://github.com/trade3403/gputocup/actions/runs/46565151468/artifacts/15447727055)。此结果仅证明托管 Windows 环境编译和本地自测成功，未在 PC04 i7-860 或 PC05 E5-2680 v3 上执行。
- **最新全流程验收**：[Windows CI 46565159668](https://github.com/trade3403/gputocup/actions/runs/46565159668) / [Qwen CI 46565159675](https://github.com/trade3403/gputocup/actions/runs/46565159675)，2026-12-01 提交时仍在运行。上一次完整自动接入 [46561589564](https://github.com/trade3403/gputocup/actions/runs/46561589564) 失败：Windows 控制认证/跨节点启动与 Linux 侧连接报错；发现、库存签名、分片清单与权重传输已有成功日志，不代表 FP32 自动推理验收通过。
- **接口版本**：控制协议 `GPUCPU/1`；UDP `28832`（发现）、TCP `28833`（HMAC 认证、内存上报、签名分配与权重分发）、TCP `28800+rank`（FP32 激活流水线）。Windows 运行 `GPUtoCPU.exe --self-test`；在已授权且已配置的私有网络上，`--auto-join-model` 自动发现，或 `--auto-model <主控IPv4>` 显式连接；受控测试用 `GPUCPU_TEST_KEY` 提供 64 字符注册密钥，禁止提交密钥入库。推理数据通道目前依赖外部私有网络的访问控制，**仅凭环境变量声明并不构成认证**；公网和未授权 LAN 不允许暴露端口。
- **部署边界**：Linux 真机先使用 PR #54 的已固定底仓及后端自测，不将云端 Python CI 夹具称为正式 Linux Worker。A4 自动模型接入、断线恢复/心跳、旧 CPU 和五节点真实运行均尚待验证。R05–R10 保持原计划，所有实际 tok/s、RSS、RTT、链路耗时须来自物理 Runner 日志，不能引用云端数值冒充真机性能。

- **A4 后续修复**（2026-12-01）：[CI 46565159668](https://github.com/trade3403/gputocup/actions/runs/46565159668) 已确认跨平台认证、手工分片推理、Windows EXE 及内存规划通过；自动接入双端失败，Linux 等待签名 START 超时（300 秒），日志仅记录 rank 0 权重准备完成。修复 [`a96d5d7`](https://github.com/trade3403/gputocup/commit/a96d5d7dd34b081134e1fec4ffa6c3d8974cb0d6)：控制 TCP_NODELAY、逐文件确认日志、20 分钟有界模型分发等待、Windows CRT 环境变量更新及显式地址监听；测试注册密钥按 run 派生，非公开固定值。[联合验收 46567310062](https://github.com/trade3403/gputocup/actions/runs/46567310062)、[构建 46567302362](https://github.com/trade3403/gputocup/actions/runs/46567302362)、[Qwen 46567310137](https://github.com/trade3403/gputocup/actions/runs/46567310137) 正在运行，未宣称自动接入修复通过。R05–R10 仍按原计划，不以云端结果代替真机结果。

- **A4 自动接入云验收通过，R05 开始**：[`a96d5d7` 联合 CI 46567310062](https://github.com/trade3403/gputocup/actions/runs/46567310062) 9/9 成功；Windows 下载 277 个文件共 1,371,939,351 bytes，自动分配 1+23 层，FP32 参考 token 5/5、max_abs=0.000103951、cached decode 2.6655 tok/s、推理应用层通信 50,236 bytes。[可下载 Windows EXE](https://github.com/trade3403/gputocup/actions/runs/46567302362/artifacts/15449186521)，仅云端验证、非实体机结果。另 [原生 Qwen CI 46567310137](https://github.com/trade3403/gputocup/actions/runs/46567310137) 成功。自动接入 Linux 端此前使用 Python 测试驱动，故 R05 接续提交 [`827afc1`](https://github.com/trade3403/gputocup/commit/827afc1ed69373440252f2cc8eda23ccd608d751)：原生 Linux C++ Worker、实际内存/CPU 上报、UDP 发现、HMAC 认证、签名权重及缓存复用、共享 FP32 推理入口。新 [联合 CI 46569138814](https://github.com/trade3403/gputocup/actions/runs/46569138814)、[构建 46569130834](https://github.com/trade3403/gputocup/actions/runs/46569130834)、[Qwen 46569138846](https://github.com/trade3403/gputocup/actions/runs/46569138846) 正在运行。R05 实体机尚未部署，须待原生 Worker 云 CI 通过并按私有仓库安全规范固定版本后执行，不得把云测试或合成计算当成真机验收。Linux 依赖系统 OpenSSL，模型导出仅测试准备环节用 Python。心跳、断线恢复、五台真实动态调度仍未验收。

### 五机物理管理与存储验收（2026-12-01）

- [真机管理 CI 46568589574](https://github.com/trade3403/gputocup-lab/actions/runs/46568589574) 成功：单 Linux Runner 管理五机，四个远程节点免密 SSH/SCP、文件 SHA256 验证通过；两台 Windows 工作目录已创建。尚非 Worker 推理验收。
- 专用存储统一为 Linux `/data`、Windows `D:\\GPUtoCPU`，合计约2.46TiB（采集时）；运行时检测挂载点、盘符及可用容量，不允许静默回退系统盘。Linux fstab 重挂载和读写已验证，实际重启后挂载待验证。详细配置见私有仓库 `docs/REAL_CLUSTER.md`。
- R05a [首次 CI 46568936027](https://github.com/trade3403/gputocup-lab/actions/runs/46568936027) 因真机无法连接 github.com:443 超时失败，未进入编译；已改为可信云 job 打包固定 PR54 源码，经 Actions artifact 分发及 SHA256 校验。R05a 仅后端自测，正式 Worker 仍与 A4 主线同步。

- **R05 进度实测**（2026-12-01）：[`827afc1` CI 46569138814](https://github.com/trade3403/gputocup/actions/runs/46569138814) 原生 Linux C++ Worker 与 Windows 自动模型接入成功；FP32 参考 token 5/5、max_abs=0.000103951、4.6912 tok/s、50,236 bytes 推理通信，Windows 实际下载 1,371,939,351 bytes，Linux 端真实资源上报及缓存复用通过；独立 [Qwen 46569138846](https://github.com/trade3403/gputocup/actions/runs/46569138846) 成功，联合 CI 其余 qwen-native Job 本次查询尚未完成。私有真机 [R05a 46570129808](https://github.com/trade3403/gputocup-lab/actions/runs/46570129808) 两台 Linux 各通过 36 个正式后端/本地分片用例，第三台因缺少 libopenblas-pthread-dev 未执行；未通过 R05 联合验收。先由管理员安装缺失依赖，再运行既有真机 CI，核实认证网络配置后推进原生 Worker 注册及计算。不得公开物理地址或把云端速度记为真机结果。

- **R05 云端与 R05a 真机后端验收更新**：[`827afc1` 联合 CI 46569138814](https://github.com/trade3403/gputocup/actions/runs/46569138814) 已全部 9/9 成功；[构建 CI 46569130834](https://github.com/trade3403/gputocup/actions/runs/46569130834) 2/2 执行项通过、7 项按条件跳过；[Qwen CI 46569138846](https://github.com/trade3403/gputocup/actions/runs/46569138846) 成功。[最新 Windows x64 EXE](https://github.com/trade3403/gputocup/actions/runs/46569130834/artifacts/15450095027)。真机私有仓库 [R05a 46570129808](https://github.com/trade3403/gputocup-lab/actions/runs/46570129808) 最新重试已通过，三台 Linux 各完成 36 项原生后端/本地分片测试（共 108 项），此前缺依赖问题不再阻塞该项验收。下一步在私有部署线验证三台正式 Linux C++ Worker 注册、连接及计算；R05 完整验收尚未完成，不提前标记 R06/R07 通过。

### 部署与测试执行规范

- Linux 候选底仓：PR #54、`dev/native-model-acceptance`，固定 commit `e77678421db19f4865ce512de83d0518d2118785`；该版本关联的十项云 CI 已通过，但不等于物理 LAN 验收。Windows 候选为 PR #55，部署前核对最新源码和 CI。
- 由私有仓库可信 workflow 在物理 Runner 上拉取经审查的固定源码版本；先检查 OpenBLAS 依赖，分别按目标 CPU 编译，运行 `engine/native/backend/CMakeLists.txt` 的后端测试，再分发并启动正式计算程序。不得将公开 PR 的任意代码直接交给物理 Runner 执行。禁止重复编写模拟 Worker 代替正式实现。
- 现有 LAN 入口为 `experiments/replay_qwen_native_lan.cpp`、`experiments/replay_gpt2_lan.cpp`，规划器为 `engine/native/multinode_planner.hpp`。现有协议要求认证私有 VPN；SSH 免密不等于推理认证。跨机推理前必须落实认证及防火墙，不得仅设置 VPN 声明变量绕过检查。
- 三台 Linux 的基础 FP32/AVX 已验证，两台支持 FMA3，均不支持 AVX2；实际后端仍须验证。运行时自动检测 CPU、可用内存与网络，不硬编码内存容量。模型导出可使用现有 Python 工具，正式推理保持 C++ FP32，不量化。
- LAN 测试：双向 TCP 吞吐、RTT、丢包、重传、不同消息尺寸、并发与实际激活传输；保留现有百兆网络，先用实测判断瓶颈，不预先要求购买硬件。
- 性能测试：同版本模型、相同输入和精度，对照单机与三/五节点；记录 prefill、首 token 延迟、decode tok/s、总耗时、每节点峰值 RSS、实际通信字节及耗时、CPU 利用率、数值误差和 token 一致性。至少三次重复，区分模型加载与稳态计算，记录硬件和线程配置；失败保留日志，禁止用云 CI 或合成测试冒充真机模型性能。
- 每次恢复研发先查上一批实际 Run ID、Job 与完整日志；通过则分析指标并进入下一阶段，失败则按原因修复。每次提交返回实际 commit、Run ID、状态及结果；尚未生成 Run ID 时明确说明。同步维护本首页和私有测试仓库记录。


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


### P0 算法研发：自适应 CPU 分片规划与直接通信（2026-11-29）

[PR #15](https://github.com/trade3403/gputocup/pull/15)，分支 `dev/adaptive-cpu-planner`，提交 `aeb5df9703d6b8eb9b9152e27053842726bcefa9`，待CI审查。
- `engine/cpu_planner.py`：在最多16个可执行阶段、6个异构节点范围内搜索连续 DAG 切分及节点排列；内存预算=节点容量-预留，规划上界含驻留权重、最大阶段scratch及所有关联张量；方向性网络成本含跳跃连接，优化串行延迟并以估算瓶颈服务时间作为次级目标。支持拒绝不可行方案、闲置节点。仅估算，未绑定实际模型执行器，未实现动态重调度或真实并行加速。
- `engine/tensor_transport.py`：TLS 1.3 双向CA证书验证、直连TCP、256MiB帧/256帧上限、帧期限、顺序与SHA256校验、禁止pickle。只用于授权私有网络；需配置专用CA、证书、网络，尚无真实LAN部署。原始bytes无损，无压缩，接收端仍需检查safetensors模式。
- `tests/test_adaptive_engine.py`：4个规划测试（四节点内存约束、可选最快节点、跳跃连接成本、方向性网络），5个传输测试（独立本地进程往返、超限、错序、摘要错误、缺客户端证书拒绝）；合成数据与loopback，非物理多机。CI 不下载模型，保留测试日志及8/16/32GiB示例规划。
- [Adaptive CPU planning and direct transport](https://github.com/trade3403/gputocup/actions/runs/46244214138)：completed / success

下一步：CI通过后采集真实SDXL各阶段权重、scratch峰值和耗时，接入 #14 模型执行器，进行真实直接TCP两进程验证，再用已授权物理LAN验证；进一步探索CFG正负分支并行及降低skip传输量。当前没有证明真实LAN或加速，不重复 #14 已通过的固定中转生图。PR #15未合并。


### P0 PR #16：真实 SDXL 直接通信与 CFG 流水线（2026-11-29）

[PR #16](https://github.com/trade3403/gputocup/pull/16)，分支 `dev/sdxl-direct-pipeline`，提交 `182f552287bbfd90344034a355546ddc182e31ee`，基于 #14 并集成 #15 两个模块。
- `experiments/sdxl_direct.py`：真实 SDXL 固定 down/mid 和 up/output 常驻分片、20 Euler steps、40次 FP32 条件预测、1024px VAE；直接 TLS 1.3 TCP safetensors，严格张量键、形状、dtype、有限值检查；A 的正条件 down 与 B 的负条件 up 允许重叠，先接收负预测再发送第二大帧避免循环背压。每个角色记录权重、RSS、阶段耗时、收发量和等待时间。真实阶段统计馈入 #15 规划器，但内存 scratch 采用 RSS 启发式估计，节点预算及链路为假设，不是任意分片自动执行。
- `.github/workflows/sdxl-direct.yml`：同一4 vCPU runner 上两个各2线程的进程，临时测试CA及证书仅绑定 loopback；严验最终图像/latent 与 #6 基线（4线程）相等，失败保留产物，不降低标准。两个进程并行不代表物理双机，未测同配置串行对照，不宣称加速。新增591行、4个文件；未合并。
- [SDXL direct TCP pipeline and measured profiling](https://github.com/trade3403/gputocup/actions/runs/46244582393)：in_progress
- [CPU distributed smoke](https://github.com/trade3403/gputocup/actions/runs/46244582375)：completed / success

下一步：先检查 #16 CI，处理真实模型接入的报错及严格精度；同线程同主机配置串行与流水线 A/B 对照，随后授权局域网双机实测，再做多节点执行器和低通信量分片。保留 #15 9/9 成功结论，8MiB 本地TLS往返0.045125s，不推算物理LAN带宽。其他模型任务独立，不重复启动。


### P0 PR #17：无损分块通信编码实验（2026-11-29 09:02 UTC 附近）

- [PR #17](https://github.com/trade3403/gputocup/pull/17)，分支 `dev/lossless-chunk-codec`，基于未合并的 #15，提交 `684296bbcbe8f92a2b8b1062e12eae2be7509e3e`。Draft，4文件、222新增行。
- `engine/lossless_chunk_codec.py`：1 MiB独立块、zlib level 1 无损编码候选，基于假设链路吞吐和解码速度、实测单块压缩耗时估算是否采用压缩，否则回退原始字节。每块包含原始长度及SHA256；限制解压输出、拒绝损坏/截断/尾随数据。不改动FP32张量值，不启用量化。每块尝试压缩的CPU成本即使回退也已发生；原始回退仍有41字节块头开销。
- `tests/test_lossless_chunk_codec.py` 8项测试，涵盖精确往返、不可压缩回退、快链路回退、多块、损坏、解压膨胀、尾随流、非法参数。`experiments/benchmark_lossless_codec.py` 以合成零值/高斯FP32/稀疏FP32/随机字节各1MiB测本地编解码时间，分别估算100Mbps/1Gbps/10Gbps下通信成本。不是实际网络测量，不是实际SDXL activation。
- [CI 46245351442](https://github.com/trade3403/gputocup/actions/runs/46245351442)：首次查询 queued，尚无测试结果。不下载模型；独立轻量CI，不重复启动高负载任务。未接入 Channel 或 SDXL，现有帧数上限不适用于直接把40次约108MB请求拆成1MiB独立Channel帧；须先设计有界消息重组/帧计数与总量限制、实际activation采样、测量解码与链路速度，再做真实FP32严格对照。不能把合成压缩率当作实际SDXL减流量或加速。
- #16 [CI 46244582393](https://github.com/trade3403/gputocup/actions/runs/46244582393) 最新查询 direct=in_progress，已完成环境安装，正在执行20步直接流水线；严格验收未执行。#15/#16仍为Draft，未合并。
- #11 [CI 46237774372](https://github.com/trade3403/gputocup/actions/runs/46237774372)：Z-Image 与 LTX仍运行中，旧FLUX失败（已有独立修复成功 #13，不重跑）。#5 [CI 46236786388](https://github.com/trade3403/gputocup/actions/runs/46236786388)：Wan 17/81帧仍运行中。
- 接续优先：查 #16 最终报告与严格验收，若失败按日志修复；若成功做同一主机/线程/模型串行与流水线A/B。检查 #17 轻量CI和真实报告；再设计自适应跳过不可压缩块试验、实际activation成本评估、消息级流控，以及V2真实节点资源探测。未配置物理LAN。


#### #17 实际CI结果

[CI 46245351442](https://github.com/trade3403/gputocup/actions/runs/46245351442) 已完成 success，8/8 unittest 通过（0.084s），12组合成数据测试全部字节完全相同。报告 [lossless-codec-results](https://github.com/trade3403/gputocup/actions/runs/46245351442/artifacts/15303841792)。每组8次1MiB，本地实际编解码耗时加假设链路传输时间，非真实网络实测；对照仅原始网络估计，不含原始协议CPU成本。

| 数据 | 假设链路 | 编码后/原始字节 | 原始网络估计 s | 编解码+网络估计 s |
|---|---|---:|---:|---:|
| zero FP32 | 100Mbps | 0.4422% | 0.671089 | 0.031987 |
| sparse FP32 | 100Mbps | 15.1679% | 0.671089 | 0.170055 |
| Gaussian FP32 | 100Mbps | 100.0039% | 0.671089 | 0.942836 |
| random bytes | 100Mbps | 100.0039% | 0.671089 | 0.864639 |
| zero FP32 | 1Gbps | 0.4422% | 0.067109 | 0.028746 |
| Gaussian FP32 | 1Gbps | 100.0039% | 0.067109 | 0.335002 |

10Gbps假设下所有数据均回退raw，但已付出压缩试算成本。实际结论：稀疏/重复数据可能受益，普通高斯FP32与不可压缩字节的压缩试算显著拖慢，现版本不可直接作为生产默认。下一步需要在试算前使用低成本采样/历史每张量统计跳过不利压缩，测真实activation与有界消息传输协议，继续严格精度对照。未测真实SDXL减流量与实际LAN性能，不宣称加速。#17未合并。


### Z-Image Turbo 6B 实测完成（2026-11-29 09:02 UTC）

[CI 46237774372](https://github.com/trade3403/gputocup/actions/runs/46237774372) 的 Z-Image job 成功：stable-diffusion.cpp，1024×1024，8步，CFG1，seed42，4 CPU线程，扩散模型及 Qwen3-4B 文本编码器 Q8_0，VAE tiling。生成进程 5287.19824229s（约88分07秒），采样4714.53s，峰值子进程RSS 11252208 KiB（约10.73 GiB），总实验5312.846s。[原图和报告](https://github.com/trade3403/gputocup/actions/runs/46237774372/artifacts/15303243375)。未进行视觉验收、8GiB硬限制或分布式适配；不同模型、精度、采样及环境，不能推导普遍速度或质量优劣。无需重复此实验。最新查询 #16 direct、LTX-Video、Wan 17帧及81帧仍在运行；旧FLUX失败已由独立修复版成功解决，不重跑。


### PR #18：Distributed Llama 固定拓扑内存准入（2026-11-29 09:18 UTC）

[PR #18](https://github.com/trade3403/gputocup/pull/18)，分支 `dev/llama-resource-admission`，基于 #15，提交 `c2be1fb23c8f23fad44d00d5f4eebedac80a2260`，Draft，3文件152行。新增 `engine/llama_admission.py`、8项测试和独立轻量CI。复用 #8 Qwen3 8B Q40/Q80（revision 7b2f791eaf024e48e1289f38ffc5162672ffeb35，512上下文/64 steps）真实采样峰值 RSS：单 root 13236132 KiB，双进程 root 11328648 KiB、worker 2285016 KiB；固定角色分配，不把张量并行误作连续DAG切分。根据调用方提供的可用内存减预留，默认额外20%经验余量（非实测上界），选择不同节点、最大化最低剩余内存，拒绝不合预算的组合。

[CI 46246730109](https://github.com/trade3403/gputocup/actions/runs/46246730109) success，8/8 unittest 通过，[报告](https://github.com/trade3403/gputocup/actions/runs/46246730109/artifacts/15304700362)。默认余量下 split 主/辅需求估计 13920642663 / 2807827661 bytes；两个8GiB被拒绝，8/16GiB（各预留2GiB）单测选择16主8辅；8/16/32GiB（各预留2GiB）示例选择32主16辅，4种可行候选。优先余量而非吞吐，尚不使用真实节点探测、CPU测速或网络成本。未修改/执行上游推理、未下载模型、未验证实际8GB限制或FP32精度、未实现动态权重分片。下一步分析主节点加载峰值、接入节点真实资源探测、固定版本执行器及授权网络，按同模型同精度比较。核心 #16、LTX 和 Wan 两任务在本轮初查仍运行，未重复启动；#17通信V2仍待开发，核心优先级不变。


### 开源竞争对照与 #16 精度验收（2026-11-29 09:25 UTC）

- #16 [CI 46244582393](https://github.com/trade3403/gputocup/actions/runs/46244582393) 已完成20步、40次FP32 UNet预测和1024px VAE解码，最终严格一致性断言失败；不是生成失败或OOM。pixel_exact=false、latent_exact=false，pixel_max_abs=1/255（原报告8-bit单位为1），pixel_mae=0.0024035771687825522（8-bit单位），PSNR=74.32222290804978 dB；latent_max_abs=0.002540767192840576，latent_mae=1.3667137977790844e-5。主/辅峰值RSS 5513088/3617172 KiB（约5.26/3.45 GiB）；主节点总1573.497179943s，辅1512.701113704s，去噪wall 1485.737629552s；down/up累计937.666873122/1139.033614856s。请求4324636800、响应10489280 bytes。[保留原图、报告、对照](https://github.com/trade3403/gputocup/actions/runs/46244582393/artifacts/15304217041)。同一Runner两个2线程进程；旧基准4线程，差异根因未确认。下一步匹配CPU、线程、依赖、模型和执行模式，先短程定位首次数值差异，再做完整同配置串行/流水线对照，禁止放宽严格验收。不宣称物理LAN或加速。
- 建立六类竞争对照：stable-diffusion.cpp（CPU生图）与 Distributed Llama（CPU LLM推理）已完成独立基准；llama.cpp RPC（跨节点计算）、Petals（跨节点模型分层）、DeepSpeed（训练及内存优化）尚未测试；PyTorch Gloo 已完成基础数值验证，尚缺同条件通信性能对照。各领域独立比较，不混合排名。统一可匹配的模型、权重/计算精度、CPU总线程、节点数、内存约束、网络、提示词/seed及质量指标；无法匹配的配置明确标注。仅在确认证据后考虑复用对应组件，不默认全部集成。
- [PR #19](https://github.com/trade3403/gputocup/pull/19)，分支 `dev/gloo-transport-benchmark`，基于 #15，提交 `c64a92e279ef2877bf328257635eb50591e00f13`，Draft，2文件203行。新增 `experiments/benchmark_gloo_transport.py` 和独立CI，同一Runner两进程、相同确定性uint8字节负载（1KiB/1MiB/8MiB/32MiB），每组2次预热5次测量，两轮反转协议测试顺序；逐次验证完全一致。测量Gloo P2P与自主mTLS+SHA256的RTT、有效双向负载吞吐。Gloo预分配接收buffer，无等价TLS/帧SHA256；自主Channel包含分配/认证加密/完整性成本，握手不计入计时。不可将差值纯归因于算法；未测真实LAN、集体通信或真实模型端到端速度。[CI 46247346970](https://github.com/trade3403/gputocup/actions/runs/46247346970) 首查queued，未取得性能结果。没有新模型下载或高负载生成任务。
- LTX及Wan 17/81帧本轮初查仍运行，不重跑。后续 llama.cpp RPC 必须仅绑定授权私有网络/loopback；Petals 先验证本地CPU支持和私有拓扑，禁止使用未经授权的公网节点；DeepSpeed 先核实CPU优化器与分片能力。#16严格精度修复仍为P0。


### #19 Gloo通信竞争实测结果

[CI 46247346970](https://github.com/trade3403/gputocup/actions/runs/46247346970) completed/success；[原始报告](https://github.com/trade3403/gputocup/actions/runs/46247346970/artifacts/15304682104)。两轮反序、每组5次正式测量，全部80次正式往返及预热字节一致。各轮中位RTT范围（ms）：

| 每方向负载 | Gloo uint8 | 自主mTLS+SHA256 |
|---|---:|---:|
| 1 KiB | 0.061769–0.086417 | 81.975105–82.020822 |
| 1 MiB | 0.440529–0.539424 | 3.453538–3.634201 |
| 8 MiB | 2.870697–3.563045 | 28.980242–29.727182 |
| 32 MiB | 15.896845–18.058396 | 130.217028–135.322044 |

8MiB有效往返负载吞吐 Gloo 4490.54–5573.56 MiB/s，自主538.23–552.10 MiB/s。Gloo明显快，但本地loopback、接收缓冲预分配、没有等价TLS和帧SHA256；自主包含上述成本，不能归结为相同安全条件下算法差距或真实LAN带宽。1KiB约82ms异常稳定，优先检查 TCP_NODELAY/Nagle、延迟ACK、header/payload分次写入及TLS记录开销，做独立A/B定位，不预断根因。大包进一步拆分分配/复制/哈希/TLS成本。#19仍为Draft。当前 #16 精度验收失败待修复，LTX和Wan 17/81帧仍运行；#17/#18通过。不重复启动视频任务。


### PR #20：第二轮通信竞争与TLS小包延迟定位（2026-11-29）

[PR #20](https://github.com/trade3403/gputocup/pull/20)，分支 `dev/transport-round2`，基于 #19，提交 `05846a14117960b45962ab39286fcad85f6daf7c`，Draft，3文件278行。新增 `experiments/benchmark_transport_round2.py`、`experiments/benchmark_mpi_transport.c` 和独立workflow。五组：Gloo、原始mTLS（明确关闭TCP_NODELAY）、优化mTLS（两端启用TCP_NODELAY）、Open MPI OB1 TCP、MPI UCX PML TCP。1KiB/1MiB/8MiB/32MiB，2预热5测量，两轮组内反序；全部往返必须字节一致。TLS A/B保留认证、加密、SHA256与原始Channel分配，不修改生产代码；MPI/UCX强制TCP loopback，不使用共享内存捷径，若UCX PML不可用则明确失败，不默默回退。MPI/UCX是C预分配buffer及另一确定性随机字节发生器，与Python/Gloo比较存在实现差异；未做安全等价、CPU占用/RSS、物理LAN或真实模型端到端验证。本轮不下载模型。

[CI 46248723437](https://github.com/trade3403/gputocup/actions/runs/46248723437) 最新查询 in_progress，安装CPU/MPI环境中，暂无结果。#16严格精度验收仍失败待定位；LTX与Wan 17/81帧初查仍运行，不重跑。下一步读取#20实测结果，若NODELAY有效则独立回归后接入安全通信，再研究Gloo低复制适配、真实资源探测、同配置SDXL精度定位；MPI/UCX仅作候选，不提前选定生产后端。


### #20 第二轮通信对照实测完成

[CI 46248723437](https://github.com/trade3403/gputocup/actions/runs/46248723437) success，[完整报告](https://github.com/trade3403/gputocup/actions/runs/46248723437/artifacts/15304844372)。5种方案、4种消息大小、两轮每组5次正式往返，200次正式往返字节完全一致。第一轮中位RTT（ms）：

| 每方向负载 | 原始mTLS | mTLS NODELAY | Gloo | MPI TCP | MPI UCX TCP |
|---|---:|---:|---:|---:|---:|
| 1 KiB | 81.964034 | 0.065900 | 0.059407 | 0.007210 | 0.008037 |
| 1 MiB | 3.408826 | 3.477105 | 0.482955 | 0.357111 | 1.132063 |
| 8 MiB | 28.144906 | 28.650744 | 2.643323 | 2.413222 | 9.078844 |
| 32 MiB | 131.435733 | 132.690614 | 12.809416 | 10.376629 | 37.925950 |

第二轮1KiB TLS control=81.996772ms、NODELAY=0.056587ms；双端NODELAY消除本实验小包异常，改善约1244–1449倍，保留TLS与SHA256。未改善大块吞吐（8MiB第一轮558.45 MiB/s vs Gloo6052.99、MPI TCP6630.14、MPI UCX TCP1762.34；第二轮MPI TCP6907.61、Gloo5548.48）。MPI TCP在本次测试最快，UCX TCP大块慢于Gloo。仅同Runner loopback，MPI C预分配与其他后端不等价，Gloo/MPI/UCX无等价TLS认证及哈希；不能据此推导物理LAN、CPU/RSS或端到端性能。建议独立提交NODELAY安全回归，Gloo作为PyTorch首选实验后端、MPI TCP保留候选；真实局域网及安全等价对照后再定默认。#20未合并。当前LTX、Wan 17/81帧仍运行，#16精度验收仍待修复。


### PR #21：第三轮通信优化：安全接收缓冲区复用（2026-11-29）

[PR #21](https://github.com/trade3403/gputocup/pull/21)，分支 `dev/transport-round3`，基于 #20，提交 `3949000892e0d9f95be5efbf7dac7e8479fb3fdd`，Draft，4文件286行。新增可选 `engine/tensor_transport_reuse.py` 的 ReuseChannel：启用 TCP_NODELAY、保持原CPU1帧、mTLS和SHA256；receive_into 使用调用方预分配连续可写缓冲区，容量/帧序号/摘要不合法即关闭连接；返回共享内存视图，调用方必须等待校验成功后读取且消费者结束后才可复用。不是内核零复制，不改变原Channel或SDXL生产执行器。新增互操作、只读参数、容量不足和摘要错误测试，并继承原传输安全回归。

实验同一Runner、两种方案均启用NODELAY且相同认证/哈希，比较每帧分配 vs 缓冲区复用，独立进程对、每组2预热5计时、两轮反序，1KiB/1MiB/8MiB/32MiB/108115920 bytes（最后为SDXL实测请求尺寸的合成数据，不是真实activation）。逐次字节一致，记录RTT/吞吐/双角色进程CPU时间与峰值RSS，CPU含预热校验，RSS含进程启动/缓冲/数据准备。没有真实模型下载、异步流水线、多通道、物理LAN或Gloo/MPI新同机复测；后者沿用#20历史基准而不宣称严格同次比较。

[CI 46249239406](https://github.com/trade3403/gputocup/actions/runs/46249239406) 初查in_progress，暂无结论。下一步取实际报告，若收益有限则拆分TLS/哈希/复制成本；验证有界异步缓冲池与Gloo/MPI适配、无损压缩V2及#16精度定位。#20通过，#16严格验收待修复；LTX、Wan17/81帧初查仍运行，不重复提交大型模型。


### #21 第三轮安全缓冲区复用实测完成

[CI 46249239406](https://github.com/trade3403/gputocup/actions/runs/46249239406) completed/success，14项unittest通过（7.602s，包含继承及原始测试），100次正式往返及预热全部字节一致。[原始报告](https://github.com/trade3403/gputocup/actions/runs/46249239406/artifacts/15304489159)。两轮中位RTT范围（ms）：

| 每方向负载 | 每帧分配 | 缓冲区复用 |
|---|---:|---:|
| 1 KiB | 0.055759–0.064088 | 0.054730–0.066498 |
| 1 MiB | 3.164938–3.486171 | 3.406012–3.436418 |
| 8 MiB | 26.882955–28.289984 | 28.207828–28.542698 |
| 32 MiB | 133.329514–135.402965 | 107.658751–107.696567 |
| 108115920 bytes | 417.426884–423.064398 | 339.447609–345.553639 |

SDXL请求尺寸第一/二轮有效往返吞吐分别487.43→596.77、494.01→607.50 MiB/s（约22.4%–23.0%提升，RTT约18.3%–18.7%降低）。32MiB同样稳定改善，8MiB及以下未见稳定提速。108115920 bytes主进程峰值RSS约230MiB、辅约127MiB，分配/复用差异很小；无峰值内存下降证据。第一轮该尺寸主/辅进程CPU时间（含7次往返、预热与校验）分别1.851/1.771s→2.663/1.490s，第二轮1.822/1.725s→2.650/1.439s；复用主进程CPU增加，比较受 memoryview 与 bytearray 相等性校验实现不同影响，不能据此断言协议本身CPU成本增加或减少。后续统一校验路径、单独记录传输及校验CPU、测有界异步/双缓冲及真实activation，保留认证与完整性，不提前设为默认。仅本地合成负载；不是物理LAN、实际SDXL提速或内核零复制。#21仍未合并，#16严格精度验收待修复；LTX、Wan17/81帧最新查询仍运行。


### PR #22：第四轮通信优化：开源机制参考与有界异步流水线（2026-11-29）

[PR #22](https://github.com/trade3403/gputocup/pull/22)，分支 `dev/transport-round4`，基于 #21，提交 `6fce20dcc0e871842ba18f1ea217513f72466083`，Draft，5文件288行。[源码研究笔记](https://github.com/trade3403/gputocup/blob/dev/transport-round4/docs/transport-round4-upstream.md) 记录实际读取的Gloo TCP pair、Open MPI reduce、UCX endpoint源码blob标识。借鉴Gloo事件驱动I/O所有权、MPI有限未完成请求窗口、UCX基于成本的协议选择；独立Python实现，不复制上游代码，不实现实际UCX rendezvous/writev/multi-rail。

新增 `engine/transport_pipeline.py`：单I/O执行线程顺序交换、1/2个不可变payload在途窗口、按接收缓冲加发送payload预算准入、基于计算/通信耗时与预算建议流水线深度，异常时停止后续交换。预算不含TLS/Python/模型/producer额外scratch；不等于进程内存硬限制。使用#21 ReuseChannel保持mTLS与SHA256；同步/异步均以hmac.compare_digest校验。CI 1KiB/8MiB/108115920 bytes合成独立SHAKE计算+echo，2轮反序，每组2预热6测量，记录wall、CPU、RSS与理论深度选择；不是实际模型计算或物理LAN，未部署生产。5项新增测试及14项原有回归。[CI 46249716354](https://github.com/trade3403/gputocup/actions/runs/46249716354) 初查in_progress，暂无性能结论。LTX、Wan17/81帧仍运行，#16严格精度失败仍待修复。下一步取CI报告，确认收益/额外内存/误差，再决定是否在真实模型中使用；多通道和无损压缩V2仍待研发。


### #22 第四轮有界异步流水线实测完成

[CI 46249716354](https://github.com/trade3403/gputocup/actions/runs/46249716354) completed/success，新增5/5测试（0.007s）及原安全/复用14/14测试（12.186s）全部通过；12组、72次正式交换及24次预热全部字节一致。[原始报告](https://github.com/trade3403/gputocup/actions/runs/46249716354/artifacts/15305402260)。

每组6次独立合成SHAKE计算+TLS往返总wall（ms）：

| 每方向负载 | 第1轮同步 | 第1轮异步 | 第2轮同步 | 第2轮异步 |
|---|---:|---:|---:|---:|
| 1 KiB | 0.876829 | 1.901325 | 0.892579 | 1.931551 |
| 8 MiB | 365.299672 | 359.737619 | 366.335143 | 348.704168 |
| 108115920 bytes | 4971.652977 | 4909.100914 | 4973.177849 | 5017.630205 |

8MiB总wall降低约1.52%–4.81%；SDXL请求尺寸第一轮降低1.26%、第二轮增加0.89%，没有稳定提速；1KiB异步耗时约2.17倍。SDXL请求尺寸主进程峰值RSS同步236228–236268 KiB、异步341716–341932 KiB（增加约103MiB）；8MiB增加约8MiB。大包第一轮client CPU 4.139673→4.150860s，第二轮4.153697→4.212932s。合成负载下异步通信和计算争用资源，exchange累计时间变长；根因尚需分项验证。当前启发式choose_depth建议8MiB与大包都用深度2，但大包收益不稳定，不能设为默认；应加入实际成对校准、最小收益门槛及内存代价，默认同步。下一步优先研究#17无损压缩V2的低成本采样/早期拒绝、实测编解码成本，和真实activation的可压缩性；继续研究MPI/Gloo直接张量路径，不能把合成实验结论当真实模型或LAN结论。#22未合并，#16严格精度待修复；LTX、Wan17/81帧最新查询仍运行。


### PR #23：第五轮通信优化——自适应无损压缩V2（2026-11-29）

[PR #23](https://github.com/trade3403/gputocup/pull/23)，分支 `dev/codec-v2-adaptive-sampling`，基于 #17，提交 `643241f576d99ddd2213fd0b8e0b825fe308e5e3`，Draft，5文件226行。实际读取LZ4 `lib/lz4.c`（blob 220f2aaf83c5d3ad0b444f11f521adaa25859d09）的跳跃搜索机制，借鉴减少不可压缩输入的无效处理；独立zlib实现，未复制LZ4源码，zstd源码读取失败。[研究笔记](https://github.com/trade3403/gputocup/blob/dev/codec-v2-adaptive-sampling/docs/transport-round5-upstream.md)。新增四处分散4KiB采样、98%采样比率阈值、10%成本余量和解压成本下界提前拒绝；保留V1帧格式、SHA256、有界解码及完整试算后的收益判断。参数为实验启发式，可能漏掉远距离重复或局部可压缩区域，不改变原始字节。

[CI 46250033279](https://github.com/trade3403/gputocup/actions/runs/46250033279) 首查in_progress；原V1 8项+V2 7项回归；raw/V1/V2三组、6种合成1MiB数据、100Mbps/1Gbps/10Gbps假设链路、两轮反序每组5次，总540次正式编码/解码；实测本机编解码，校准解压速度，网络耗时仍是估算。尚未接入Channel或SDXL，不宣称实际LAN或模型加速。下一步取报告，分析误拒绝及CPU成本、真实activation，按收益选择后端。#16严格精度失败仍待修复。LTX-Video 2B [CI 46237774372](https://github.com/trade3403/gputocup/actions/runs/46237774372) job141267503512 已失败，日志显示145分钟timeout退出码124，非已证实OOM；不重复启动原长任务，先诊断。Wan17/81帧最近查询仍运行，旧FLUX失败已有修复版成功。


### #23 第五轮无损压缩V2实测完成

[CI 46250033279](https://github.com/trade3403/gputocup/actions/runs/46250033279) completed/success，V1 8/8及V2 7/7共15项测试通过；108组540次编码/解码全部字节一致。[报告](https://github.com/trade3403/gputocup/actions/runs/46250033279/artifacts/15305362941)。本机校准zlib解压估计208833380 B/s。V1的180次整块试算降为V2的40次（减少77.8%），本次两轮V1/V2压缩选择一致。第一轮每组5MiB，1Gbps假设链路，raw/V1/V2含编解码与估算传输耗时（s）：Gaussian FP32 0.048149/0.172082/0.049696；random bytes 0.048135/0.134999/0.049232；zero FP32 0.048196/0.014443/0.014598。100Mbps假设链路下zero/sparse/mixed_half V2传输字节23185/795235/2450225，对应原始5242880 bytes；V2总估计耗时0.016406/0.097998/0.281457s，raw约0.426s。10Gbps假设链路全部提前跳过压缩。V2主要减少无效试算，不提高已压缩数据的压缩率；有收益数据上采样存在额外开销，样本可能漏掉其他分布的收益。仅合成数据及网络估算，不是LAN实测；未接入Channel，不宣称SDXL加速。#23仍Draft。下一步优先真实activation采样、字节分平面/可逆重排及LZ4/Zstd候选实测，再设计有界消息封装和MPI/Gloo直接张量路径；#16精度验收待修复，LTX超时待诊断，Wan17/81帧初查运行中。


### PR #24：第六轮通信优化——TLS与SHA256成本拆解（2026-11-29）

[PR #24](https://github.com/trade3403/gputocup/pull/24)，分支 `dev/transport-security-cost`，基于 #21，提交 `11f0e27f801389d74c8ce950b32368589d07c1f1`，Draft，2文件229行。新增独立实验TCP、TCP+SHA256、mTLS、mTLS+SHA256四组，均相同CPU1帧头、NODELAY、预分配接收缓冲、确定性合成字节，1KiB/1MiB/8MiB/32MiB/108115920 bytes，两轮反序，每组2预热5计时（200次正式往返），精确校验统一在计时之外；记录RTT、吞吐、双方进程CPU、RSS、TLS密码套件，握手不计入。明文连接硬限制127.0.0.1，无生产明文后端，不修改既有安全传输。TLS自带认证加密及传输完整性；无密钥SHA256不等于身份认证。不能视普通LAN为安全，未来仅经授权的可信隔离网络可显式选择明文Gloo/MPI/TCP，默认安全后端不变；物理LAN尚未配置。与历史MPI/Gloo不同运行，不能据此直接归因全部性能差距。[CI 46250346777](https://github.com/trade3403/gputocup/actions/runs/46250346777) 首查in_progress，暂无性能结果。下一步读取四组对照，分解安全开销后再确定后端。#23已成功；#16严格精度待修复；LTX超时，Wan17/81帧初查仍运行。


### #24 第六轮安全通信成本拆解实测完成

[CI 46250346777](https://github.com/trade3403/gputocup/actions/runs/46250346777) completed/success，14项回归全部通过（8.026s），40组200次正式往返全部字节一致。[报告](https://github.com/trade3403/gputocup/actions/runs/46250346777/artifacts/15306046266)。TLS套件 TLS_AES_256_GCM_SHA384，握手排除。第一轮双向有效吞吐 MiB/s：

| 每方向负载 | TCP | TCP+SHA256 | TLS | TLS+SHA256 |
|---|---:|---:|---:|---:|
| 1KiB | 61.82 | 70.31 | 31.48 | 27.67 |
| 1MiB | 4948.22 | 737.99 | 2205.02 | 591.94 |
| 8MiB | 5653.06 | 737.62 | 2313.26 | 611.51 |
| 32MiB | 5356.24 | 702.91 | 2263.12 | 598.57 |
| 108115920 bytes | 4729.46 | 691.69 | 2228.38 | 603.52 |

第二轮8MiB分别5684.90/722.24/2202.98/623.86 MiB/s；108115920 bytes分别4852.35/693.81/2108.84/605.24。8MiB第一轮仅去额外SHA256而保留TLS提升约3.78倍，仅去TLS而保留SHA256提升约1.21倍，二者均去约9.24倍。说明本实现对每帧重复完整SHA256扫描是大包主要瓶颈之一，TLS亦有成本；不能直接推广到其他CPU或真实LAN。108115920 bytes第一轮两进程累计CPU时间（5次正式往返，不含客户端额外字节比较）分别0.406677/1.701799/0.865755/2.071107秒；RSS差异小。建议优先设计显式版本化的TLS-only帧模式（保留TLS认证加密、帧序号和长度校验，独立端到端摘要需求另行评估，禁止自动降级）；可信隔离网络实验可继续直接TCP/Gloo/MPI同次对照。原生产安全后端未改变，明文仅127.0.0.1，尚无真实局域网实测或模型加速证明。#24仍Draft。Wan17/81帧初查运行中，LTX超时、#16严格精度待修复。


### 核心架构决策与 PR #25：第七轮 C++ 原生通信（2026-11-29）

用户明确要求核心引擎必须使用 C++。后续高性能通信、内存、调度、计算关键路径以 C++ 为目标；Python 保留模型适配、接口及实验控制，不宣称此前 Python 原型已经全部迁移。首个实现采用 C++17/Linux POSIX API。[PR #25](https://github.com/trade3403/gputocup/pull/25)，分支 `dev/native-cpp-transport`，基于 #24，提交 `0d74540f5e8c20c869bf37b5b0fe85c58cf2574b`，Draft，5文件317行。新增 `engine/native/loopback_channel.hpp`：调用方缓冲区、CPU1固定帧、序号及大小限制、TCP_NODELAY、poll绝对帧期限、部分读写与失败关闭、分块send与sendmsg聚集发送A/B；仅IPv4 127.0.0.1，不提供生产明文后端、不含认证或加密、不等于内核零复制。参考 Gloo 的聚集I/O机制，独立实现。

[CI 46250872385](https://github.com/trade3403/gputocup/actions/runs/46250872385) 首查in_progress。C++17编译开启-Wall -Wextra -Werror；测试帧编码、非法帧、大小、非回环连接及截断读取；同一Runner上 C++ chunk、C++ gather、Python TCP、Gloo、MPI TCP 两轮反序，2预热5计时，四种共同尺寸1KiB/1MiB/8MiB/32MiB，C++和Python另测108115920 bytes。比较吞吐、RTT及数据一致性；C++和Python记录客户端CPU与RSS，MPI/Gloo已有基准并不完全同帧或相同CPU计量，报告明确差异，不宣称绝对公平或真实LAN。待CI结果再确定是否迁移到模型执行器、增加C++安全后端及跨平台支持。原有安全后端保持不变。


### #25 第七轮 C++ 原生通信实测完成

[CI 46250872385](https://github.com/trade3403/gputocup/actions/runs/46250872385) completed/success，C++17编译及单元测试通过，46组230次正式往返全部字节一致。[报告](https://github.com/trade3403/gputocup/actions/runs/46250872385/artifacts/15306081395)。同Runner两轮反序，无加密，双向有效吞吐量 MiB/s（第一轮/第二轮）：

| 每方向负载 | C++ chunk | C++ gather | Python TCP | Gloo | MPI TCP |
|---|---:|---:|---:|---:|---:|
| 1KiB | 46.36/45.41 | 48.46/41.56 | 18.93/19.50 | 13.29/12.55 | 99.87/132.44 |
| 1MiB | 4228.50/3191.95 | 4719.66/4311.52 | 3672.93/4208.27 | 3126.16/3640.78 | 3825.31/4422.01 |
| 8MiB | 4898.17/5023.42 | 5057.19/5182.67 | 4197.08/4757.00 | 3982.93/3458.38 | 4669.55/5435.44 |
| 32MiB | 3212.95/4792.37 | 4846.60/4977.61 | 3620.20/3237.90 | 2630.46/2867.21 | 5326.78/5150.43 |
| 108115920 bytes | 4924.87/4646.57 | 4655.32/4884.59 | 3345.02/3211.24 | 未测 | 未测 |

8MiB gather两轮均超过本轮Gloo（约27.0%/49.9%），MPI第一轮低于gather、第二轮高于gather，不能宣称全面超过MPI。32MiB MPI仍领先；103.1MiB C++ gather比Python快约39.2%/52.1%。该尺寸客户端RSS C++ gather约208.8MiB vs Python约471.6/471.5MiB，但Python控制脚本额外导入PyTorch/Gloo且进程基线不同，不能将全部差异归因语言或通信算法。数据生成、校验细节、协议头、计时及CPU记录方式不完全相同；同机而非物理LAN，Python Gloo调用层不等于纯C++ Gloo，均未证明实际模型提速。#25仍Draft，原安全后端未替换。下一步优化原生C++小包RTT与大包系统调用/缓冲区，并引入无PyTorch的Python基准、纯C++ Gloo基准、实际张量直传及安全后端；不重复启动已有模型CI。Wan17/81帧当前仍运行，LTX超时、#16精度待修复。


### PR #26：第八轮 C++ 按需等待与系统调用优化（2026-11-29）

[PR #26](https://github.com/trade3403/gputocup/pull/26)，分支 `dev/native-ready-first`，基于 #25，提交 `0b771b67e8d6942e08b8f4fc7aea56febbce52f2`，Draft，4文件266行。实际读取 [Open MPI TCP frag](https://github.com/open-mpi/ompi/blob/main/opal/mca/btl/tcp/btl_tcp_frag.c) blob a76acfd043bb93057084d7f4479aa7c642ade3b2 和 [Gloo TCP pair](https://github.com/pytorch/gloo/blob/main/gloo/transport/tcp/pair.cc) blob 981ec9d8bbf4dd411f2bebd334129f19413106e3，借鉴非阻塞尝试、EAGAIN处理和部分iovec推进，独立C++17实现 `engine/native/ready_channel.hpp`。同一类对照每次先poll与先尝试I/O、遇EAGAIN再poll，保持相同sendmsg、1MiB接收分块、CPU1帧、序号/长度校验和绝对期限，失败shutdown，禁复制通道。客户端计数为wait helper调用、recv/sendmsg尝试与would-block次数，不是完整内核syscall tracing。测试双模式互操作、受限发送缓冲部分写、超时失败关闭、非法序号、截断。

[CI 46251332345](https://github.com/trade3403/gputocup/actions/runs/46251332345) 首查in_progress；7种尺寸64B/1KiB/16KiB/1MiB/8MiB/32MiB/108115920B，2预热15计时、两轮反序，共420次正式往返，输出RTT、吞吐、CPU、RSS和调用计数。只做匹配的C++ A/B，不直接进行张量绑定、真实LAN、多通道、纯C++ Gloo或MPI新对照。仍限制127.0.0.1且无加密；不修改生产后端。由于#25 workflow路径过滤包含engine/native/**，本PR同时自动触发[旧第七轮回归CI 46251332260](https://github.com/trade3403/gputocup/actions/runs/46251332260)，非主动重复提交；现有连接器无取消动作，后续需收窄旧workflow路径，避免额外Runner占用。Wan17/81帧最近查询仍运行；#16严格精度问题仍待修复。下一步取真实报告后选择策略，继续C++张量传输、MPI小包基准与安全后端。


### #26 第八轮 C++ 按需等待实验完成

[CI 46251332345](https://github.com/trade3403/gputocup/actions/runs/46251332345) completed/success，C++编译、原回归及新增互操作/部分写/超时/非法序号/截断测试通过；28组420次正式往返全部字节一致。[报告](https://github.com/trade3403/gputocup/actions/runs/46251332345/artifacts/15306091829)。

两轮中位RTT（微秒，poll-first → I/O-first）：
| 每方向负载 | 第一轮 | 第二轮 |
|---|---:|---:|
| 64B | 28.817 → 27.938 | 29.523 → 31.632 |
| 1KiB | 33.141 → 32.963 | 30.090 → 32.312 |
| 16KiB | 33.805 → 35.918 | 33.719 → 35.112 |
| 1MiB | 536.533 → 548.925 | 377.081 → 413.336 |
| 8MiB | 3216.285 → 3215.467 | 3037.927 → 3328.841 |
| 32MiB | 14106.830 → 13615.871 | 13720.168 → 13890.622 |
| 108115920B | 43676.379 → 43200.728 | 44810.858 → 43984.324 |

最大包两轮吞吐4721.43→4773.41、4601.89→4688.37 MiB/s，小幅提高1.1%–1.9%；客户端等待helper调用22695→4223、22903→3649（减少81.4%–84.1%），但recv/sendmsg尝试增加。该尺寸客户端CPU第一轮0.6272→0.6414s、第二轮0.6414→0.6235s，无稳定改善；小包与其他尺寸无稳定收益，不能默认替换。RSS无实质变化。计数非完整内核syscall跟踪，仅同机明文合成数据。下一轮优先减少大量短recv（测试接收缓冲和读取策略的受控A/B），引入C++真实张量直传与跨机受控验证；不把MPI历史结果当本轮直接对照。#26仍Draft。旧#25回归因宽泛path自动触发，后续收窄过滤，避免重复占用Runner。


### PR #27：第九轮 C++ 接收聚合及缓冲区优化（2026-11-29）

[PR #27](https://github.com/trade3403/gputocup/pull/27)，分支 `dev/native-recv-batching`，基于 #26，提交 `e29770a92204f39270198f992d78761111af0f33`，Draft，5文件新增307行/删除1行。针对#26大包recv次数多的问题，新增C++17 `engine/native/batched_channel.hpp`，2×2对照：系统默认/连接前请求1MiB SO_RCVBUF × 默认/按需SO_RCVLOWAT。阈值取剩余字节、64KiB和初始实际接收缓冲区1/4的最小值，保留绝对期限、序号/长度检查、直接调用方缓冲、部分I/O及失败shutdown；无加密仅127.0.0.1，不等于生产LAN后端或真实张量绑定。记录初始实际SO_RCVBUF、recv/sendmsg/wait/helper及lowat设置次数、CPU、RSS与字节校验；内核socket占用不计入进程RSS。测试互操作、部分写、超时、短帧头、非法序号与截断。[CI 46251659103](https://github.com/trade3403/gputocup/actions/runs/46251659103) 5种数据量1KiB/1MiB/8MiB/32MiB/108115920B，四组两轮反序、每组2预热15正式，共600次；初查进行中。已收窄#25 workflow的engine/native/**匹配至具体依赖；修改workflow本身仍自动触发[最后一次第七轮回归 46251659108](https://github.com/trade3403/gputocup/actions/runs/46251659108)，非主动重复运行。#26成功、#25上次自动回归成功，Wan17/81帧最近查询仍运行。下一步依据报告决定是否采用接收聚合，后续研究C++直接张量传输及共享内存；#16严格精度失败仍待修复。


### #27 第九轮 C++ 接收聚合实测完成

[CI 46251659103](https://github.com/trade3403/gputocup/actions/runs/46251659103) completed/success，C++编译及新增回归通过，40组600次正式往返全部字节一致。[报告](https://github.com/trade3403/gputocup/actions/runs/46251659103/artifacts/15306097260)。第一轮/第二轮有效吞吐 MiB/s：
| 每方向负载 | 默认 | 增大缓冲 | 聚合 | 联合 |
|---|---:|---:|---:|---:|
| 1KiB | 50.08/50.59 | 50.74/50.24 | 46.73/46.93 | 47.23/46.47 |
| 1MiB | 3244.69/3254.56 | 3202.89/3190.39 | 3373.55/4797.09 | 3160.65/5088.88 |
| 8MiB | 5112.31/3518.92 | 3896.78/5159.87 | 5177.95/5380.71 | 5044.60/3363.83 |
| 32MiB | 4689.65/5119.81 | 5056.16/5097.26 | 5215.39/5170.86 | 5180.26/4998.82 |
| 108115920B | 4895.70/4920.43 | 5158.71/4972.44 | 5149.44/4999.33 | 4921.62/5040.97 |

最大包联合优化客户端recv次数24298→12373、24251→12310（减少49.1%/49.2%），客户端CPU时间0.5951→0.5773、0.6581→0.5492s（减少3.0%/16.6%），吞吐仅提升0.53%/2.45%；单独增大缓冲或聚合的收益也较有限且随尺寸波动。1KiB聚合退化，不适合统一启用。初始SO_RCVBUF默认131072B、请求1MiB后报告2097152B（Linux记账），非实际内核内存占用测量；进程RSS无明显变化。结论：联合策略有助于降低大包系统调用和部分CPU开销，尚不宜默认替换。下一步优先C++共享内存及直接张量接口、真实跨机网络验证和公平开源复测，而非无限微调loopback。#27仍Draft，无生产部署或真实AI推理提速证明。旧workflow已收窄触发路径，本次编辑仍触发一次旧回归。


### PR #28：第十轮 C++ 原生通信综合对照（2026-11-29）

[PR #28](https://github.com/trade3403/gputocup/pull/28)，分支 `dev/native-final-comparison`，基于 #27，提交 `d2d5c152813619d508d0f7721aa581475735128f`，Draft，2文件220行。自主C++四种策略、独立C++ Gloo（固定上游commit 660d0384bd05f8068d7c309c2688f0da0f270775，C++20原生源码构建，无Python/PyTorch）、MPI TCP、MPI UCX TCP PML，全部同Runner明文回环、xorshift种子42、预分配缓冲、rank0字节验证在计时外、5种相同数据量1KiB/1MiB/8MiB/32MiB/108115920B、2预热15正式、两轮反序，70组共1050次正式往返。输出中位RTT、有效吞吐量、客户端进程CPU/RSS与版本记录。协议帧及内部线程/进程行为不完全相同，未限制相同总CPU核数或硬内存预算；客户端RSS不代表双方合计。UCX经MPI而非独立UCP，非物理LAN，未证明实际模型提速。[CI 46252105425](https://github.com/trade3403/gputocup/actions/runs/46252105425) 最新查询 in_progress/pending。 下一步查看构建、逐组结果、性能稳定性，再选择原生后端；继续C++共享内存、直接张量接口和模型集成，不无限微调本机TCP。


### #28 第十轮 C++ 原生通信综合对照完成

[CI 46252105425](https://github.com/trade3403/gputocup/actions/runs/46252105425) completed/success，原生C++构建、回归与固定版本独立Gloo构建均成功；70组1050次正式往返全部字节一致。[报告](https://github.com/trade3403/gputocup/actions/runs/46252105425/artifacts/15306219191)。同Runner明文回环，两轮有效吞吐 MiB/s（第一轮/第二轮）：
| 每方向负载 | 自主默认 | 自主增大缓冲 | 自主聚合 | 自主联合 | Gloo C++ | MPI TCP | MPI+UCX TCP |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1KiB | 54.73/54.42 | 192.62/54.84 | 53.57/54.20 | 53.61/53.38 | 42.96/43.50 | 262.06/217.76 | 226.42/227.82 |
| 1MiB | 6001.30/5894.73 | 5845.65/5887.50 | 5992.42/5513.01 | 5902.53/6462.70 | 5957.54/6056.07 | 6672.07/6373.81 | 1797.14/1792.10 |
| 8MiB | 6540.46/6515.99 | 6428.97/6578.68 | 6528.11/6519.14 | 6733.44/6935.03 | 6435.11/6105.35 | 6572.49/6578.37 | 1690.97/1686.52 |
| 32MiB | 5472.83/6150.40 | 5857.04/5189.55 | 5544.98/5899.32 | 6119.86/5826.39 | 5920.23/5857.95 | 6024.75/6047.68 | 1657.45/1653.27 |
| 108115920B | 4963.32/5020.86 | 4888.03/5007.90 | 4874.08/4977.95 | 5197.60/5143.02 | 4925.77/4807.31 | 5060.32/5115.34 | 1669.29/1655.10 |

固定使用自主联合策略，8MiB两轮均领先Gloo约4.6%/13.6%、MPI约2.45%/5.42%；最大包领先Gloo约5.52%/6.98%、MPI约2.71%/0.54%，但32MiB和1MiB非稳定领先。1KiB仍明显落后MPI（联合36.43/36.586us vs MPI7.453/8.969us），单独缓冲策略第一轮10.14us第二轮35.613us，不稳定。最大包客户端CPU（15次）联合0.5413/0.5377s，Gloo0.5839/0.6079s，MPI0.6100/0.6045s；客户端RSS分别约208.6/208.6、210.7/210.7、221.6/221.6MiB，非双端总内存，未计内核socket内存；不代表纯算法差异。结果满足进入计算引擎研发的实验门槛，不宣称全面优于成熟通信库。建议C++默认后端保守选型，联合策略作为大包候选，实际模型/跨机校准后决定，不改现有安全生产后端。#28仍Draft。下一阶段优先C++动态内存管理、真实张量接口、异构自动分片及FP32验收；通信独立维护，真实LAN、跨平台、共享内存、安全协议与模型执行集成仍待完成。Wan17/81帧最新查询仍在运行。


### PR #29：C++计算引擎内存阶段1——有界张量内存池（2026-11-29）

[PR #29](https://github.com/trade3403/gputocup/pull/29)，分支 `dev/native-memory-pool`，基于 #28，提交 `f29ad7914f8cbfdc2410fe38c2a0d9d767d53805`，Draft，5文件294行。实际读取 ggml `src/ggml-alloc.c` blob 90082d8619d985fef1bbbf2c36627447bbd1a5a7（空闲块最佳匹配）与 PyTorch `c10/core/CPUAllocator.cpp` blob 9497c21ee3c49ca9efdcde0f1b62ac0b81269b05（CPU分配释放），独立实现C++17 `engine/native/tensor_pool.hpp`。64字节对齐、move-only RAII Lease、共享状态生命周期、加锁元数据、整块最佳匹配缓存（实验25%容量余量、32缓存槽）、按预算淘汰闲置块、trim。硬预算仅约束池拥有的payload容量（含闲置），不约束整个进程RSS、外部模型权重、allocator元数据或内核；缓存未自动清零，调用方须初始化，禁止跨租户不受控复用或裸指针超出租约生命周期。非图生命周期规划/真实模型集成。[CI 46253093265](https://github.com/trade3403/gputocup/actions/runs/46253093265) 首查in_progress，C++17回归含对齐、隔离、复用、预算拒绝、淘汰、溢出、move生命周期、四线程及ASan/UBSan/泄漏检查。固定/混合/压力三种合成负载，160/256MiB池预算，fresh（无缓存）/pool、两轮反序、每组24轮3个同时存活张量缓冲，共864次申请并逐字节验证；含108115920B SDXL边界尺寸，记录分配/释放/填充/总wall、峰值RSS、池峰值容量、复用/淘汰数。不是模型精度或8GB硬限验证。下一步根据实际数据优化池保留策略，再研究图生命周期/内存区间复用、C++自动分片、真实张量接口，保持FP32；通信阶段独立维护。#16严格精度失败仍待修复，未重复启动其他模型实验。


### #29 C++内存阶段1实测完成

[CI 46253093265](https://github.com/trade3403/gputocup/actions/runs/46253093265) completed/success，C++编译、功能回归、ASan/UBSan含泄漏检测全部通过；12组864次正式内存申请及全字节检查全部一致，池预算全部满足。[报告](https://github.com/trade3403/gputocup/actions/runs/46253093265/artifacts/15306573717)。每组24轮、72次申请：
| 负载 | fresh wall 两轮(s) | pool wall 两轮(s) | 真实分配 fresh→pool | pool复用/淘汰 |
|---|---:|---:|---:|---:|
| 固定 | 2.603947/2.587384 | 0.940452/0.939114 | 72→3 | 69/0 |
| 混合 | 1.876528/1.869215 | 0.770427/0.769470 | 72→5 | 67/0 |
| 压力 | 2.162386/2.145773 | 2.136208/2.139747 | 72→38 | 34/35 |

固定负载总wall降低约63.7%–63.9%，混合约58.8%–58.9%，紧预算压力仅约0.28%–1.21%。固定负载池峰值容量150059008 B与fresh相同，RSS约146.4MiB基本相同；混合负载池峰值owned229750784 B vs fresh145864704 B（增加约80MiB），峰值RSS约222.4MiB vs158.4MiB（增加约64MiB）；压力负载池峰值owned142606336 B vs fresh134217728 B（增加8MiB），RSS基本不变。全部trim后owned=0。缓存改善页重用和填充/释放成本，未证明真实模型加速或降低内存峰值；在混合负载上速度换取更多保留内存，压力下淘汰抑制收益。下一轮优先C++图生命周期区间规划、按内存预算/未来复用价值控制缓存，比较峰值容量、碎片及真实张量计算，不无条件扩大内存池。#29仍Draft，未集成真实模型。


### PR #30：C++内存阶段2——静态计算图生命周期及区间复用（2026-11-29）

[PR #30](https://github.com/trade3403/gputocup/pull/30)，分支 `dev/native-liveness-arena`，基于 #29，提交 `6db3a1145d54585dd9289332103c206b11761186`，Draft，4文件265行。实际读取 ggml `src/ggml-alloc.c` blob 90082d8619d985fef1bbbf2c36627447bbd1a5a7 中子节点/视图引用计数、最后使用及空闲区间回收机制，独立实现 `engine/native/liveness_arena.hpp`。静态拓扑顺序DAG，每节点一个独立输出，最后使用区间包含消费者执行时刻；显式保留输出至末尾；64B对齐、最佳匹配分割、相邻空闲区间合并、空闲尾部扩展、预算检查、独立存活重叠审计（最多4096节点）。非全局最优布局；不支持视图别名、原地操作、动态shape或异步读写，不含外部权重及整机内存硬限。[CI 46253491916](https://github.com/trade3403/gputocup/actions/runs/46253491916) 首查in_progress；固定回归、200组随机DAG独立存活容量枚举、ASan/UBSan；三种合成FP32图chain/skip/mixed，对照fresh/上一轮pool/arena，8次执行、两轮反序，共144图次，逐元素与独立周期参考值核对，记录规划/计算/总耗时、峰值RSS、池拥有容量及存活下界。256MiB payload预算，非真实模型推理或模型精度验证。后续取实际结果并优化碎片/预算，再研究异构分片与真实张量绑定。未主动重复旧CI。


### #30 C++内存阶段2实测完成

[CI 46253491916](https://github.com/trade3403/gputocup/actions/runs/46253491916) completed/success；原内存池回归、200组随机DAG、ASan/UBSan及18组144次合成FP32图执行全部通过，逐元素参考值一致。[报告](https://github.com/trade3403/gputocup/actions/runs/46253491916/artifacts/15307415060)。同Runner两轮反序（第一轮/第二轮）：
| 图 | fresh wall(s) | pool wall(s) | arena wall(s) | fresh/pool/arena owned峰值(MiB) | fresh/pool/arena RSS峰值(MiB，第一轮) |
|---|---:|---:|---:|---:|---:|
| chain | 2.2413/2.2561 | 1.7470/1.7550 | 1.7240/1.7327 | 96/120/112 | 115.4/123.4/115.4 |
| skip | 2.8102/2.7760 | 2.2163/2.2170 | 2.2270/2.2349 | 128/152/128 | 147.5/155.4/131.4 |
| mixed | 2.5198/2.5342 | 2.0152/2.0124 | 1.9543/1.9717 | 119/239/120 | 139.4/242.4/123.3 |

arena每组8次图执行仅一次实际分配，fresh48次、pool4–5次；混合图相比pool峰值owned降低约49.8%、RSS降低约49.1%，wall降低约2–3%；相比fresh mixed RSS降低约11.6%、wall降低约22%。skip arena wall比pool略慢但内存更低；chain arena容量112MiB高于96MiB存活下界，存在16MiB布局额外开销，mixed差1MiB、skip达到下界。不是通用最优算法；计时包括计算/校验、规划及setup另计，非真实模型。#30仍Draft，未接入真实模型，未支持别名、原地/异步、动态形状或整机8GB硬限。下一步优先内存布局多策略（降低碎片）、精确预算准入及C++真实张量/异构分片接口，而非扩大缓存。#16精度问题仍待解决。


### PR #31：C++内存阶段3——自适应布局与有界组合搜索（2026-11-29）

[PR #31](https://github.com/trade3403/gputocup/pull/31)，分支 `dev/native-layout-strategies`，基于 #30，提交 `3c894eb2b6ef1388f3897d477fd50b311b1a57bf`，Draft，5文件332行。独立C++17实现 `engine/native/layout_strategies.hpp`，保留V2最佳匹配，追加逆时间、大尺寸优先及长生命周期优先离线间隙布局；对最多12节点的小图在存活容量下界做最多10000次候选搜索，失败不证明无解；仅接受通过对齐、容量、生命周期重叠审计的最小候选，不改变执行顺序。目标链式图112→96MiB。[CI 46254271708](https://github.com/trade3403/gputocup/actions/runs/46254271708) 初查进行中。固定回归、400组随机图、ASan/UBSan；独立600组10/48/128节点随机图，对比下界+5%紧预算准入、容量及规划耗时；3种合成FP32图、V2/V3、8次执行、两轮反序共96次图执行。非全局最优算法、真实模型或整机内存上限，仍无别名/原地/异步/动态shape。待实际报告决定是否采用V3及规划开销限制，之后推进真实张量接口与异构分片。未主动重复已有模型或通信CI。


### #31 C++内存阶段3实测完成

[CI 46254271708](https://github.com/trade3403/gputocup/actions/runs/46254271708) completed/success，旧算法回归、400组随机布局、ASan/UBSan、600组预算对照及12组96次合成FP32图执行全部通过。[报告](https://github.com/trade3403/gputocup/actions/runs/46254271708/artifacts/15307450970)。随机图600组，508组容量改善、92组相同、0退化；存活容量下界+5%预算下，V2准入131/600（21.83%），V3 451/600（75.17%）；达到存活下界60→202组。10/48/128节点各200组，准入85→188、28→127、18→136；总布局容量分别148007040→134727680、525535488→491863168、1273535936→1209011328 B；规划总耗时0.000334→0.004466、0.002933→0.015745、0.011139→0.100797 s，V3规划有额外开销。
| 图 | V2→V3 arena MiB | V2→V3 RSS MiB（第一轮） | V2→V3 wall s（第一轮/第二轮） |
|---|---:|---:|---|
| chain | 112→96 | 115.38→99.38 | 1.62258→1.61443 / 1.61665→1.61114 |
| skip | 128→128 | 131.37→131.41 | 2.21117→2.21166 / 2.22205→2.22366 |
| mixed | 120→119 | 123.38→122.40 | 1.80083→1.79414 / 1.79358→1.79539 |

链式图消除16MiB额外布局开销（容量降低14.29%），仅21次有界候选尝试；三种小型图都达到各自存活容量下界。执行耗时基本持平，V3价值主要为容量和预算准入而非计算加速。仍是静态顺序合成图，不证明真实模型、整机8GB或全局最优；#31仍Draft。下一步建议转向真实C++张量接口/计算图导入与预算准入联动，避免继续仅优化合成图；保留快速V2和按需V3规划。Wan 17/81帧最新查询仍在运行。


### PR #32：C++张量阶段1——严格FP32自适应缓存分块矩阵乘法（2026-11-29）

[PR #32](https://github.com/trade3403/gputocup/pull/32)，分支 `dev/native-fp32-matmul`，基于 #31，提交 `ee859932b65b471246d1d9752905fbec4a079a92`，Draft，6文件307行。实际读取 GGML `src/ggml-cpu/ggml-cpu.c` blob dc0c95bf40c4b803d9f8e8b71bd09e7b32b17595（dot dispatch、chunk分配）及 OpenBLAS `driver/level3/level3.c` blob b1451b09ee52393912872ddc30670d433ce20a6b、`interface/gemm.c` blob a486a40728c2c5b25da44dfda95c9bd361387063（P/Q/R分块、打包、线程阈值），独立实现 `engine/native/fp32_matmul.hpp`。A[M,K]、预转置W[N,K]、C[M,N]均FP32；4行复用、最多64KiB显式打包工作区、L2/4目标（8–256KiB限制）、小M直接点积回退，保留K升序累加，不开fast-math/FMA收缩。调用方提供不重叠的活跃float数组，未与内存池/图/异步集成。[CI 46255009466](https://github.com/trade3403/gputocup/actions/runs/46255009466) 首查进行中。120组随机矩阵×4工作区预算及不规则块，严格逐位FP32对照，ASan/UBSan。单线程五种合成模型形状，direct/fixed/adaptive/OpenBLAS/GGML原生源码固定 commit bb877c0c51f38c52ee2d5e41d58e3d0c20f3fed4（关闭BLAS后端及CUDA），两轮反序2预热5计时，50组250次。独立FP64参考：绝对误差<=0.0002+0.00002*abs(ref)，自主方案另要求逐位等于顺序FP32；开源库保留原生FMA/累加顺序，不强求逐位一致。计时含打包，排除setup/reference；RSS含参考数组及库基线，显式scratch不含库内部隐藏工作区。不代表真实模型端到端速度/精度；下一步依照实测决定SIMD寄存器微内核、权重预打包及多线程，再逐步集成内存/通信/异构调度。未主动重复旧CI。


### #32 C++张量阶段1实测完成

[CI 46255009466](https://github.com/trade3403/gputocup/actions/runs/46255009466) completed/success，120组随机矩阵多种工作区/不规则块测试及ASan/UBSan通过；GGML原生构建、OpenBLAS对照通过；50组250次正式计时全满足预设FP64误差容限，自主三种方案全部逐位等于顺序FP32参考。[报告](https://github.com/trade3403/gputocup/actions/runs/46255009466/artifacts/15307961712)。两轮中位耗时 ms（第一轮/第二轮）：
| 形状 | direct | fixed | adaptive | OpenBLAS | GGML |
|---|---:|---:|---:|---:|---:|
| 1×768×768 | .515412/.507336 | .581334/.573070 | .510883/.522325 | .236121/.236361 | .049261/.049913 |
| 77×768×768 | 39.469633/39.456960 | 4.630901/4.630360 | 4.728152/5.329874 | 1.172558/1.182206 | 2.924527/2.928164 |
| 256×320×320 | 20.221661/20.269149 | 2.425596/2.825663 | 2.445273/2.430996 | .590822/.593407 | 1.700273/1.700482 |
| 128×1280×1280 | 188.524825/188.429322 | 20.686027/20.858518 | 20.773119/20.728596 | 4.747488/4.770331 | 13.248769/13.180823 |
| 17×257×513 | 1.882112/1.880609 | .246610/.247401 | .247311/.248574 | .094767/.094386 | .166891/.166812 |

自主分块相对直接计算在多行矩阵约7.5–9.1倍，但所有五形状均落后两开源库；自适应较固定64×64无稳定收益，文本图甚至退化。小M回退顺序点积是主要瓶颈（约10.4倍落后GGML）。wide自主adaptive约20.21 GFLOPS，OpenBLAS88.14、GGML31.74；第一轮RSS 16176/16820/17680 KiB，包含参考数组与库初始化等，非精确算法内存对照。自主显式scratch 0/16/64KiB（direct/fixed/adaptive多行），库报告0仅表示未计内部工作区。wide最大FP64绝对误差自主1.9522e-5、OpenBLAS6.6245e-6、GGML2.0758e-6，开源更接近FP64但未逐位等于顺序FP32，不是精度下降。下一步严格累加模式优先开发跨独立输出列的SIMD寄存器微内核与小M专用分块，固定块作为基线；另可独立研究保持FP32但改变归约/FMA的数值容限模式，未经完整模型验收不替换严格模式。仍Draft、未集成真实模型/内存池/异步；不宣称胜过开源。


### PR #33：C++张量阶段2——底层SIMD寄存器微内核（2026-11-29）

[PR #33](https://github.com/trade3403/gputocup/pull/33)，分支 `dev/native-fp32-register-kernel`，基于 #32，首提交 `44edade22f8a93e4b9d1108acce282b1103a2b0d`，Draft，6文件410行。实际读取 GGML `src/ggml-cpu/vec.cpp` blob 9ff7335b8f7ba6cacd11dfe2cfbcbba384541ca2 (11–132)，`simd-mappings.h` blob d3d00bf6f71728a80d7c089ce690d0ef680586e6 (602–651)，OpenBLAS `kernel/x86_64/sgemm_kernel_16x4_haswell.S` blob 76ea12fee7d1bf4dd5df6c157ce03d60ee25239b (158–215) 与 `sgemm_kernel_16x4_skylakex.S` blob f7da782c3bcf50b6e151f581c16e7942bcdb04cb (155–177)；独立实现 C++17 AVX2 4×16 / AVX512 4×32寄存器块，8×8权重分块转置、64×64面板16KiB工作区，K面板完成才写回，标量尾部。严格模式保留K升序、禁止FMA收缩；独立实验模式显式FP32 FMA及小M多向量归约，非逐位顺序一致，未经真实模型验收不得替代严格模式。编译期ISA而非运行期调度，普通x86-64单独编译回退。160组随机形状、两宽度三块、ASan/UBSan；同Runner单线程五形状，V1 fixed/adaptive、strict/fused 256/512（CPU支持才测试）、原生GGML/OpenBLAS同版本、2预热5计时两轮反序最多400次正式计时。显式scratch不计库内部，RSS含参考及库开销。
首次[CI 46255527553](https://github.com/trade3403/gputocup/actions/runs/46255527553) failure：正常native/portable测试通过，ASan在 `reduced_dot<Vec512>` SEGV，性能对照被跳过。修复提交 `70e10594225e667ccef38e5f7144a4ca1962be02`，移除归约栈临时数组，采用寄存器水平归约并显式对齐微内核数组，保留所有sanitizer及误差门槛；根因尚未完全证实。修复后[CI 46255608649](https://github.com/trade3403/gputocup/actions/runs/46255608649) in_progress/pending。 无真实模型、多线程、运行期CPU分派、内存池或异步集成，不预设性能超过开源。


### #33 C++张量阶段2实测完成

修复后[CI 46255608649](https://github.com/trade3403/gputocup/actions/runs/46255608649) completed/success，native/portable随机矩阵回归及ASan/UBSan通过，60组300次正式计时均满足FP64误差门槛，strict256逐位等于顺序FP32。[报告](https://github.com/trade3403/gputocup/actions/runs/46255608649/artifacts/15307379593)。本轮正式计时仅有AVX2，没有strict512/fused512记录，不能宣称AVX512性能或修复路径已在该Runner实际覆盖。首次ASan SEGV根因仍未证实。两轮GFLOPS（第一轮/第二轮）：
| 形状 | V1 fixed | V1 adaptive | V2 strict256 | V2 fused256 | OpenBLAS | GGML |
|---|---:|---:|---:|---:|---:|---:|
| decode | 1.86/1.86 | 2.33/2.31 | 4.36/4.37 | 21.18/20.65 | 4.64/4.63 | 20.62/20.30 |
| text | 17.12/19.06 | 19.02/16.87 | 40.84/40.78 | 40.47/40.84 | 76.19/77.08 | 30.29/30.30 |
| spatial | 21.54/21.66 | 21.24/21.56 | 43.67/44.20 | 43.85/43.25 | 88.37/88.24 | 31.05/30.91 |
| wide | 20.16/20.17 | 20.05/19.73 | 42.60/42.58 | 42.29/42.52 | 86.79/86.27 | 31.52/31.27 |
| ragged | 17.55/17.59 | 17.29/17.45 | 28.60/28.69 | 27.71/28.02 | 46.53/43.67 | 26.80/26.91 |

strict256在四种多行矩阵两轮均超过GGML（wide +35.2%/+36.1%），wide比V1 adaptive约2.12/2.16倍；但多行仍落后OpenBLAS（wide约49%其性能）。decode fused256比GGML快约2.75%/1.72%，比V1 adaptive约9.1/8.9倍，微小优势不作普遍结论；strict256 decode仍明显落后GGML。fused非逐位相同；wide FP64最大绝对误差strict 1.9522e-5、fused 2.3337e-5、GGML 2.0758e-6、OpenBLAS 6.6245e-6；不可把fused等同于精度提升。多行16KiB显式打包区比V1 adaptive 64KiB少75%，并非整机内存降75%。下一轮重点研究寄存器微块4×16之外的形状、权重打包复用与严格模式小M专用路径，补AVX512专用测试与运行时ISA分派；不重复已有基础对照，不扩大真实模型精度承诺。仍Draft，未接入真实模型或异步/多线程。


### PR #34：C++张量阶段3——OpenBLAS双侧打包与6×16微内核（2026-11-29）

[PR #34](https://github.com/trade3403/gputocup/pull/34)，分支 `dev/native-fp32-packed-kernel`，基于 #33 修复提交，head `9e734bee91c7afee1c954bb411442dcf49f46923`，Draft，5文件274行。实际读取 OpenBLAS `driver/level3/level3.c` blob b1451b09ee52393912872ddc30670d433ce20a6b (315–435)，`kernel/generic/gemm_ncopy_4.c` blob 1551b03fc5fb480e2b118768a4d0de0d0f984b50 (41–155)，`gemm_tcopy_16.c` blob 14252599a2ff36dd102b7a89227d03f105b9e6af (41–155)，`kernel/x86_64/sgemm_kernel_16x4_haswell.S` blob 76ea12fee7d1bf4dd5df6c157ce03d60ee25239b (158–215、K循环宏展开位置1282–1327)。独立实现 C++17 AVX2 6×16微内核，12组逻辑累加向量、K-major A打包和16通道W面板，K循环请求4倍展开，严格升序FP32乘加不收缩，标量及尾部回退。64×128权重面板+6×128输入面板=35KiB显式scratch，尾部栈数组最多384B；可选不可变预打包完整权重（额外复制及N尾部填充，独立32MiB预算，预处理耗时单列，原W仍为参考保留），不宣称整体内存降低。[CI 46256188643](https://github.com/trade3403/gputocup/actions/runs/46256188643) 当前native/scalar 160随机形状、预算拒绝、严格FP32逐位、ASan/UBSan均通过；OpenBLAS对照构建中。五形状、V2 strict/fused、V3 stream/prepack、OpenBLAS五模式，单线程，两轮反序2预热5计时=250正式；FP64误差门槛与上轮一致，V3必须逐位等于顺序FP32。保存objdump反汇编用于判断真实寄存器分配和溢出，不将源码逻辑寄存器数视为硬件分配结论。OpenBLAS使用Runner发行版原生库（记录版本），上游研究源码不是该库逐行构建对应版本的证明。未接入真实模型、AVX512专项、运行时ISA调度或异步。下一步依实际结果决定继续优化打包、微内核指令调度或淘汰无收益策略。


### #34 C++张量阶段3实测完成

[CI 46256188643](https://github.com/trade3403/gputocup/actions/runs/46256188643) completed/success；160组随机矩阵、标量回退、预算拒绝、ASan/UBSan通过，50组250次正式计时全部满足FP64容限，strict256/stream/prepack均逐位等于顺序FP32。[报告及反汇编](https://github.com/trade3403/gputocup/actions/runs/46256188643/artifacts/15308172565)。同Runner两轮GFLOPS：
| 形状 | V2 strict | V2 fused | V3 stream | V3 prepack | OpenBLAS |
|---|---:|---:|---:|---:|---:|
| decode | 4.02/4.05 | 25.46/23.40 | 7.57/8.25 | 25.82/25.96 | 26.82/27.14 |
| text | 65.79/65.98 | 71.74/73.29 | 69.63/68.83 | 75.55/75.79 | 140.12/138.14 |
| spatial | 76.50/76.91 | 90.73/91.56 | 73.55/73.28 | 75.69/74.83 | 170.79/178.74 |
| wide | 71.32/71.42 | 82.93/82.15 | 71.08/71.36 | 75.21/75.54 | 166.48/165.35 |
| ragged | 38.65/38.72 | 38.76/36.93 | 50.93/49.76 | 70.69/70.49 | 63.33/65.70 |

V3预打包ragged两轮稳超本轮OpenBLAS约11.6%/7.3%，decode严格预打包达OpenBLAS约96.3%/95.7%，但额外原权重等大小的副本（decode 2.25MiB、wide 6.25MiB、ragged 558144B含padding）。ragged预处理0.232/0.220ms，计入预处理后相较OpenBLAS按中位数估算需约32/48次重复调用才抵消一次预打包成本（不是实测端到端）。wide流式与V2严格基本持平，spatial流式退化约4%；预打包wide提升约5.4–5.8%，仍仅为OpenBLAS约45–46%。wide第一轮RSS strict/stream/prepack/OpenBLAS=15640/15508/22028/16764KiB；scratch V2 16KiB、V3 35KiB，库内部未知。不同Runner不能直接比较上一轮绝对吞吐，使用本轮重跑V2对照。报告保存反汇编但尚未审查寄存器溢出，不宣称实际无spill。下一步优先分析实际汇编与FMA/严格模式指令吞吐差异，研究不重复保存完整W的布局转换与预算准入，按形状保留V2/V3，避免统一替换。仍Draft，合成单线程算子，无真实模型、AVX512专项或异步验证。


### PR #35：C++张量阶段4——OpenBLAS ISA宽度与FMA控制变量实验（2026-11-29）

[PR #35](https://github.com/trade3403/gputocup/pull/35)，分支 `dev/native-fp32-isa-study`，基于 #34，head `fd815c455d5ab00b62683c0a07789155cf25a209`，Draft，5文件283行。重新实际读取 OpenBLAS Haswell汇编 blob 76ea12fee7d1bf4dd5df6c157ce03d60ee25239b (158–215、1251–1327) 及 level3 driver blob b1451b09ee52393912872ddc30670d433ce20a6b (315–435)。实际下载并解压#34 artifact15308172565，检查 cpu.txt、openblas-version.txt、disassembly.txt：Xeon 6975P-C支持AVX512F，发行版OpenBLAS 0.3.26+ds-1ubuntu0.1；`packed_apply<6>` 0x6bf2–0x6c87连续vmulps/vaddps，使用ymm0–15，不能由栈引用直接判定热循环spill（包括尾部暂存及函数边界）；尚不知上轮OpenBLAS实际dispatch核心。新增 `engine/native/fp32_isa_study.hpp` 固定6×16输出块、K-major A/W打包、35KiB显式scratch，不复制整权重，独立比较256/512位严格与FMA微内核，保留K顺序，严格不收缩并逐位验收，FMA另走原FP64误差容限，非逐位保证。AVX2-only编译对照、native编译对照、OpenBLAS默认及Haswell环境请求（记录openblas_get_corename实际值，不假定生效）；五形状、两轮反序、2预热5计时，最多450次。120随机图形、ASan/UBSan、保留可独立识别的微内核反汇编。[CI 46256829505](https://github.com/trade3403/gputocup/actions/runs/46256829505) 当前in_progress/pending。 AVX512实际覆盖依Runner支持；不宣称实际spill或硬件周期计数，静态指令数不等于动态性能；未有完整模型精度/速度、运行时ISA分派或多机验证。下一步按实际同机对照分离ISA宽度、FMA、指令调度与打包的贡献，再决定是否改写微内核/缓存策略，FMA不自动替换严格模式。


### #35 C++张量阶段4实测完成

[CI 46256829505](https://github.com/trade3403/gputocup/actions/runs/46256829505) completed/success，120随机形状及native/AVX2-only ASan/UBSan通过，70组350次计时均满足FP64容限，严格模式逐位等于顺序FP32。[报告](https://github.com/trade3403/gputocup/actions/runs/46256829505/artifacts/15308450628)。实际OpenBLAS核心默认Zen、请求Haswell成功；无study512/study512f记录，AVX512性能问题仍未解决。两轮GFLOPS：
| 形状 | V3 stream | V4 native strict | V4 native FMA | AVX2-only strict | AVX2-only FMA | OpenBLAS Zen | OpenBLAS Haswell |
|---|---:|---:|---:|---:|---:|---:|---:|
| decode | 4.95/5.03 | 5.11/5.09 | 4.97/4.99 | 4.89/4.27 | 4.91/4.86 | 5.12/5.15 | 4.59/5.18 |
| text | 63.37/62.69 | 62.62/63.05 | 64.59/64.09 | 59.62/63.47 | 63.09/63.23 | 77.40/77.48 | 78.03/78.18 |
| spatial | 68.48/68.81 | 67.94/67.91 | 71.40/71.48 | 69.89/69.09 | 69.82/69.55 | 88.80/86.82 | 91.81/92.52 |
| wide | 67.05/66.48 | 65.79/65.97 | 67.40/68.53 | 67.33/67.19 | 66.67/65.74 | 86.86/87.72 | 89.56/89.83 |
| ragged | 36.98/36.23 | 37.24/36.94 | 37.33/37.80 | 37.63/38.01 | 38.15/38.23 | 47.29/47.18 | 48.24/47.89 |

同一Runner同级AVX2对照，wide V4 native strict约为OpenBLAS Zen 75.8%/75.2%；AVX2-only strict约为Haswell 75.2%/74.8%。native FMA相对strict在wide提升2.45%/3.87%，spatial约5.09%/5.26%；AVX2-only wide FMA反而下降0.98%/2.16%，无稳定大幅收益。V4 strict与V3 stream基本持平，未带来普遍速度突破。wide最大FP64误差严格1.9522e-5、FMA2.3337e-5、OpenBLAS6.6245e-6。35KiB显式scratch不变，无全权重复本；wide native strict第一轮RSS15528KiB、Zen16300KiB，非精确算法内部内存。对照表明仅改变FMA不足以解释或消除当前差距；下一步将打包与纯微内核耗时分开、核查实际反汇编热循环，测试K展开和不同寄存器块及多级A/B面板复用；不预设spill已证实或AVX512必然更快。未接真实模型/多线程/异步，Draft。不同Runner的绝对GFLOPS不能跨轮作为提速证据。


### PR #36：C++张量阶段5——手工AVX2汇编与打包耗时隔离
[PR #36](https://github.com/trade3403/gputocup/pull/36)，Draft，基于#35，head 573616b0f462f63c3f532dc9f702fabf3e9c9d60，4文件218行。重新读取OpenBLAS Haswell汇编 blob 76ea12fee7d1bf4dd5df6c157ce03d60ee25239b 151–215，KERNEL16x6_SUB/SAVE16x6。独立C++17内联汇编6×16，ymm4–15累加、ymm0–1权重、ymm2广播、ymm3严格乘积临时值；严格乘加分离与FMA两模式，同布局同35KiB工作区，残余行回退V4。无完整权重副本。120随机形状严格逐位及FMA与C++ FMA逐位对照，ASan/UBSan仅覆盖外围C++，不能直接检测汇编内访存。五形状、cpp/asm/cppf/asmf/OpenBLAS、两轮反序2预热5计时共250次；另单次插桩统计打包与计算（残余行打包归入计算桶，计时开销存在，不等同纯微内核耗时）。保留反汇编。[CI 46257190677](https://github.com/trade3403/gputocup/actions/runs/46257190677) 编译及回归通过，性能对照进行中。尚未证明汇编收益；下一步按实测决定K展开、面板复用与形状选择，仍无真实模型/AVX512专项或异步集成。

### #36 阶段5结果
CI 46257190677 success，50组250计时，严格逐位一致。两轮wide GFLOPS cpp65.91/67.37 asm65.43/65.48 cppf67.86/67.81 asmf68.26/68.60 OpenBLAS88.34/87.74。严格汇编未改善；第一轮asm打包占两个插桩桶合计 decode85.3%、text29.6%、spatial22.9%、wide26.4%、ragged49.4%，尾部打包归入计算桶，非完整wall占比。下一轮优先A面板跨N复用、W面板缓存布局及预算控制，不默认替换C++。ASan不直接覆盖汇编访存；无真实模型验证。

### PR #37 张量阶段6：A面板跨N复用
Draft [PR #37](https://github.com/trade3403/gputocup/pull/37)，head 0af810ad75ca5e73129212e47a1f36343f34c34e，4文件175行。K/N/M循环，A每K slab打包一次跨N复用，原严格6x16微内核，W仍流式，无完整权重复本。workspace floats=8192+M*min(K,128)，不足回退V3（至少35KiB）。逻辑A打包量由ceil(N/64)*M*K降为M*K，不等于硬件流量；C访问局部性可能退化。160随机形状、标量回退、sanitizer，stream/reuse/budget/OpenBLAS五形状两轮200计时。CI 46257453459 in_progress/pending。未验证真实模型或速度收益。

### #37 阶段6结果
CI 46257453459 success，40组200计时，严格逐位一致。两轮GFLOPS stream/reuse/OpenBLAS: decode 5.09/4.94,4.97/5.12,37.10/37.49; text71.15/71.25,79.94/79.82,93.14/93.53; spatial81.34/79.57,91.89/91.56,102.04/102.20; wide75.65/74.60,86.92/88.11,98.60/99.00; ragged42.44/42.40,45.17/45.65,60.91/60.96。wide提升14.9/18.1%，spatial约90% OpenBLAS。workspace实际35/70.5/160/96/40.5KiB；35KiB预算回退除decode外均未启用复用且略慢。A逻辑打包量验证，非硬件流量。decode未稳定改善，OpenBLAS本轮单token显著快，不能跨runner直接比较。下一步研究小M直接严格点积及W转置打包优化、缓存预算选择；保留V6为候选，未验证真实模型。

### PR #38 阶段7：向量转置打包与小M直接点积
Draft [PR #38](https://github.com/trade3403/gputocup/pull/38)，head 4a1fe923c37bc0c282b4c3aaed8fa4f4878a1139，4文件199行。实际复读OpenBLAS generic gemm_tcopy_16.c blob14252599a2ff36dd102b7a89227d03f105b9e6af 41–110，连续加载及展开；不假定发行版实际使用此实现。自主AVX2 8x8转置，连续读取W并shuffle/permute写入原16通道布局，尾部标量，复用V6工作区及预算回退，无全权重复本。small模式四个独立输出点积，保持K顺序，不要求编译器一定向量化，零显式scratch。160随机矩阵及打包逐位对照、标量及sanitizer；五形状两轮stream/reuse/transpose/small/OpenBLAS 250计时。CI 46257750376 in_progress。尚无性能结论或真实模型验证。


### V7 CI verified (2026-11-29)
PR #38, run 46257750376, job 141330170229: success; native/scalar/sanitizer and matched single-thread AVX2 benchmark passed. 50 JSONL summaries, 40 native rows bit-exact sequential FP32. Two-trial GFLOPS (V6 / V7 transpose / OpenBLAS): decode 5.13 / 13.56 / 37.48; text 81.38 / 93.09 / 92.76; spatial 74.99 / 95.76 / 102.98; wide 88.46 / 96.72 / 100.46; ragged 45.81 / 67.58 / 60.53. Spatial V6 varied 58.88–91.10, so avoid attributing the entire mean gap to algorithm changes. V7 ragged beats OpenBLAS in both trials; retain transpose as experimental candidate, not production. Small zero-scratch path slower than transpose. No full packed weight copy. Next V8: investigate strict decode and isolated packing costs before choosing kernel changes. Wan run 46236786388: 17-frame job succeeded, 81-frame job still running at query time. No real-model speedup claim.


### V8 experimental fused decode
Draft PR #39, branch dev/native-fused-decode, head b937f89a68f5571c8f3f276d17da746a6052fd1c. Studied OpenBLAS v0.3.26 driver/level3/level3.c fused GEMM and timing. New strict AVX2 register transpose consumed immediately, no explicit scratch, scalar tails, 168 shape cases, native/scalar/sanitizer CI and matched decode benchmark. Results pending; isolated packing instrumentation and cache search not yet implemented.


### V8 CI verified
Run 46258502775 job 141332550754 success, artifact 15308568750. All 168 cases passed in native, scalar and sanitizer builds. Same-run two-trial GFLOPS: V7 small 5.5663/5.5552, transpose 11.7531/12.6566, V8 fused 13.3447/12.5771, OpenBLAS 24.6902/24.0912. V8 mean +6.2% vs transpose, 53.1% of OpenBLAS; second trial slightly slower than transpose, so stable speedup not established. V8 explicit scratch 0 vs 35840 bytes, peak RSS not reduced. All native rows bit-exact; OpenBLAS tolerance only. Retain experimental candidate. Next investigate independent output accumulators and register pressure, isolated packing costs and cache search; no model-level claim.


### OpenBLAS backend integration (draft PR #40)
Branch dev/openblas-backend. Native C++17 CBLAS adapter, explicit strict fallback, process-wide thread budget, standalone CMake target, 36 synthetic local output-channel shard cases, 1/2-thread CI and sanitizers. No explicit full weight copy by adapter; library internal memory not yet measured. Model runtime/network integration and real model validation pending. Preserve V1–V8 as experimental/strict candidates.


### Real model OpenBLAS replay PR #41
Branch dev/openblas-model-replay, head f80d15721c88330036b0d2517020ffc071cf70fa. GPT2 pinned checkpoint, first attention QKV projection, 4x768 activation and 2304x768 real weights; Python only exports validation fixture, C++ executes OpenBLAS and strict paths, checks PyTorch bias-removed reference tolerance and timings. Not full inference, RSS cumulative, no LAN. PR #40 latest run 46258893994 single-thread success, two-thread in progress at query. PR #41 results pending.


### Native GPT2 block
PR #40 CI 46258893994 both jobs success; PR #41 CI 46259000122 success, artifact 15308514992: OpenBLAS 0.608471 ms vs strict 1.72373 ms, max reference errors 1.43051e-6 vs 4.29153e-6. Single projection only. New branch dev/native-gpt2-block implements GPT2-small block (LayerNorm, QKV, causal attention, GELU, MLP, residual), real first-block reference at 1/4/16 tokens, native C++17 and sanitizer CI. Strict linear reduction only, no full-block bitwise claim, no KV cache or full model generation. Results pending.


### GPT2 block verified and KV cache candidate
PR #42 run 46259254539 success, artifact 15309461667. Native median ms (strict/OpenBLAS): 1 token 1.08138/3.19283; 4 tokens 7.45188/3.70767; 16 tokens 28.7234/6.20947. All tolerance checks and sanitizers passed; single run/order, not stable dispatch proof. New dev/native-gpt2-cache branch adds bounded FP32 cache and candidate strict for one token/OpenBLAS otherwise, real block replay chunks 1/4/16, capacity/reset tests. Cache storage 6144 bytes/token/layer, no quantization; no full model or distributed validation. CI pending.


### KV cache verified; full native GPT2 model
PR #43 run 46259464582 success artifact 15309755535. 16 total tokens, chunks 1/4/16, strict ms 17.78/54.05/53.96, OpenBLAS 45.20/13.19/5.54, candidate hybrid 17.43/13.66/5.37. All tolerance and sanitizer checks passed; single round, no mixed chunk switching within same session. New dev/native-gpt2-model branch: all 12 layers, tied embedding logits, per-layer KV cache, real pinned weights, 5 greedy generated tokens with full vocabulary reference, two reversed trials, sanitizer. No tokenizer, sampling, LAN or production dispatch calibration. CI pending.


### Full GPT2 verified; two-process pipeline
PR #44 run 46259725563 success artifact 15309820898. Two native trials strict decode 23.0312/24.6428 tok/s, OpenBLAS 13.215/14.3705, hybrid 23.4493/23.3038; all 5 greedy tokens matched, peak RSS 495224 KiB. New dev/native-gpt2-pipeline prototype splits 6+6 layers, independent KV cache, client tied embeddings, loopback TCP bounded frames, full logits parity and same runner baseline/per-process RSS. Not real LAN or existing optimized transport integration. CI pending.


### Two-process pipeline verified; latency ablation
PR #45 run 46260194112 success artifact 15310001001. Same runner hybrid single process 39.9077/40.066 tok/s, pipeline 10.0854 tok/s; prefill 69.3057 ms, max error 0.000396729, 5 tokens matched, application wire bytes 39996. RSS KiB baseline/client/server 495260/328472/174228. Loopback only. New dev/native-pipeline-latency compares baseline TCP, NODELAY, NODELAY+coalesced frame in reversed order; remote roundtrip includes compute. Nagle/delayed ACK hypothesis not confirmed yet. CI pending.


### Pipeline latency verified; configurable partition sweep
PR #46 run 46260405190 success artifact 15309484865. Mean baseline/NODELAY/fused/single hybrid decode 10.013945/39.9485/40.36955/40.78095 tok/s; all 5 tokens matched, pipeline max error 0.000411987. Loopback only. New dev/native-pipeline-partition supports split 1..11 with peer handshake; CI sweeps 2/4/6/8/10 twice in reversed order, fused TCP, RSS and reference parity. Manual partition only; automatic heterogeneous scheduling and LAN pending.


### Partition sweep verified; planner prototype
PR #47 run 46261000449 success artifact 15310530185. Mean decode single hybrid/2+10/4+8/6+6/8+4/10+2: 52.5105/53.6881/50.32365/52.74145/51.07/50.09595 tok/s. All five greedy tokens matched in ten trials. 4+8 lowest maximum RSS 272884 KiB vs single 495344 KiB. Loopback only. New dev/native-partition-planner exact two-node contiguous split selection with supplied memory and latency profiles, synthetic oracle and sanitizer pending; no live calibration or runtime integration yet.


### Planner verified; measured calibration prototype
PR #48 run 46261931584 passed native and ASan/UBSan 10000 synthetic profiles each. New dev/native-partition-calibration measures real GPT2 per-layer prefill/decode and coordinator projection with synthetic activations; selects decode split using supplied 300000000-byte payload budgets and runs existing loopback pipeline. No automatic RAM discovery, network calibration, hard RSS cap or linear planner yet. CI pending.


### Measured partition verified; memory budget and linear planner
PR #49 run 46262465746 success artifact 15311215335. Selected 5+7; predicted prefill/decode 60.4982/20.0339 ms, actual 67.1352 ms/39.6457 tok/s, single hybrid 40.1819/40.9858 tok/s. RSS client/server 300696/201876 KiB, max error 0.000396729, 5 tokens matched. New dev/native-partition-budget O(L) planner, Linux MemAvailable/root cgroup v2 headroom and 32 MiB reserve, full replay pending. Reserve heuristic, not hard RSS enforcement; loopback only.


### Stage 6 verified; stage 7 network calibration
PR #50 all three runs 46262753201/46262753220/46262753233 passed. Main run selected 3+9, 23.4457 tok/s vs hybrid 23.7987/23.7865, RSS max 257576 vs 495440 KiB, five tokens matched, max error 0.000350952. Stage 7 dev/native-network-calibration measures TCP activation frame RTT and effective throughput and feeds phase-specific costs into planner. Loopback only; CI pending. Next fixed stages: N-node scheduling, real LAN replay, large-model acceptance.


### 真机高性能 FP32 内核研发（V8.1/V8.2，2026-12-01）

- V8.1 [真机 CI 46598436088](https://github.com/trade3403/gputocup-lab/actions/runs/46598436088) 2/2 通过。PC01 1/4线程1.17905/4.09219 tok/s；PC05 1/12/24线程1.93717/12.6511/11.4483 tok/s。固定Qwen 0.5B FP32，参考5/5，单次测试；原有正式Worker不变。
- V8.2 [源码 a43b37e](https://github.com/trade3403/gputocup/commit/a43b37e6ea4ddbd23137ded1670ae8dba25c1300) 增加运行时SSE2/AVX严格FP32候选，使用原线程池及多输入行权重复用，暂保留legacy默认；[真机提交](https://github.com/trade3403/gputocup-lab/commit/c4935cf3a1a10ec960feb0ab3bd07e28f81e50d8)，[CI 46599740224](https://github.com/trade3403/gputocup-lab/actions/runs/46599740224) in_progress。PC01/PC05同二进制A/B，PC04旧CPU回退正确性；云端仅编译打包，不重新传输完整模型。性能待验收。


- V8.2 [真机 CI 46599740224](https://github.com/trade3403/gputocup-lab/actions/runs/46599740224) 2/2通过。PC01 legacy/auto 3.91082/6.03835 tok/s，PC05 13.1502/13.1411 tok/s，首步0.212188/0.096972s；旧CPU SSE2回退逐位通过。单次结果，暂不统一替换内核。
- V8.3 [源码 a0a2713](https://github.com/trade3403/gputocup/commit/a0a27134548e0498f0218d38a558b7da93650a66) FP32原地16通道权重重排、直接SIMD流式读取和绑定embedding兼容；[真机提交](https://github.com/trade3403/gputocup-lab/commit/98ca5efd3478ad978545b2c226c6953f0c054a7c)，[CI 46602099139](https://github.com/trade3403/gputocup-lab/actions/runs/46602099139) in_progress。保持FP32、原线程数和模型，记录实际加载及推理速度，默认row不变。性能待验收。


- V8.3 [真机 CI 46602099139](https://github.com/trade3403/gputocup-lab/actions/runs/46602099139) 2/2通过。PC01 row/packed16 6.00999/5.75557 tok/s；PC05 13.2863/14.3784 tok/s，首步0.0991185/0.0809781s。FP32 5/5，误差不变。单次结果，按机器保留候选，不统一替换。
- V8.4 [源码 74cfb0d](https://github.com/trade3403/gputocup/commit/74cfb0d3e0ebb949505cfcf1e29987c9c03e68ff)，相同模型、FP32、PC01四线程/PC05十二线程自主内核与OpenBLAS SGEMV/SGEMM真机比较，Windows固定官方0.3.30 x64校验包，不安装组件；Linux已装库，记录版本。保持原默认路径，OpenBLAS允许不同FP32累加顺序但必须参考5/5且max_abs<=0.001。[真机提交](https://github.com/trade3403/gputocup-lab/commit/be84ecb052cb2949ca907bbd6f9b77f10572615e)，[CI 46602877336](https://github.com/trade3403/gputocup-lab/actions/runs/46602877336) completed。性能待验收。


- V8.4 [真机 CI 46602985925](https://github.com/trade3403/gputocup-lab/actions/runs/46602985925) 2/2成功（修复工作流语法后）。PC01 native/OpenBLAS 6.06443/7.41805 tok/s，PC05 14.5862/13.3679 tok/s；PC05自主算法领先9.11%，5/5 FP32参考通过。固定模型与线程数单次对照，不代表普遍领先。
- V8.5 [源码 5aed8bc](https://github.com/trade3403/gputocup/commit/5aed8bc00856795ad21e9b0d0ceaeeeb89c248bb)，两台真机并行词表输出，PC05完整模型及本地词表前缀，PC01计算尾部，SSH loopback 传输隐藏向量和局部argmax/参考误差，合并验证完整词表贪心输出。仅贪心实验，未支持完整概率分布/通用张量并行，保留单机路径。[真机提交](https://github.com/trade3403/gputocup-lab/commit/f5d45dbb7c60215d12b6283d3077f4a7b1a6bef7)，[CI 46604084689](https://github.com/trade3403/gputocup-lab/actions/runs/46604084689) in_progress。性能待验收。


- V8.5 [真机 CI 46604084689](https://github.com/trade3403/gputocup-lab/actions/runs/46604084689) 2/2成功，PC05单机中位13.5319 tok/s，PC01+PC05并行词表中位15.0605 tok/s（+11.30%），三对实测均加速，FP32参考5/5，应用通信18040字节/5步。仅贪心词表输出并行，非全模型张量并行。
- V8.6 [源码 ce4448a](https://github.com/trade3403/gputocup/commit/ce4448a31c6aace225629df89b73041f4d4dbc45)，原生FP32 3x3卷积、空间分块、SIMD及多线程，显式临时空间2MiB预算。PC01/PC05真机SDXL代表形状合成算子对照，未加载SDXL真实权重或生成整图。[真机提交](https://github.com/trade3403/gputocup-lab/commit/df0cfa48e7220643c1e3091354199e23ac771b90)，[CI 46604911792](https://github.com/trade3403/gputocup-lab/actions/runs/46604911792) in_progress。完整图片生成仍待后续集成验收。


## V8.6 真机卷积算子验收完成（2026-12-01）

- [CI 46604911792](https://github.com/trade3403/gputocup-lab/actions/runs/46604911792) 2/2成功，Job 142495127903/142495329833；真机提交 `df0cfa48e7220643c1e3091354199e23ac771b90`，正式源码 `ce4448a31c6aace225629df89b73041f4d4dbc45`。PC01四线程、PC05十二线程，合成SDXL代表卷积形状严格FP32逐位通过。
- 64x64 C320 全展开row/分块row/分块packed：PC01 0.394172/0.321756/0.22543s，PC05 0.189506/0.156473/0.0680631s。32x32 C640：PC01 0.352971/0.329937/0.229012s，PC05 0.145121/0.15161/0.0497055s。packed相对full加速1.74853/1.54128（PC01），2.78427/2.91962（PC05）。显式scratch 52428800→2086400 B、26214400→2073600 B；不代表模型总内存。PC01整个测试进程峰值73984 KiB，包含全展开基准；Windows RSS未采集。权重重排另计，单次计时；未加载真实SDXL权重、未运行整图，不可推算实际生图速度。
- V8.1–V8.6六批已定义实验验收完成，未合并/覆盖正式Worker。最高文本真机双机贪心短序列中位15.0605 tok/s、最高单次15.0998 tok/s，20 tok/s挑战目标尚未达到；未证明通用全模型张量并行或长序列生产性能。后续真实SDXL集成与全图验收、完整分布式模型执行和正式发布属于下一轮范围；先停止新增CI，不自动扩展任务。


## A5 V9 高性能分布式 CPU 研发（2026-12-01）

固定完整FP32，目标20/30/40 tok/s（不保证），以V8.5双机实测15.0605 tok/s为基线；五台现有机器；SDXL/视频暂缓。V9.1全节点性能画像，V9.2 FFN张量并行，V9.3 Attention张量并行，V9.4通信集合算法，V9.5底层计算内核，V9.6五机异构分配与节点排除，V9.7混合并行自动调度，V9.8正式Worker集成与回归，V9.9 0.5B/1.5B/3B/7B FP32真实模型长序列验收。每次查询真实CI完整日志，失败先修复、性能下降保留快路径；所有阶段完成停止。

- V9.1 [源码 4d8fa3e](https://github.com/trade3403/gputocup/commit/4d8fa3ec99aeadbfba4745bf1425ea25a1ec7508)，复用V8 C++多线程/SIMD/packed16/OpenBLAS，阅读官方SGEMV线程分派并保留BSD许可证；五机相同Qwen真实矩阵样本、固定合成激活，线程及内核选择，128MiB有效内存copy带宽，PC01到四机持久SSH TCP时延及双向吞吐，PC01/05复用整模型5步参考。仅小样本一次传输，不重复整模型；PC02/03/04不宣称全模型速度，矩阵最快候选未合并正式Worker。[真机提交](https://github.com/trade3403/gputocup-lab/commit/30012f9e2ef24e83548003c5762659d6e9e98042)，[CI 46607085328](https://github.com/trade3403/gputocup-lab/actions/runs/46607085328) in_progress。profile.json供V9.2，待实测。

- V9.1 首次 [CI 46607085328](https://github.com/trade3403/gputocup-lab/actions/runs/46607085328) Windows网络校准编译失败（SDK RPC small 宏冲突），真机未执行。[修复源码 6678290](https://github.com/trade3403/gputocup/commit/6678290bb767d1a32b54d096f58ece5d663c7e3b)，仅重命名网络缓冲区变量，不修改算法、协议及验收标准。[真机修复提交](https://github.com/trade3403/gputocup-lab/commit/8109f2b4b4205859ac39ea8b7738a0f1ab461c4d)，[最新CI 46607498060](https://github.com/trade3403/gputocup-lab/actions/runs/46607498060) in_progress。仍待V9.1真机结果。


- V9.1 [真机 CI 46607498060](https://github.com/trade3403/gputocup-lab/actions/runs/46607498060) 2/2成功，五机有效内存复制带宽13.4821/11.6454/10.4532/9.93775/26.9993 GB/s，四矩阵decode最快BLAS4/packed2/BLAS2/packed4/BLAS8，SSE2兼容PC04；PC01/05整模型候选7.40624/12.9229 tok/s，PC05仍保留V8.4 packed16 12线程更快路径。四条SSH TCP中位RTT 1.44–1.58ms、双向93.27–94.66Mbps；并非裸链路峰值。PC02/03/04尚未测试整模型。
- V9.2 [源码 38c5580](https://github.com/trade3403/gputocup/commit/38c5580a3e4da5e41171dd241b9c86179205bce6)，双机全部24层FFN Gate/Up输出行、Down输入列分片，PC05十二线程自主packed16前3264通道、PC01四线程OpenBLAS后1600通道；持久认证SSH TCP计算通信重叠与FP32局部归约，保留同一词表并行基线，三次配对实测、完整5步参考和logits误差<=.001。参考Distributed Llama/Megatron-LM源码与许可证，无外部实现复制。固定候选非自动最优，慢则保留原路径，不修改生产Worker、不下载模型。[真机提交](https://github.com/trade3403/gputocup-lab/commit/81b745cdbd0cab8e52a2c61915abce2b12b48112)，[CI 46609199256](https://github.com/trade3403/gputocup-lab/actions/runs/46609199256) in_progress。性能待验收。


- V9.2 [真机 CI 46609199256](https://github.com/trade3403/gputocup-lab/actions/runs/46609199256) 2/2成功，三次词表/FFN+词表中位13.7014/10.6898 tok/s（-21.98%），max_abs .000106096/.0000400543、参考5/5，FFN新增等待31.2423ms/token（远端计算、通信及同步综合），应用字节18052/1567780。正确性通过但不采用慢路径，历史V8.5 15.0605 tok/s仍为最高中位。
- V9.3 [源码 7241c15](https://github.com/trade3403/gputocup/commit/7241c1584103f90275efd0fbdb9386859caa3f6a)，双机GQA Attention分片，每机7个Q头+1个KV头、独立KV Cache、O投影部分FP32归约，FFN保持PC05本地，固定12/4线程及同词表分片三对实测，5/5参考及logits绝对误差<=.001。候选保留未使用完整Attention权重副本，暂非最终内存优化。复用权重、原生C++、SSH loopback、共享真机互斥，不影响D1或生产Worker。[真机提交](https://github.com/trade3403/gputocup-lab/commit/8ce870de34967a58bcaf86dd36b9aaa78c4650cf)，[CI 46610155731](https://github.com/trade3403/gputocup-lab/actions/runs/46610155731) in_progress。待验收。


- V9.3 [真机 CI 46610155731](https://github.com/trade3403/gputocup-lab/actions/runs/46610155731) 2/2成功，head/Attention中位13.6361/9.16005 tok/s（-32.825%），参考5/5，max_abs .000106096/.0000944138；Attention等待36.3201ms/token、远端计算7.38547ms，应用字节18052/1567780。正确性通过但不采用慢路径；历史最高V8.5 15.0605 tok/s。
- V9.4 [源码 97861bf](https://github.com/trade3403/gputocup/commit/97861bfae92b5d537782295f0d5e11fc02c3c1db)，参考Gloo/MPICH/oneCCL源码和许可证，五台真机比较star/tree/ring AllReduce、ReduceScatter、AllGather及独立计算异步重叠；持久TCP、FP32可精确表示合成输入、896/16384/262144元素，warmup+5次。非主节点间通过PC01双SSH转发，结果只代表当前认证拓扑，不等于直连或整模型提速，不改生产Worker、不下载模型。[真机提交](https://github.com/trade3403/gputocup-lab/commit/41b95868f79c5ff1568f56b365bb5c73999966ac)，[CI 46611558185](https://github.com/trade3403/gputocup-lab/actions/runs/46611558185) in_progress。待实测。


## V9.4 验收完成，A5 暂停推进（2026-12-01）

- [CI 46611558185](https://github.com/trade3403/gputocup-lab/actions/runs/46611558185) 2/2成功，源码 `97861bfae92b5d537782295f0d5e11fc02c3c1db`，真机提交 `41b95868f79c5ff1568f56b365bb5c73999966ac`；Job 142517819224 / 142518096785，五rank FP32精确可表示合成数据校验通过。
- 3584/65536/1048576字节，五次最慢rank中位ms：Star 3.4745/47.0013/716.5897，Tree 6.0879/57.4692/734.7563，Ring 9.0326/41.4557/603.70032；ReduceScatter 4.4009/22.161484/306.085，AllGather 4.3051/21.6727/302.8604。合成独立计算串行8.256597/51.011451/720.2561ms，异步4.859536/47.054/716.520259ms，分别1.69905/1.08410/1.00521倍。当前SSH经PC01中转的拓扑下，小消息Star、大消息Ring为候选，仅通信算子结论，不是模型速度；未测试直连或千兆链路，未证明升级网络即可获得目标速度。
- V9.1–V9.4实验验收完成，FFN与Attention路径实测分别下降21.98%/32.83%，保留更快词表并行；历史双机中位15.0605 tok/s不变。后续优先考虑减少同步频率、实测网络协商速率和时延、提高本地计算/内存效率；五机AllReduce与双机根节点归约不能直接等同。20/30/40 tok/s未实现。用户要求暂停下一阶段，当前仅分析和记录，不提交V9.5代码或触发新CI，不影响独立D线。


- V9.5 恢复A5研发，[源码 7430632](https://github.com/trade3403/gputocup/commit/7430632e8a36608fffbd1f6bcd35b634026125e3)，可选AVX2/FMA四路FP32累加、可选预取，QKV/Gate-Up合并投影调度（7→4次pool调用，不减少完整权重读取），严格SSE2/AVX保留，CPU/OS能力检查和PC04回退。参考llama.cpp、oneDNN、OpenBLAS源码与许可证，无上游实现复制。PC01 4线程及PC05 12线程同模型strict/fused/OpenBLAS，PC05新增FMA/预取与8/24线程候选；三次实测完整5/5参考、logits误差<=.001，再以最快非基线native候选与strict进行三对双机词表并行对照。OpenBLAS为直接性能对照，llama.cpp/oneDNN仅源码研究，FMA改变舍入顺序；不改默认Worker、不量化、不重复传输模型、云端仅构建打包。[真机提交](https://github.com/trade3403/gputocup-lab/commit/4901e69bab7729cf9a3cef6f6b01eac2fab2ff26)，[CI 46613424843](https://github.com/trade3403/gputocup-lab/actions/runs/46613424843) pending。速度目标尚未达到，待验收。

- V9.5 首次 [CI 46613424843](https://github.com/trade3403/gputocup-lab/actions/runs/46613424843) build通过，physical因GitHub HTTPS checkout三次失败（TLS -110 / TCP443 / exit128），未执行性能测试。[真机修复提交](https://github.com/trade3403/gputocup-lab/commit/e0f6f59a1a71fd867f996d1238e724a7d7a08447)，[新CI 46615942869](https://github.com/trade3403/gputocup-lab/actions/runs/46615942869) in_progress。云端统一打包同提交测试脚本、源码和EXE，真机校验SHA256与bash语法后直接执行artifact，不再checkout；仍依赖artifact网络。原算法、模型、测试配置及精度门槛不变，待验收。


- V9.5 [真机 CI 46615942869](https://github.com/trade3403/gputocup-lab/actions/runs/46615942869) 2/2成功，PC05 strict/fma24/BLAS单机中位13.0791/13.6105/12.7913 tok/s，FMA融合24线程相对strict +4.06%；双机strict/fma24 13.5365/13.7552 tok/s（+1.62%，低于3%门槛），首步85.37/90.16ms。FP32参考5/5，误差<=.001，旧CPU回退通过；保留原双机路径，历史最高15.0605 tok/s。
- V9.6 [源码 2e0c9c9](https://github.com/trade3403/gputocup/commit/2e0c9c9d0a41d250abe83793916d6d4a8dd7e58d)，PC05保留全模型层，词表低频并行扩展至五机；同16384真实词表行校准，结合行速、可用内存及V9.1 RTT估计分片；单机/旧双机/自动双、三、五机三次对照，完整词表覆盖与参考5/5、全logits误差<=.001，按真实性能及3%门槛剔除慢组合。仅分片和校准样本传输、非整模型；非主节点经PC01认证SSH中转，未穷举所有组合或实现完整多层并行。保持生产Worker不变。[真机提交](https://github.com/trade3403/gputocup-lab/commit/98cb2e4cd51f5c17ec633e5b761da11cbe35c816)，[CI 46618209385](https://github.com/trade3403/gputocup-lab/actions/runs/46618209385) in_progress。待验收。

- V9.6 首次 [CI 46618209385](https://github.com/trade3403/gputocup-lab/actions/runs/46618209385) Windows编译失败（C2011 sockaddr 重定义，OpenBLAS windows.h 与 Winsock2 include 顺序冲突），真机未执行。[修复源码 1550da0](https://github.com/trade3403/gputocup/commit/1550da0a241c3ef47abab26c49f5f7beec14bd39)，先引入Winsock2，增加实际服务端loopback监听就绪检查，算法及验收门槛不变。[真机修复提交](https://github.com/trade3403/gputocup-lab/commit/20567efae67594c62d34ed70cd733d0f42c6941d)，[最新CI 46620002426](https://github.com/trade3403/gputocup-lab/actions/runs/46620002426) in_progress。待验收。

- V9.6 第二轮 [CI 46620002426](https://github.com/trade3403/gputocup-lab/actions/runs/46620002426) 编译成功、五机部署失败；artifact 15472452621 完整日志显示PC03/04缺分片目录。首次1/旧2/自动2/自动3机速度13.0118/13.6572/14.0541/13.5931 tok/s，参考5/5，仅单次，非最终中位。[修复提交](https://github.com/trade3403/gputocup-lab/commit/fc7143cc00f3a040dad0c81d1f34f3ccc3155c96)，[最新CI 46622452111](https://github.com/trade3403/gputocup-lab/actions/runs/46622452111) in_progress。清单独立FD3与ssh -n，逐分片部署校验、启动和就绪数量检查；保留五机完整验收、原源码与精度门槛。待第三轮结果。


- V9.6 [真机 CI 46622452111](https://github.com/trade3403/gputocup-lab/actions/runs/46622452111) 2/2成功；单/旧双/自动双/三/五机中位12.9469/13.6865/14.109/14.2195/14.3964 tok/s，参考5/5、max_abs .000106096，五机+11.20%相对单机，3%门槛选自动双机104224/47712行，非全部模型层并行。历史最高15.0605 tok/s。
- V9.7 [源码 9847a6a](https://github.com/trade3403/gputocup/commit/9847a6ad7b26ccaa5f2797361b4d4267f95155ae)，对照单机、词表、末1/2/4层+词表混合，以及双请求串行/双机独立数据并行各三轮。C++工作负载选择器以同口径实测与3%门槛选少节点；双请求含进程/加载/SSH开销，非在线服务吞吐压测。完整FP32参考5/5及logits<=.001，不改生产Worker，不传整模型，未实现在线故障调度。[真机提交](https://github.com/trade3403/gputocup-lab/commit/05152e636d70a63a7b35d7aa5c70902a7c2c2cfe)，[CI 46624563473](https://github.com/trade3403/gputocup-lab/actions/runs/46624563473) pending。待验收。


- V9.7 [CI 46624563473](https://github.com/trade3403/gputocup-lab/actions/runs/46624563473) 2/2成功；单机/词表/末1/2/4层混合中位13.684/14.6998/14.3427/13.8509/13.3752 tok/s，参考5/5。双请求串行/双机独立并行端到端7.874488465/3.928598079秒，含模型加载和进程开销，非在线吞吐。单请求选head，双请求选data2。
- V9.8 [源码 3fa3c93](https://github.com/trade3403/gputocup/commit/3fa3c9390d4fd5bae2886a8fdd8a0616a947d741)，可选Windows/Linux Worker参考fixture入口与词表传输故障本地回退，原入口保留。[构建提交 dab69a0](https://github.com/trade3403/gputocup-lab/commit/dab69a090f157ecae8b7ff2cc431017b0ec63d21)，[CI 46627061484](https://github.com/trade3403/gputocup-lab/actions/runs/46627061484) Windows/Linux构建回归运行中。完整真机测试脚本提交被安全检查拦截，尚未运行真机性能与断线恢复验收，不替换部署，不进入V9.9。

## D 线：GPU / CPU 异构引擎与低显存大模型（2026-12-01）

- **0.5B 已通过**：[CI 46636144339](https://github.com/trade3403/gputocup-lab/actions/runs/46636144339)（3/3）；Qwen2.5-0.5B-Instruct，完整 FP32，RTX 3060 Laptop，短序列/128/256 Token 自研 124.40/111.47/89.06 tok/s，固定版本 llama.cpp CUDA 76.77/77.32/56.94 tok/s。三次中位数，完整 logits/Token 校验通过。仅限本轮硬件、模型和基准配置，不代表所有模型性能。0.5B 不再新增重复优化任务；既有 [46641410802](https://github.com/trade3403/gputocup-lab/actions/runs/46641410802) 继续完成已提交的长序列测试。
- **当前 D1.5a**：先盘点五机实际可用内存、磁盘及已知模型缓存；仅准备 Qwen2.5-1.5B-Instruct。源码 [f804e19](https://github.com/trade3403/gputocup/commit/f804e197b3fcff9a28c64119b45c54190c314e27)，真机工作流 [04e9b66](https://github.com/trade3403/gputocup-lab/commit/04e9b66c4c54f4874045467f6902578a41af19bb)，[CI 46643923464](https://github.com/trade3403/gputocup-lab/actions/runs/46643923464) 提交时排队。优先复用已校验原始权重，按实际空间选择存储节点，断点续传、官方 SHA256 校验、流式无损扩展至 FP32、通用 GGUF 索引和分块全张量验收。尚未取得实际盘点、下载或推理结果。
- **后续**：1.5B、3B 优先单机低显存运行，7B 按实际容量采用内存映射、分块加载或多机分片。研究 GPU 权重常驻、CPU 卸载、张量/层分片、异步预加载、真正计算重叠及自动路径选择；完整 FP32、不使用 TF32/量化。与固定 llama.cpp 按相同硬件、模型、精度、上下文和生成长度对照，一次热身三次正式测试取中位数。记录速度、首 Token 延迟、显存/内存/磁盘、计算/传输/同步耗时及数值正确性。实际千兆网络升级后重新验证多机；不影响其他研发线，不删除其模型数据。每轮查实际 CI 日志，失败先修复，通过后推进。详细硬件信息及资源路径仅保留于私有真机研发文档。


### D1.5 model expansion update — 2026-12-01
- Qwen2.5-1.5B-Instruct pinned revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`: original verified, FP32 GGUF 6,180,808,192 bytes; all 338 tensors (6,174,857,216 weight bytes) loaded and finite in native streaming verifier. Private physical CI 46664347866 passed. This is model preparation, not inference acceptance.
- D1.5b: Windows native verification, llama.cpp CPU vs CUDA hybrid baseline at FP32, generic CUDA kernel compile; source `db24ad191d9ab05505daca16986a9b74837117a2`, private CI 46666691234 in_progress. Native generic forward still pending; no unmeasured speed claims.
- Final 0.5B long benchmark (512 prompt + 1024 decode): native 45.4584 vs llama.cpp 76.8004 token/s, 1025 matching outputs and max absolute logit error 0.000314. Further 0.5B optimization paused in favor of 1.5B, then 3B and 7B.

- D1.5b CI 46666691234: generic CUDA build and Windows build passed; real PC05 1.5B FP32 model deployment and native tensor verification passed. Strict CPU graph audit rejected a GPU compute fallback despite zero weight offload. CPU-only device selection corrected in `77f9ab3be22c5f3522f297a3f724be5e1cd3bc70`; retry CI 46674848195 in_progress, reuse verified model. No speed result yet.

- D1.5b accepted, CI 46674848195: Qwen2.5-1.5B FP32 llama.cpp CPU 4.92059437 tok/s, CUDA hybrid (18 layers) 7.79523971 tok/s, 32 prompt + 128 decode, context capacity 4096, one warmup and three measured trials. All 129 outputs matched; max absolute logit difference 3.051757812e-05. Prefill .4117534s CPU vs .5505881s hybrid. These are baseline measurements, not native engine results.
- D1.5c native runtime-shape executor source `90e0c6127c92db881537778626a1bf58673300d0`, private CI 46677017655 in_progress. Mapped CPU prefix, GPU-resident suffix and output projection, full FP32 CPU trace validation. No performance claim before physical acceptance.

- D1.5c accepted CI 46677017655: native 1.5B FP32 hybrid 9.113453172 tok/s, 16.91% above the tested llama.cpp 18-layer hybrid configuration (different output placement), median prefill .2823268s, 129/129 matched outputs, max absolute logit error .0000536441803. CPU prefix dominates internal timing. No asynchronous overlap demonstrated.
- D1.5d long test source `41a2f4433ac3b0860b46956cfa7294fef4d9c578`, private CI 46678157545 in_progress; CPU/llama hybrid/native 1024 decode with cumulative 256/512/1024 checkpoints, FP32 full-logit validation. Context capacity 4096, actual sequence 1056. Results pending.

### D1.6/D1.7 revised expansion policy
- 1.5B long CI 46678157545 build passed, process startup/cleanup failed before results; retry 46679094511 in_progress. No 1.5B migration.
- User-provided local 3B/7B original weights (reported SHA256-verified) will be reused after 1.5B acceptance. No repeated weight download; verify exact files and current resource capacity in CI. All new model storage, conversion, caches and temporaries on designated model SSD.
- Native path: preserve original BF16 compact storage, exact on-demand FP32 expansion, bounded tiles/mapped weights, FP32 computation/activations/KV, no extra quantization or TF32. Compare single-node and distributed execution with fair strict FP32 llama.cpp baselines; account for expansion, memory, device transfers and disk. Any required baseline FP32 conversion remains isolated to model SSD. No measured 3B/7B results yet.


## D1.5d acceptance / D1.5e CPU optimization (2026-12-02 UTC+8)
Run 46679094511 passed; native 256/512/1024 decode 8.333856/7.733683/6.493533 tok/s vs llama hybrid 7.252526/7.144150/7.116686; max full logits error 0.000299454, all 1025 outputs match. CPU prefix 420.741s, GPU suffix/sync 209.327s, transfer 1.502s. 4096 capacity, not filled context. D1.5e source ce0c5c685fec189d2b39291d2b3122f05ed813b5 adds AVX2/FMA CPU attention dot and contiguous value accumulation plus attention timing; original preserved. Workflow afaae7a5f1373e7333ebd5e886f65930b21811bc, run https://github.com/trade3403/gputocup-lab/actions/runs/46696024259 queued at first query. Compile and numerical/performance acceptance pending; GEMV/GEMM and projection fusion not implemented in this batch. Reuse existing model, no driver changes, shared physical lock.


## D1.5e AVX2 accepted / GEMV candidate
Run 46696024259 passed: native 8.907776/8.611481/8.315300 tok/s at 256/512/1024 vs llama hybrid 7.249299/7.133237/7.109379; max error 0.000308991, 1025/1025 matches. CPU prefix 330.810s, attention 23.609s. Next candidate c418325c56969e290193b77838bbfad01650e409 uses 12-thread native GEMV and fused row dispatch, OpenBLAS fallback and prefill GEMM retained. Per-call thread creation is a performance risk; candidate not accepted until measured. Workflow 06e028220acd425f4e2609a24a6fec74ecfd44f9; https://github.com/trade3403/gputocup-lab/actions/runs/46715506974.


## D1.5e selection / D1.5f GPU warp
Run 46715506974 passed precision (1025/1025, max error 0.000304222) but native GEMV 7.316014/7.135394/6.919346 tok/s loses to accepted AVX2+OpenBLAS 8.907776/8.611481/8.315300. Reject candidate for default; retain accepted CPU baseline. D1.5f candidate b28fe991b63f0efd180802bf12f77e1725275536 replaces shared tree attention reduction with warp shuffle, FP32 strict, cuBLAS projections unchanged. Workflow 278a104efc768b1e659f4eee1bdbaf19be4e4167; https://github.com/trade3403/gputocup-lab/actions/runs/46728373506.


## D1.5f selection / D1.5g pipeline
Run 46728373506 passed 1025/1025, max error 0.000308037; warp candidate 8.868136/8.593746/8.308183 tok/s vs accepted 8.907776/8.611481/8.315300. Retain previous kernel; no demonstrated speedup. D1.5g candidate 8e4ae726fbabd99a474100513b40077517e083e6 overlaps CPU prefix of second 16-token causal prefill chunk with GPU suffix of first; decode remains serial due token dependency. Extra intermediate output projection and thread launch may offset gains. Workflow f6e83455e0bd4e371931c30ff86bcf7dcb355f90; https://github.com/trade3403/gputocup-lab/actions/runs/46740956200.


## D1.5g selection / D1.5h compact storage
Run 46740956200 passed 1025/1025 max error 0.000301361; pipeline 8.285146 tok/s and prefill 0.376086s vs accepted 8.315300 and 0.257449s. Retain serial default. D1.5h candidate 999ed2cf478edae475fe0df9835bb36c731c4a78 packs CPU projection matrices only when exactly BF16 representable, expands to FP32 scratch via AVX2 before OpenBLAS. GPU resident FP32 unchanged; mapped source pages and scratch may offset RSS benefit. Workflow b40884f2ed779bc45a6a4f400b16f05c2e6e79f7; https://github.com/trade3403/gputocup-lab/actions/runs/46753318525.


## D1 roadmap revision — 1.5B optimization first
User directs postponing 3B/7B tests; retain verified local F-drive models untouched. Finish D1.5h compact storage; D1.5i persistent-thread fused GEMV; j memory bandwidth/cache/thread placement; k GPU matrix and operator fusion; l compact GPU weights with tiled FP32 expansion; m dynamic CPU/GPU split; n long-context attention/KV; o integrated acceptance. Compare equal FP32 workload, full logits and tokens, warmup + 3 median, RSS/VRAM/prefill/decode; retain fastest passing baseline and separately report memory tradeoffs. No quantization or TF32. Do not start 3B/7B until user authorizes after 1.5B optimization review. New workspace F, existing model unchanged.


## D1 authoritative priority revision (supersedes earlier ordering)
User-approved order: D1.5h -> D1.5l -> D1.5k -> D1.5i -> D1.5j -> D1.5m -> D1.5n -> D1.5o. Primary goal: all 1.5B weights GPU resident on PC05 6GB, remove serial CPU bottleneck. Study OpenBLAS/cuBLAS/llama.cpp principles and implement independent candidates; exact original BF16 storage, in-kernel FP32 expansion in registers/tiles, FP32 multiply/accumulate, no extra quantization or TF32. Investigate GPU operator fusion. Preserve previous passing baseline, select by real hardware measurements; failed individual candidates do not terminate a research direction. Primary acceptance 1024 consecutive decode tokens, same input/precision, warmup+3 median, full logits and token checks, long-context actual occupancy, peak RSS/VRAM, prefill. Every run must test substantive algorithm innovation or a specific bottleneck; no redundant CI. Finish all eight stages before deciding whether to start 3B/7B; keep local originals untouched and new work on F drive. Record commit/run/results for each batch.


### Revised D1 performance targets
PC05 Qwen2.5-1.5B, 1024-token continuous decode, FP32 compute: measured llama.cpp hybrid 7.1094 tok/s, accepted native 8.3153 tok/s. Research milestones 12, 15, 20 and stretch 30 tok/s; not achieved or guaranteed. Retain user-approved h/l/k/i/j/m/n/o order and postpone 3B/7B.


## D1.5h result / D1.5l first integrated candidate
46753318525 passed precision 1025/1025, max error 0.00030899; CPU compact scratch expansion 1203.05s, 2.1856 tok/s, peak RSS 9211793408 bytes; reject scratch expansion default. D1.5l candidate 4ec4a78289fce4548e6cbd5bc5545bc203514930: exact BF16 matrix packing, warp per output row, register FP32 expansion, FP32 reduction, 28 GPU transformer layers plus output, CPU embedding gather remains. Norm/bias and KV FP32. No full GPU FP32 matrix copy. First integrated test, not optimized prefill; compare prior FP32 oracle. Workflow e390449a4cd20d5e81f027162b779c20e2d51696; https://github.com/trade3403/gputocup-lab/actions/runs/46764945987.


## D1.5l full GPU breakthrough / D1.5k candidate
Run 46764945987 passed, native 65.2478/54.5656/41.0943 tok/s (256/512/1024), 1025/1025, max abs 0.000301361084, VRAM 4270 MiB, RSS 8589131776 bytes, CPU layers 0 GPU layers 28, compact bytes 3087138816, prefill 0.2607869s, load 103.9929s. Select source 4ec4a78289fce4548e6cbd5bc5545bc203514930 as new measured baseline. Same-run llama hybrid 7.1038 is FP32 storage mixed placement, not equivalent compact GPU baseline. Actual context 1056 tokens, not 4096. D1.5k candidate b1cef0e7fbcbe507bb399126ff33187a360af423 parallelizes score positions across warps and removes per-position block barriers; retains serial softmax and FP32. Workflow e5c37af72a7024f1e478ed481d6bea11e7be7904; run 46770454278. D1.5h rejected 2.1856 tok/s, 1203.05s expansion. No 3B/7B.
