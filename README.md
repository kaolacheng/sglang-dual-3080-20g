# sglang-dual-3080-20g

在 **2×RTX 3080 20GB** 上运行 **Qwen4-35B-A3B**（MoE 35B/A3B，GDN 线性注意力 + QSA 稀疏全注意力）
的生产推理栈。两个核心：

1. **小显存跑大模型，高并发 + 大上下文池**：35B 模型 TP2 进 2×20G，**4 并发、每流 100+ tok/s**，
   同时维持 **4M token 上下文池**；上下文变长时吞吐衰减很小（KV 下沉 host，device 不被上下文撑爆）。
2. **KVstream（KVA）分层显存机制**：全量 KV 权威副本驻留 pinned host 内存，device 侧只保留
   压缩索引 + resident rows + 固定 staging——把"KV 放不进显存"变成"KV 在 host、按页换入"。
   这是 4M 上下文池与低衰减的来源。该机制借鉴自 **Strata**（见下方许可声明）。

服务与推理协议（OpenAI 兼容 API、scheduler、CUDA graph 框架）继承自 **sglang**
（base: upstream `v1.0.0`）；本仓库 = sglang 补丁集 + KVstream 机制 + 监控面板。
所有图相关改动由环境变量门控，可单独回退。

## 来源与许可声明

- 推理引擎与服务协议（OpenAI 兼容 API、scheduler、CUDA graph 框架等）继承自
  [sglang](https://github.com/sgl-project/sglang)（Apache-2.0）。
- **KVstream / KVA 分层显存机制借鉴自 [Strata](https://github.com/Niko1221/Strata)**
  （消费级硬件推理引擎，其 `kv_stream` / RAM-overflow + VRAM-pool 分层 KV 设计）。
  **本仓库可能包含来自 Strata 的代码**；Strata 以 [MIT 许可](https://github.com/Niko1221/Strata/blob/main/LICENSE)
  发布，凡源自 Strata 的代码保留其原有版权与许可声明。"Strata" 名称仅用于描述来源。

## 核心一：KVstream（KVA）分层显存

代码名 `qsa-host-kv`（`--qsa-host-kv 4000000` = 4M token 池）。全量 KV 权威副本驻留
**pinned host 内存**（fp8_e5m2，K+V 各 10GB/rank），device 侧仅保留：

- 压缩索引 ~1.25GiB
- resident rows（`--qsa-kv-resident-rows 32768`，~1.09GiB）
- 固定 staging ~537MB（prefill union-gather / full-copy prefetch，捕获安全）

新增/改动模块：`srt/mem_cache/qsa_host_kv.py`（host 池、resident 环、行交换）、
`host_kv.py`（device kernel 直写 pinned host 的 scatter）、`hisparse_global_lru.py`（host LRU）、
`qsa_kv_pool.py` / `memory_pool.py` / `kv_cache_configurator.py` / `hybrid_pool_assembler.py`（池装配）、
`qsa/{config,kernel,mqa,qsa_indexer,sparse_attn}.py`（indexer 与稀疏注意力 kernel）、
`qwen_sparse_attn_backend.py`（prefill/decode 全路径 + 图捕获安全形态）、
`unified_radix_cache.py`（hicache KV 旁路——权威副本在 host，hicache 只管 mamba host 池 4GB）。

效果：上下文从 32K 涨到 4M，device 显存占用基本不变（KV 在 host），decode 速率不随上下文
长度显著衰减；31-32K 前缀深位事实召回全中（host gather 正确性）。

## 核心二：性能（2×3080 20G，实测 2026-12-23/25）

| 指标 | 实测 |
|---|---|
| decode 单流 | **180-190 tok/s**（1k 输出、真实 prompt；可预测文本如数字计数 255-263） |
| 并发（4 流） | 每流 **123-128 tok/s**（聚合 414 tok/s，max-running 4） |
| prefill 128k 冷缓存 | **~6450 tok/s**（TTFT ~20s；撤 prefill 图 + chunk 4096 + FlashInfer PCIe-IPC 跑 prefill AR） |
| 上下文池 | **4M token**（host 分层，device 不随上下文增长） |
| AIME26 准确率 | 24/30 短题、23/30 带 31K 前缀（无图基线 24/30，无回归） |
| 显存压测 | GPU free≈0 下 40 请求 0 错误；4 路并发 64k 上下文 0 OOM（chunk 4096） |
| 图片尺寸扫描 | 15/15 通过（1×1 ~ 8000×6000，1080p cap） |

测量口径：单流、temp0；decode 按 `usage.completion_tokens` 计（DFLASH 一个 SSE chunk 含多个
token，勿按 chunk 数）；prefill 为唯一 nonce 冷缓存。

**prefill 加速路径（2026-12-25 定版）**：撤掉 prefill CUDA graph（`--disable-prefill-cuda-graph`，
内因 OOM 已独立修复，图不再必要）+ `--chunked-prefill-size 4096`（图撤后解除 ≤2048 图桶约束；
4096 比 8192 慢 ~4% 但 eager 瞬态更小、扛 4 路并发 64k）+ `SGLANG_PCIE_IPC_MAX_NUMEL=33554432`
（让 prefill 尺寸 allreduce 也走 FlashInfer PCIe-IPC 而非 NCCL，+8%；NCCL 默认只接 decode 尺寸）。
对比：有图+chunk2048 ~5250 → 撤图+chunk8192+pcie-ipc ~6726（但 64k 并发 OOM）→ **定版 chunk4096+pcie-ipc ~6450 稳定**。

显存账（每 rank）：权重 ~11.6GB + QSA device ~2.95GB + prefill 图池 0.90GB（capture ~4-5s，
重放期零新增分配，图外瞬态 ~40MiB/chunk 即还）+ mamba/KV 池 + 激活余量；torch avail 1.4-1.6GB。
mem-fraction-static 0.82（0.86 挤掉 ~0.7GB avail，decode 掉到 63 tok/s）；max-running 4 比 7
省 ~315MB resident slice。

## 硬件与环境

- 2×RTX 3080 20GB（sm_86），gpu-unlock 已刷写（bf16 满速 115 TFLOPS，冷启动持久）
- 驱动 615.71.09 + dynbar1 P2P 补丁（BAR1 32G）；FlashInfer PCIe-IPC allreduce（decode +8%）
  - **必须 `--disable-custom-all-reduce`**（与 dynbar1 补丁不兼容，官方已知）
- Ubuntu，python 3.12 venv，sglang_kernel 0.4.11

## 其余补丁（按提交）

### QSA attention 进 prefill CUDA graph

上游 BCG（breakable CUDA graph）把 attention 一律留作 eager break。本补丁把 QSA prefill
attention **捕获进图**（`SGLANG_QSA_GRAPH_CAPTURE=1`）：统一慢路径（always full-copy prefetch、
固定 staging 视图）、固定 grid kernel + device 侧 seq_lens（消 pageable H2D / nonzero / 掩码索引 /
host 标量）、ck attention 显式 max_q（消 `.item()` 同步）+ 图内 zero-tail kernel、runner 按请求槽位
宽度捕获 + 静态 buffer 尾清零 + bs 守卫；多模态 prefill 进图（`SGLANG_MM_GRAPH_REPLAY=1`）。
效果：prefill 张量图池内分配（池 0.90GB capture 期定死，重放零新增分配），**外部程序占满显存时
服务不再 OOM**（压测 40 请求全过）。

> **注（2026-12-25）**：定版配置已 `--disable-prefill-cuda-graph`（内因 OOM 独立修复后图不再必要，
> 撤图 + chunk4096 + pcie-ipc prefill AR 反而更快更稳），故 `SGLANG_QSA_GRAPH_CAPTURE` /
> `SGLANG_MM_GRAPH_REPLAY` 当前 **inert**（代码保留、env 不再设）。KVstream/QSA host-KV 核心
> 与图无关，eager 下照常工作。本节描述的是图启用时的形态，供回退参考。

### MoE top-k 12 + token_alpha 校准

上游 PR #57197 手工移植 + token_alpha 校准（arXiv:2612.13386 Eq.4）：`num_experts_per_tok=12`
override + `SGLANG_MOE_TOPK_CALIB=token_alpha SGLANG_MOE_K_TRAIN=8`。
AIME26 22→24/30，思考 token -18%，prefill -6%，decode +8%。

### int8 marlin lm_head

`SGLANG_LM_HEAD_INT8=1`：lm_head [124160,2048] bf16→int8 per-channel（485→242MiB/rank，marlin kernel）。

### DFLASH 投机解码改进

draft KV ring（`SGLANG_ENABLE_DFLASH_DRAFT_KV_RING=1`）、worker_v2/spec_utils 配套调整。
block size 3，accept rate ~0.55-0.7。draft verify 图捕获内存阈值 env 门控
（`SGLANG_DFLASH_GRAPH_MIN_GB=0.8`，默认 1.0 会禁掉 draft 图；实测仅占 0.11GB）。

### 多 API key / misc

`--api-key` 逗号分隔多 key；scheduler / model_runner / triton_backend / arg_groups 配套调整。

### 稳定性修复（2026-12-24）

- **PLE 输出掩码改 in-place**（`qwen4_exp.py`）：`torch.where + zeros_like`（2×32MiB 瞬态）→
  `masked_fill_`，消除长 prefill + 图片并发时 OOM 崩溃点
- **图片/视频解码强制 CPU**（`multimodal_processor_mixin.py`）：消除主进程 cuda:0 的 256-786MiB 瞬态
- **capture 槽位宽度守卫**（`prefill_cuda_graph_runner.py`）：请求池被缩小时按
  `min(max_running_requests, 请求池行数, num_tokens)` 钳制 + 警告，防硬断言崩溃
- **多轮 prefix 命中退化修复**：`--mamba-track-interval 64`（decode 快照降到页粒度，短回复请求
  的节点也能入树）；验证 c3 命中 31488→31552、纯文本多轮 full-miss 5.6s→0.4s
- **带图 prefix 跨图片集共享**：回移植上游 PR #54426 四哨兵规则（`SGLANG_MM_PREFIX_SHARE=1`，
  新模块 `srt/managers/mm_prefix_share.py`）；跨图片集 5.9s→0.6s，无回归

### 多模态尺寸上限（模型目录配置，非代码）

`preprocessor_config.json` `size.longest_edge: 16777216 → 2073600`（1080p 像素数）。
4096² 图（~16k vision tokens）正常显存下即 OOM；上限后自动缩至 1440²，15 种尺寸扫描全过。
代价：>1080p 细节丢失。

## 最终启动配置

```bash
cd ~/models/Qwen4-35B-A3B-NVFP4 || exit 1
exec env \
  PATH="$HOME/venvs/sglang/bin:/usr/local/cuda/bin:$PATH" \
  PYTHONPATH="$HOME/.local/share/qwen-monitor/plugin${PYTHONPATH:+:$PYTHONPATH}" \
  CUDA_HOME=/usr/local/cuda \
  SGLANG_ENABLE_DFLASH_DRAFT_KV_RING=1 \
  SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT=1 \
  SGLANG_EMBED_TOKENS_HOST_OFFLOAD=1 \
  SGLANG_LM_HEAD_INT8=1 \
  SGLANG_HICACHE_MAMBA_HOST_GB=4 \
  SGLANG_MOE_TOPK_CALIB=token_alpha SGLANG_MOE_K_TRAIN=8 \
  SGLANG_ENABLE_PCIE_IPC_ALLREDUCE=1 \
  SGLANG_PCIE_IPC_MAX_NUMEL=33554432 \
  SGLANG_CHUNK_MEMLOG=1 \
  SGLANG_DFLASH_GRAPH_MIN_GB=0.8 \
  SGLANG_MM_PREFIX_SHARE=1 \
  ~/venvs/sglang/bin/python -m sglang.launch_server \
  --model-path . \
  --trust-remote-code \
  --tp 2 \
  --host 127.0.0.1 \
  --port 18080 \
  --served-model-name Qwen4-35b-a3b \
  --mem-fraction-static 0.82 \
  --max-running-requests 4 \
  --image-processor-backend pil \
  --disable-prefill-cuda-graph \
  --chunked-prefill-size 4096 \
  --attention-backend triton \
  --kv-cache-dtype fp8_e5m2 \
  --qsa-host-kv 4000000 \
  --qsa-indexer-dtype fp8_e4m3 \
  --qsa-kv-resident-rows 32768 \
  --mamba-track-interval 64 \
  --hybrid-cache-checkpoints-level 3 \
  --enable-hierarchical-cache \
  --hicache-size 1 \
  --hicache-write-policy write_back \
  --api-key '<API_KEY_1>,<API_KEY_2>,...' \
  --admin-api-key '<ADMIN_KEY>' \
  --chat-template <model-dir>/tokenizer-compat/chat_template.jinja \
  --reasoning-parser qwen3 \
  --tool-call-parser qwen3_coder \
  --speculative-algorithm DFLASH \
  --speculative-draft-model-path <qwen4-dflash2-dir> \
  --speculative-dflash-block-size 3 \
  --json-model-override-args '{"text_config": {"num_experts_per_tok": 12}}' \
  --disable-custom-all-reduce
```

要点：`--disable-custom-all-reduce` 必须（dynbar1 P2P 补丁）；`mem-fraction-static` 勿调
（0.86→0.82 白捡 ~0.7GB avail）；`--image-processor-backend pil` 必开（auto 会把图片预处理放
主进程 cuda:0）；`SGLANG_DFLASH_GRAPH_MIN_GB=0.8` 否则 draft 图被默认阈值禁用；
`SGLANG_PCIE_IPC_MAX_NUMEL` 抬高后 prefill 尺寸 allreduce 走 FlashInfer PCIe-IPC（+8%，
默认只接 decode 尺寸、prefill 回落 NCCL）；`--chunked-prefill-size 4096` 是 eager prefill
瞬态与速度的甜点（8192 快 ~4% 但 64k 并发会 OOM）。

## 监控界面（qwen-monitor，monitor/）

与 sglang 同机部署的计量网关 + 仪表盘（aiohttp，纯 HTML/JS/CSS）：

- **计量网关**（8080/8081）：按 API key 记账（SQLite daily，输入/输出 token 含缓存读），
  SSE 流式透传 + usage 解析；key 校验走外部 `access.sha256`/`labels.json`（代码零密钥）
- **仪表盘**（8787，仅 localhost）：登录制；GPU 利用率/温度/功耗/显存（按进程树归因）、
  decode/prefill 速率、每 key 用量、实时请求流（排队/prefill/decode 阶段、每序列进度）
- **telemetry 插件**（plugin/qmon_telemetry.py）：经 sglang HookRegistry 只读挂钩，Unix datagram
  上报，不携带 prompt/输出/密钥；与网关解耦
- 部署：systemd user service，独立 venv，状态目录 `~/.local/state/qwen-monitor/`

## 已知取舍

- 128k prefill -19%（vs 无图）：图化与统一慢路径代价，稳定性优先
- prefix=0 prefill 走 fp8 staging（temp0 轨迹与非图配置有分叉，AIME 持平）
- >1080p 图片细节丢失（OOM 修复代价）
- 图外 eager 区（indexer/PLE/GDN break、vision encoder）仍有动态分配面，但压测免疫外部占显存

## 补丁重打说明

所有改动在 site-packages 层（无独立仓库源）。升级 sglang 会丢失——本分支即补丁存档：
`git diff v1.0.0 dual-3080-patches` 可重打到任意 1.0.0 树。行为门控 env 独立可关：
`SGLANG_QSA_GRAPH_CAPTURE` / `SGLANG_MM_GRAPH_REPLAY` / `SGLANG_CHUNK_MEMLOG` / `SGLANG_MM_PREFIX_SHARE`。