# sglang-dual-3080-20g

sglang **1.0.0**（base: upstream tag `v1.0.0`）上的生产补丁集：在 **2×RTX 3080 20GB** 上运行
**Qwen4-35B-A3B-NVFP4**（MoE 35B/A3B，GDN 线性注意力 + QSA 稀疏全注意力混合架构，TP2，1M 上下文）
的完整推理栈，含 QSA host-KV、prefill/decode CUDA graph、DFLASH 投机解码、MoE top-k 校准等。

本分支 `dual-3080-patches` = v1.0.0 + 14 个提交（8 组功能补丁 + 稳定性修复 + 监控面板 + 本文档）。
所有图相关改动均由环境变量门控，可单独回退。

## 硬件与环境

- 2×RTX 3080 20GB（sm_86），gpu-unlock 已刷写（bf16 满速 115 TFLOPS，冷启动持久）
- 驱动 615.71.09 + dynbar1 P2P 补丁（BAR1 32G）；FlashInfer PCIe-IPC allreduce（decode +8%）
  - **必须 `--disable-custom-all-reduce`**（与 dynbar1 补丁不兼容，官方已知）
- Ubuntu，python 3.12 venv，sglang_kernel 0.4.11

## 功能明细（按提交）

### 1. QSA host-KV（核心，14 文件）

全量 KV 权威副本驻留 **pinned host 内存**（`--qsa-host-kv 4193408`，fp8_e5m2，K+V 各 10GB/rank），
device 侧仅保留：压缩索引 ~1.25GiB + resident rows（`--qsa-kv-resident-rows 32768`，~1.09GiB）
+ 固定 staging ~537MB。新增模块：

- `srt/mem_cache/qsa_host_kv.py`：host 池管理、resident 环、prefill union-gather / full-copy
  prefetch（固定 staging、generation-bitmap 捕获安全模式）、prefill/decode 行交换
- `srt/mem_cache/host_kv.py`：device kernel 直写 pinned host 的 scatter（捕获安全）
- `srt/mem_cache/hisparse_global_lru.py`：host 池 LRU
- `qsa_kv_pool.py` / `memory_pool.py` / `kv_cache_configurator.py` / `hybrid_pool_assembler.py`：池装配
- `qsa/{config,kernel,mqa,qsa_indexer,sparse_attn}.py`：QSA indexer 与稀疏注意力 kernel
- `qwen_sparse_attn_backend.py`：prefill/decode 全路径 + **图捕获安全形态**（见提交 2）
- `unified_radix_cache.py`：**hicache KV 旁路**——qsa_host_kv 开启时 hicache 跳过 full-KV backup
  （权威副本在 host，避免双写打架与 IMA 风险；hicache 只管 mamba host 池 4GB）

### 2. QSA attention 进 prefill CUDA graph（2 文件 + 提交 1 的门控部分）

上游 BCG（breakable CUDA graph）把 attention 一律留作 eager break。本补丁把 QSA prefill
attention **捕获进图**（`SGLANG_QSA_GRAPH_CAPTURE=1`）：

- 统一慢路径（always full-copy prefetch，固定 staging 视图，淘汰动态形状 union-gather 进图需求）
- 固定 grid kernel + device 侧 seq_lens（消 pageable H2D / nonzero / 掩码索引 / host 标量）
- ck attention 显式 max_q（消 `.item()` 同步）+ 图内 zero-tail kernel（MoE amax 契约）
- runner：capture dummy 按请求槽位宽度捕获（min(max_running_requests, 请求池实际行数)——池可能被 mamba-cap 等机制缩小，12-24 实证）+ 静态 buffer 尾清零（ghost 防护）+ bs 守卫
- 多模态 prefill 进图（`SGLANG_MM_GRAPH_REPLAY=1`）：放开上游保守守卫（管道本已齐全：
  input_embeds slot / composed embeds 回填 / HC sidechannel pack-restore）
- 效果：prefill 张量图池内分配（池 0.90GB capture 期定死，重放零新增分配；图外瞬态 ~40MiB/chunk 即还），
  **外部程序占满显存时服务不再 OOM**（压测 40 请求全过）

### 3. MoE top-k 12 + token_alpha 校准（5 文件）

上游 PR #57197 手工移植 + token_alpha 校准（arXiv:2612.13386 Eq.4）：`num_experts_per_tok=12`
override + `SGLANG_MOE_TOPK_CALIB=token_alpha SGLANG_MOE_K_TRAIN=8`。
AIME26 22→24/30，思考 token -18%，prefill -6%，decode +8%。
含 `model_config.py` draft-override 修复（draft 模型 json override 泄漏 TypeError）。

### 4. int8 marlin lm_head（2 新文件）

`SGLANG_LM_HEAD_INT8=1`：lm_head [124160,2048] bf16→int8 per-channel（485→242MiB/rank，marlin kernel）。

### 5. DFLASH 投机解码改进（3 文件）

draft KV ring（`SGLANG_ENABLE_DFLASH_DRAFT_KV_RING=1`）、worker_v2/spec_utils 配套调整。
block size 3，accept rate ~0.55-0.7。
draft verify 图捕获内存阈值改为 env 门控（`SGLANG_DFLASH_GRAPH_MIN_GB=0.8`，默认 1.0 会把
draft 图禁掉；实测 draft 图仅占 0.11GB，0.8 阈值下正常捕获，decode 显著受益）。

### 6. 多 API key（2 文件）

`--api-key` 支持逗号分隔多 key（上游仅单 key）；内部健康检查用首 key。

### 7. misc（5 文件）

scheduler / model_runner / triton_backend / arg_groups（memory 字段、qwen4_exp override）等配套调整。

### 8. 稳定性修复（2026-12-24，3 提交）

- **PLE 输出掩码改 in-place**（`qwen4_exp.py`）：`torch.where + zeros_like`（2×32MiB 瞬态）
  → `masked_fill_`，消除长 prefill + 图片并发时 OOM 崩溃点（崩溃栈即 PLE where）
- **图片/视频解码强制 CPU**（`multimodal_processor_mixin.py`）：GPU decode 在主进程 cuda:0
  建 CUDA context + 每图 256-786MiB 瞬态；CPU 解码后主进程 GPU 占用归零
- **capture 槽位宽度守卫**（`prefill_cuda_graph_runner.py`）：请求池被 mamba-cap 等机制缩小
  时捕获按 `min(max_running_requests, 请求池行数, num_tokens)` 钳制 + 警告日志，防硬断言崩溃

### 多模态尺寸上限（模型目录配置，非代码）

`preprocessor_config.json` `size.longest_edge: 16777216 → 2073600`（1080p 像素数）。
4096² 图（16.7M px，~16k vision tokens）在正常显存下即 OOM 崩服务（encoder materialize
192MiB / 管线 576MiB 分配失败）；上限后自动缩至 1440²（~2025 vision tokens），15 种尺寸
扫描（1×1 ~ 8000×6000，含极端比例/超 cap/低于下限）全过。代价：>1080p 细节丢失。

## 性能（2×3080 20G，实测 2026-12-23/24）

| 项 | 值 | 备注 |
|---|---|---|
| decode（单流，1k 输出） | ~180-190 tok/s（真实 prompt）/ 255-263 tok/s（数字计数类） | max-running 4 + draft 图；按 usage.completion_tokens 计（DFLASH 一个 chunk 含多 token，勿按 SSE chunk 计数） |
| prefill 128k 冷缓存 | 5190±20 tok/s | 图配置；非图 6393（-19% 为图化代价） |
| prefill 图 capture | 0.90GB / ~4-5s | [512,2048] 桶；capture 后 avail 1.07-1.13GB |
| 重放期图池分配 | 0 | 图外瞬态 ~40MiB/chunk 即还（SGLANG_CHUNK_MEMLOG=1 观测） |
| AIME26 | 24/30（短题）/ 23/30（31K 前缀） | temp0，cap 32768；基线（非图）24/30 |
| 31-32K 前缀深位事实召回 | 全中（25%/92% 位） | 图重放 host gather 路径 |
| 显存占用压测 | GPU free≈0 下 40 请求 0 错误 | 含 128k 极端 + 持续 31K 负载 + mm |
| 图片尺寸扫描 | 15/15 | 1×1 ~ 8000×6000，1080p cap |
| MoE k12+校准 | AIME26 22→24/30 | 思考 token -18% |

显存账（每 rank）：权重 ~11.6GB + QSA device ~2.95GB + 图池 0.90GB + mamba/KV 池 + 激活余量；
mem-fraction-static 0.82（0.86 会挤掉 ~0.7GB avail，decode 掉到 63 tok/s）。
max-running-requests 4：QSA resident slice 按请求池行数分配（7→4 行省 ~315MB），avail 1.4-1.6GB。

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
  SGLANG_QSA_GRAPH_CAPTURE=1 \
  SGLANG_CHUNK_MEMLOG=1 \
  SGLANG_MM_GRAPH_REPLAY=1 \
  SGLANG_DFLASH_GRAPH_MIN_GB=0.8 \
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
  --cuda-graph-bs-prefill 512 2048 \
  --chunked-prefill-size 2048 \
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

要点：`--chunked-prefill-size 2048` 必须 ≤ 最大 prefill 图桶（否则 eager 大 chunk + 图池 = OOM）；
`--disable-custom-all-reduce` 必须（dynbar1 P2P 补丁）；`mem-fraction-static` 勿调（QSA host-KV 下
KV 池 host 固定，0.86→0.82 白捡 ~0.7GB avail）；`--image-processor-backend pil` 必开
（auto 会把图片预处理放主进程 cuda:0，256-786MiB 瞬态）；`SGLANG_DFLASH_GRAPH_MIN_GB=0.8`
否则 draft 图被 1.0GB 默认阈值禁用。

## 验证套件（~/tests，未入库）

AIME26（基线 24/30）、31K 前缀 AIME、mm_suite 图片问答 A/B、15 尺寸形状扫描、31-32K 事实召回、
ghost 多请求、fill 显存压测、128k prefill bench、形状边界扫描、decode 1k 输出基准（usage 计数）。

## 监控界面（qwen-monitor，monitor/）

与 sglang 同机部署的计量网关 + 仪表盘（aiohttp，无前端框架，纯 HTML/JS/CSS）：

- **计量网关**（8080/8081）：按 API key 记账（SQLite daily 表，输入/输出 token 含缓存读），
  SSE 流式透传 + usage 解析；key 校验走外部 `access.sha256`/`labels.json`（代码零密钥）
- **仪表盘**（8787，仅 localhost）：登录制；GPU 利用率/温度/功耗/显存（nvidia-smi + psutil，
  按进程树归因）、decode/prefill 速率（/v1/loads 差分）、每 key 用量（今日/本月）、
  实时请求流（排队/prefill/decode 阶段、每序列进度）
- **telemetry 插件**（plugin/qmon_telemetry.py）：经 sglang HookRegistry 只读挂钩
  （queue/launch/process_batch_result），经 Unix datagram 上报，不携带 prompt/输出/密钥；
  由启动脚本 PYTHONPATH 注入，与网关解耦（面板停了不拖慢推理）
- 部署：systemd user service（`qwen-monitor.service`），独立 venv，状态目录
  `~/.local/state/qwen-monitor/`（access.sha256 / labels.json / usage.sqlite / events.sock）

## 已知取舍

- 128k prefill -19%（vs 无图）/ -5%（vs 图+eager attention）：图化与统一慢路径代价，稳定性优先
- decode ~180-190 tok/s（真实 prompt，max-running 4 + draft 图）：avail ~1.4GB 高于 1.2GB 健康线
- prefix=0 prefill 走 fp8 staging（与 decode 数值语义一致；temp0 轨迹与非图配置有分叉，AIME 持平）
- >1080p 图片细节丢失（OOM 修复代价）
- 图外 eager 区（indexer/PLE/GDN break、vision encoder）仍有动态分配面，但压测免疫外部占显存
- **多轮会话 prefix 命中退化（已修文本部分，2026-12-24）**：mamba 状态快照默认每 256 token
  一次，命中前缀后短 extend（<64）+ 短 decode（<256）的请求 `mamba_last_track_seqlen=None`
  → 完成时 `effective_cache_len=0` → 整节点不插入树 → 下一轮从旧页重 prefill。
  **修复：`--mamba-track-interval 64`**（=page_size，decode 快照降到页粒度）。验证：
  c1 miss→c2 命中 31488→c3（含 c2 回复）命中 **31552**（修复前恒 31488）；纯文本多轮
  t6 从 full-miss 5.6s → 命中 0.4s。代价：快照频率 ×4（~31MB/次 D2D，可忽略）
- **带图请求 prefix 完全隔离（已修，2026-12-24）**：1.0.0 `bind_multimodal_cache_namespace`
  把带图请求 cache_salt 设为图片集合哈希，radix 按 salt 分区——每换图片集全量重 prefill
  （[P31.5k,img1]→5.9s、+img2→5.9s）。**修复=回移植上游 PR #54426 四哨兵规则**
  （`SGLANG_MM_PREFIX_SHARE=1`，新模块 `srt/managers/mm_prefix_share.py` + schedule_batch
  门控分支）：qwen_vl 处理器已把 identity 派生的 4×62-bit 哨兵循环写进图片 span，
  全 span 绑定时回落 plain salt——文本前缀跨图片集共享，媒体段靠哨兵 token 自区分。
  验证：跨图片集 5.9s→0.6s（cached 31488/31552/31680），同图组/纯文本无回归，
  图片问答/数学正确性通过。session/input_embeds/扫描失败自动回落原行为。
  上游 tier-2/3（media_prefix/MediaCacheProof）被架构门控排除（需 Qwen2.5-VL/无 mamba/无 spec），
  tier-4 是我们场景的最小正确解

## 补丁重打说明

所有改动在 site-packages 层（无独立仓库源）。升级 sglang 会丢失——本分支即补丁存档：
`git diff v1.0.0 dual-3080-patches` 可重打到任意 1.0.0 树。行为门控 env 独立可关：
`SGLANG_QSA_GRAPH_CAPTURE` / `SGLANG_MM_GRAPH_REPLAY` / `SGLANG_CHUNK_MEMLOG`。