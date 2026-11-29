# 我们相对上游 PrismML-Eng/llama.cpp 的私有部分

定位：**这是 `prism` 分支的分支**。上游的改动照单全收，我们的改动单独记账。
每次同步上游时按这份清单核对，少一项就是能力丢了。

同步上游用 `prism` remote（已配好）：

```bash
git fetch --depth=1 prism prism          # 只拿最新一个提交,够 diff
git diff --ignore-cr-at-eol prism/prism:ggml HEAD:code/ggml     # 看差异
```

---

## 一、私有实现（上游没有，合并时必须保留）

### 1. q3_0 — 3-bit K/V 缓存类型

14 B/块（2 B f16 scale + 12 B 顺序 3-bit 位流）对 q4_0 的 18 B，省 22%。
只是缓存类型，`-ctk q3_0` 切换，量化在线做。

| 文件 | 加了什么 |
|---|---|
| `ggml/include/ggml.h` | `GGML_TYPE_Q3_0 = 43` |
| `ggml/src/ggml-common.h` | `block_q3_0`、`QK3_0`、`QR3_0`、`QI3_0` |
| `ggml/src/ggml-quants.c/h` | `quantize_row_q3_0_ref` / `dequantize_row_q3_0` |
| `ggml/src/ggml.c` | type_traits + `quantize_chunk` case |
| `ggml/src/ggml-cpu/quants.c/h`、`ggml-cpu.c` | CPU 侧注册 |
| `ggml/src/ggml-cuda/common.cuh` | `q3_0_unpack3` + type_traits |
| `ggml/src/ggml-cuda/cpy-utils.cuh`、`cpy.cu` | 双向编解码 + dispatch（**KV 写入路径**） |
| `ggml/src/ggml-cuda/convert.cu`、`dequantize.cuh` | 反量化，6 个 dispatch |
| `ggml/src/ggml-cuda/set-rows.cu` | set_rows 量化写 |
| `ggml/src/ggml-cuda/ggml-cuda.cu` | F32↔Q3_0 拷贝白名单 |
| `ggml/src/ggml-cuda/fattn-common.cuh` | `vec_dot_fattn_vec_KQ_q3_0` + `dequantize_V_q3_0` + 两个分发分支 |
| `ggml/src/ggml-cuda/fattn.cu` | 白名单 + `FATTN_VEC_CASES_ALL_D(Q3_0,Q3_0)` |
| `common/arg.cpp` | `-ctk/-ctv` 白名单 |
| `ggml/cmake/common.cmake` | `FA_TYPES` 加 q3_0 |
| `template-instances/generate_cu_files.py` | `TYPES_KV` 加 q3_0 |
| `template-instances/*q3_0*.cu` | **31 个**（16 mma + 15 vec），脚本生成 |

缺任意一环不会报错，只会**静默回退到 f16 中转**——显存省了、速度全丢。

### 2. 分层 KV（`--kv-vram-cells`）的完整实现

上游 #319 是另一套更简单的版本。**我们的更细，不要被它覆盖**：

| 机制 | 位置 |
|---|---|
| `cuMemCreate` HOST location + 一个 VMM range | `ggml-cuda.cu`（`ggml_backend_cuda_tier_alloc`） |
| staging alias（tail 拷进 VRAM staging，op 读 alias） | `ggml_cuda_tier_stage_pages` |
| `set_rows` 重定向到 staging（写不别名读） | `ggml_cuda_tier_unalias` |
| 跨 op 异步预取（copy engine 搬下一个 op 的 host 行） | `ggml_cuda_tier_graph_begin` |
| 四个子开关 | `features.ini` 的 `GGML_CUDA_KV_TIER_*` |
| tier 大小 | `llmserver.bat` 的 `CELLS` ← `CTK`/`CTV` |

上游 #319 的效果描述只有"prefill reads the tail once per op"（146→280 tok/s at 180k），
我们已经有这个，还有他们没提的 redirect 和 prefetch。

### 3. 其它私有改动

| 文件 | 改动 |
|---|---|
| `llmchat/chat.py` + `README.md` | 渲染帧三件套（system/think/effort）、思考块回填、`--no-sys` |
| `tools/server/server-context.cpp` | **槽位续接修复**：`mem_pos_max + 1 >= n_past` 取代 `pos_min == 0`；`acc per pos` 上 INFO |
| `ggml/src/ggml-cuda/mmvq-ptq1_0.cuh` | `PTQ1_0_PT_ROWS_68`（默认 1，行为不变） |
| `llmserver.bat` | `CELLS` 由 `CTK`/`CTV` 推导、`REBUDGET=2048` |
| `features.ini` | 开关集合（数字全部移到 bat） |

### 4. 草稿门控旋钮（默认关，已实测无收益）

机制是上游的：`--spec-draft-p-min` 在 `prism:common/arg.cpp`、`palmer:common/arg.cpp`
都有，两处门控在 `speculative.cpp` 里，上游默认 `0.0f` 即关闭。**我们加的是三个旋钮**
（上游 `common/` 里 grep 命中 0）：`--spec-draft-p-temp`（`p' = p^T` 幂修正）、
`--spec-draft-p-min-keep`（前 N 步不许砍）、`--spec-draft-temp-scale`；另外把上游硬编码的
`top_k = 10` 参数化成 `--spec-draft-top-k`。`spec_retune()` 因此多一个 `top_k` 形参，
两处调用点传 `params.top_k`。

2026-11-02 实测（Qwen3.8-27B MTP / q3_0 K+V / 24k 名单 / draft_n 4 / n_predict 400 /
每版 5 轮丢首轮，草稿分布取自 `LLAMA_MTP_DRAFT_LOG`）：

| 配置 | tg | 草稿步/轮 | stop | 第 0 步就停 |
|---|---|---|---|---|
| 基线 `p-min=0` | 57.2 | 2.90 | 0% | — |
| `p-min .45` + `p-temp 1.6` | 55.3 (−3.4%) | 2.83 | 18.7% | 15.8% |
| 再加 `p-min-keep 2` | 58.1（噪声内） | 3.01 | 6.9% | 0% |

**结构上就没有空间**：每轮 48 ms，其中目标 forward ≈32 ms、草稿一步 ≈5.4 ms。砍对一步
省 5.4 ms，砍错一步少一个 token、多跑一整轮 48 ms，盈亏平衡需要 **89% 的准确率**；
而门控读的是草稿自己的 top-1（中位 0.954），实测接受率只有 59%（1.70/2.90），标定严重
偏乐观，够不到 89%。所以 keep=0 时必然为负，加 keep 只是把亏损搬回噪声里。

结论：**默认全关，不写进 `features.ini`**。换 drafter 或换模型后可以再测，入口还在。

---

### 5. 记忆层（memory，已落地）

给引擎加可插拔记忆层：`--memory mem-wiki.gguf [mem-skills.gguf ...]` 按序加载记忆数据库，
命中后把条目 token 包进 `<knowledge>` 块注入 prompt 头（视觉塔 `--mmproj` 同款范式，非上游）。
**只增不改**：`LLAMA_MEMORY=0` 或无 `--memory` 时完全退化上游，既有模型行为不变。

| 文件 | 加了什么 |
|---|---|
| `features.ini` | `LLAMA_MEMORY` 总开关、`LLAMA_MEM_REQ_TOGGLE` 请求级开关、`memory/mem-*` 样例 |
| `common/common.h` | `common_params_memory`（paths/encoder/threshold/margin/top_k/budget/mode/rerank/req_toggle） |
| `common/arg.cpp` | `--memory`(可重复) `--mem-encoder` `--mem-threshold` `--mem-margin` `--mem-topk` `--mem-budget` `--mem-mode` `--mem-rerank` `--mem-req-toggle` |
| `tools/mem/`（新库 `mem`） | `mem.h` 接口、`mem-loader`（v1 f32 / v2 int8+scale）、`mem-retrieve`（点积+边距）、`mem-encoder`（塔，CPU-only）、`mem.cpp`（`<knowledge>` 包装、pinned、预算） |
| `tools/server/server-context.cpp` | `memory_enabled()`、加载库并注册、注入块、`--mem-req-toggle` 生效点 |
| `tools/CMakeLists.txt`、`tools/server/CMakeLists.txt` | 链接 `mem` 静态库 |

两种关闭粒度：

| 开关 | 默认 | 关掉之后 |
|---|---|---|
| `LLAMA_MEMORY=0` | 1 | 完全不加载、不注入，等价上游 |
| `LLAMA_MEM_REQ_TOGGLE=0` / 无 `--mem-req-toggle` | 1（本项目） | 忽略请求体里的 `{"mem": false}`，每请求照常注入 |

请求级开关代码位置（唯一一处）：

```cpp
const bool use_mem = ctx_server.mem != nullptr &&
    (!ctx_server.mem->req_toggle() || data.value("mem", true));
```

用于 A/B 工具：同一 prompt 发两次，一次 `{"mem": false}` 得无记忆基线。

v2 数据格式（`mem.version=2`）：`mem.key` 为 int8×256 + `mem.key_scale`，另有
`mem.title_tokens/title_offsets`、`mem.tag_tokens/tag_offsets`、`mem.pinned`。
v1（f32 key）仍可加载，靠 `mem.version` 分派。

合并核对：上述 arg 仍在、`features.ini` 两个开关仍生效；`LLAMA_MEMORY=0` 时行为必须与上游一致。

---

### 6. 编译速度：`GGML_CUDA_FA_SLIM`（默认开）

FlashAttention 只编译本 fork 用到的 5 种 K/V 组合（`q3_0` / `q4_0` / `q8_0` / `f16` /
`bf16`），不再按 `GGML_CUDA_FA_QUANTS=all` 把 64 种全实例化一遍。

**省的是编译时间。** `ggml-cuda` 一共 259 个编译单元，其中 `fattn-*.obj` 有 147 个、占 57%；
每种组合都要把同一批模板重新实例化，64 → 5 是 **12.8 倍**的差距。首次全量构建从约
**1 小时降到 10–15 分钟**。增量编译不受影响：改 `server-context.cpp` 这类只重编 server，
FA 不动，两种情况都是 50 秒左右。

副产品是包体积：`ggml-cuda.dll` **440 MB → 318 MB**（−122 MB）。

**与显存无关。** 显存 = 权重（5.80 GB 固定）+ KV cache（每 token 字节数 × 上下文）+ 计算
缓冲。裁内核只让 CUDA module 少几十个代码段，量级几 MB 到几十 MB；换 KV 类型才是大头
（`q3_0` 14 KB/token vs `q4_0` 18 KB/token）。

默认开，因为本项目的部署只用 `q3_0` / `q4_0`，视觉塔走 f16/bf16，`q8_0` 兜底；`q4_1` /
`q5_0` / `q5_1` 在这套环境里用不上。别人要跑这些量化就关掉：
`cmake -DGGML_CUDA_FA_SLIM=OFF`（首次编译预留一小时）。

---

## 二、已从上游同步的（不用再挑）

| 上游 | 内容 | 落点 |
|---|---|---|
| `4c3c02b9` #308 | FA 8 列 config `nbatch_fa 64 → 32` | `fattn-mma-f16.cuh` |
| `b8639015` #378 | graph key 混入首节点 `ne[]` + `n_nodes` | `ggml-cuda.cu` |
| `23f6463d` #380 | thin F32 走 mmvf 到 8 列（+6% MTP） | `mmvf.cu` |

已在代码里注明 `Upstream PrismML-Eng/llama.cpp <sha>, ported <date>`，搜这个前缀就能找到全部。

---

## 三、同步上游的规矩

1. **先看差异分类**，不要直接 merge：
   ```bash
   git diff --ignore-cr-at-eol --numstat prism/prism:ggml HEAD:code/ggml
   ```
   新增为 0 的文件 = 纯上游新增，可以整文件覆盖；
   删除为 0 的 = 我们独有，不要动；
   两边都有数 = **冲突区，必须逐 hunk 看**。

2. **冲突区只有 3 个**（2026-10-25 盘点）：
   `ggml-cuda.cu`、`fattn-mma-f16.cuh`、`mmvq-ptq1_0.cuh`。
   前两个的冲突来自 q3_0/tier KV，第三个来自 `PT_ROWS_68`。

3. **不要为了"差异归零"合入我们用不到的代码**：PQ2_0 的 Hopper 内核
   （`mmq-pq2-j128.cuh`）、`gated_delta_net_l8.cuh`（上游自己 0.99–1.02×）、
   `norm.cu` 的 Hadamard 融合（27B neutral）。这些留着只会扩大维护面。

4. **合并后跑一遍 `features.ini` 自检**：每个开关都得有代码在读。
   开关还在、行为没了 = 对应实现被覆盖了。这是最省事的回归。

---

## 四、当前差异（2026-10-25 11:10）

`ggml-cuda` 忽略 EOL 后：

| 类别 | 文件数 | 行数 |
|---|---|---|
| 上游有、我们没有（可整文件拿） | 11 | 1773 |
| 我们有、上游没有（q3_0 相关） | 7 | 141 |
| 双方都改（冲突区） | 16 | — |

11 个纯上游文件里，值得拿的只有 `top-k-select.cuh`（296）+ `top-k.cu`（19）和
`cpy.cuh`（12）；`mmq-pq2-j128.cuh`（921）是 9B 的 PQ2_0 prefill，为 9B 线可以拿；
剩下 500 多行是上面第 3 条说的"故意不要"。
