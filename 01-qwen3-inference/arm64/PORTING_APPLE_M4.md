# 移植笔记：把 Qwen3 arm64 引擎搬到 Apple M4 Metal

把 `01-qwen3-inference/arm64/` 的纯汇编 Qwen3 引擎移植到 macOS 用户态 Metal：
宿主仍是 arm64 汇编（`metal/host.S`），GPU 计算全部由 MSL 内核（`metal/kernels.msl`）
完成，运行时 `newLibraryWithSource:` 编译。目标不是「有个 GPU 版就行」，而是
**与 CPU 构建逐位一致**（token ID、prefill logits、文本输出都一样），在此前提下
把 decode 从 CPU 的 ~56 tok/s 推到 67（Q8）/ 94（Q4）/ 107（Q4e）tok/s，
384-token prefill 到 ~1.7 s。

本文件记三件事：架构、逐位一致的关键、踩过的坑，以及调优路径与实测收益。
当前行为与命令见 `metal/README.md`；实测剖析见 `metal/PROFILE2.md`、
`metal/PROFILE_Q4.md`。

---

## 1. 架构

```
main.S / text.S / transformer.S / q4.S / matmul.S / attention.S ...   （shared/arm64，CPU 引擎原样）
        │  argv、model_init、g_ctx、dequant_row_*、compute_rope_cs、argmax 索引消费
        ▼
metal/host.S   transformer_forward（decode）· metal_prefill（4-token）· metal_init
        │  objc_msgSend（缓存的 selector）→ Metal
        ▼
Metal：device / command queue / library（运行时编译 kernels.msl）/ 28 个 pipeline
       MTLBuffer：model（mmap，no-copy）· arena（no-copy）· aux(8KB) · batch · bscr
        │  cb_begin → encode_dispatch ×N（中间 memoryBarrierWithScope）→ cb_wait
        ▼
metal/kernels.msl  gemv_* · attn_* · qk_norm_rope* · *rmsnorm_quantize* · silu_* · argmax_f32
```

### 1.1 宿主：只用 ObjC runtime

- 不写 C/ObjC 源，`sel_registerName` + `objc_msgSend` 直接调 Metal：
  `newLibraryWithSource:options:error:`、`newFunctionWithName:`、
  `newComputePipelineStateWithFunction:error:`、`newCommandQueue`、`commandBuffer`、
  `computeCommandEncoder`、`setComputePipelineState:`、`setBuffer:offset:atIndex:`、
  `setBytes:length:atIndex:`、`dispatchThreadgroups:threadsPerThreadgroup:`、
  `memoryBarrierWithScope:`、`endEncoding`/`commit`/`waitUntilCompleted`/`status`、
  `newBufferWithBytesNoCopy:length:options:deallocator:`。
- selector 在 `metal_init` 里一次 `SEL` 缓存到 `c_sel_*` 全局，之后只
  `ldr` + `bl _objc_msgSend`。
- 链接 `-framework Metal -lobjc -lSystem`（Mach-O 入口 `_main`，argv 由 dyld 给）。
- `metal_init` 在第一次 `transformer_forward`/`metal_prefill` 懒执行（`m_inited`），
  失败直接 `die()`（exit 3），没有可继续的状态。

### 1.2 运行时编译 MSL

- `kernels.msl` 以 `.incbin` 嵌进 `__TEXT,__const`（`msl_src`，末尾补 0）。
- `NSString stringWithUTF8String:` → `newLibraryWithSource:options:error:`，
  错误通过 `&err_slot` 取出，`localizedDescription` 打到 stderr。
- 只需 Command Line Tools，不依赖离线 `xcrun metal`；代价是首启编译延迟
  （百毫秒级，未用 `MTLBinaryArchive` 缓存）。

### 1.3 零拷贝 buffer

- 模型：CPU loader 的 `mmap` 区间直接 `newBufferWithBytesNoCopy`
  （`CTX_MMAP_BASE` / `CTX_MMAP_SIZE`）；arena：`CTX_ARENA_BASE` / `CTX_ARENA_SIZE`。
  统一内存下 GPU 直接读 CPU 地址空间，无 DMA、无 copy。长度按 16 KB
  向上取整（`(len + 0x3fff) & ~0x3fff`），所以调用方的 mmap/arena 要有这些
  页对齐余量。
- 其余小缓冲用 `newBufferWithLength:options:`：`aux`（8 KB，argmax 两级归约与
  attention 中间量）、4-token batch 缓冲（`bx`、`bxb`、`bqkv`、`batt`、`bgu`、
  `bxq`、`bcos`、`bsin`）、`bscr`（4 × n_heads × max_seq fp32）。
- 所有内核都拿**字节偏移**（`constant ulong &*_off`）而不是 `setBuffer:offset:`，
  这样 host 只绑固定几张表（`b_gemv`、`b_attnq`、`b_rqb`…）就能服务全部层与
  张量；指针在 kernel 内 `(device const float *)((device const char *)buf + off)`
  换算。

### 1.4 pipeline 表与 `encode_dispatch`

- `pso_names`（28 项）与 `m_pso` 一一对应（偏移 = index × 8）；host 侧用固定
  下标（如 `pso[21]` = `attn_decode_quantize`、`pso[27]` =
  `attn_decode_quantize_gqa2_t256`）。新增内核要同时改 `pso_names`、`metal_init`
  的 `cmp x24, #28` 循环上限、以及 host 用的字节偏移。
- `encode_dispatch(pso, bufs, nbufs, params, nparams, grid, threads)`：
  - `bufs[i]` 依次 `setBuffer:offset:0 atIndex:i`；
  - `params` 是 `{value, size}` 对（`.quad v, sz`）表，`setBytes:length:atIndex`
    从 `bufs 之后的 index` 开始（`add x4, x21, x26`）——内核里
    `[[buffer(nbufs+k)]]`；
  - 最后 `dispatchThreadgroups:threadsPerThreadgroup:`。
- 每类内核有静态的 `p_*` 参数表 + `g_*` grid 槽 + `t*` threadgroup 尺寸常量
  （`MTLSize` 是 3 × u64，**按引用**传）。
- `cb_begin` 建 command buffer + compute encoder；`barrier` 调
  `memoryBarrierWithScope(MTLBarrierScopeBuffers)`；`cb_wait` 做
  `endEncoding`/`commit`/`waitUntilCompleted` 并检查 `status == 4`（Completed），
  否则打印状态码并 `die()`。
- 包装函数都约定 `x19 == g_ctx`，只改自己的静态表（非可重入，但引擎单线程）。

### 1.5 每 token 一个 command buffer（decode）

- `transformer_forward(token, pos, logits)`：
  CPU 做 embed 行反量化（`dequant_row_q8_0` / `dequant_row_q4_0`）与 RoPE
  cos/sin（`compute_rope_cs`）→ `cb_begin` → `rmsnorm_quantize`(layer 0) →
  每层 9 个 dispatch（qkv gemv → `qk_norm_rope` → `attn_decode_quantize*` →
  o gemv → `residual_rmsnorm_quantize_128` → gate/up gemv →
  `silu_mul_quantize` → down gemv → `residual_rmsnorm_quantize_128`) →
  final norm → lm_head gemv → `argmax_f32` → `cb_wait`。
- 每个 dispatch 后面一个 `barrier`：单 compute encoder 内相邻 dispatch 之间**没有**
  隐式顺序保证，不插 barrier 就会读脏数据。实测 barrier 本身几乎免费
  （带/不带都是 0.52 µs），254 个 barrier 约 132 µs/token（1%）。
- 合计 **255 dispatch / 254 barrier**（Q8 与 Q4 同结构；`logits=0` 时末段换
  `vec_add`）。融合前是每层 ~19 个，已是 13。
- 权重是否 Q4 由 `m_q4_mask`（来自 `CTX_Q4_MASK`）按张量位决定：
  bit0 qkv、bit3 o、bit4 gate/up、bit6 down、bit7 embed/lm_head。**host 的层内
  偏移计算也要按同样的位算行步长**（Q8 行 `K + K/32*2`，Q4 行 `K/2 + K/16`）。

### 1.6 4-token 批量 prefill

- `main.S`（`.ifdef METAL`）对每 4 个非末尾 prompt token 调 `metal_prefill(ids, base_pos)`，
  最后一个 token 仍走单 token 产生 logits。
- 一个 chunk 一个 cb，**253 dispatch**；CPU 侧把 4 个 token 的 embed 反量化到
  `bx`、4 个位置的 cos/sin 到 `bcos`/`bsin`，然后全部走 batch 内核：
  `rmsnorm_quantize_rows`、`gemv_*_x4`、`qk_norm_rope_batch`、
  `attn_decode_quantize_batch`、`residual_rmsnorm_quantize_rows`、
  `silu_mul_quantize_batch`、`vec_add`（最后一层）。
- batch 缓冲的 `xq` 每 token 行距 `bs_xq`（按 `max(dim, hidden, q_dim)` 算
  `K + (K/32)*4` 再 64 字节对齐），host 传 `xq_stride = bs_xq`；所有 batch 内核
  必须用同一个值，否则 Q8/Q4 量化输入错位。
- 结果与单 token 路径逐位一致（logits bit-exact），所以可以安全混用：prompt 用
  x4 批量，生成永远单 token。

---

## 2. 逐位一致的关键

CPU 引擎的结果依赖**精确的操作顺序与舍入**，GPU 默认是 fast-math。几条硬规则
（都写在 `kernels.msl` 顶部与各内核里）：

1. **关掉重排**：文件开头
   `#pragma clang fp reassociate(off)`、`#pragma clang fp contract(off)`。
   否则 `(x*inv)*w` 会被改写成 `(x*w)*inv`，`fma` 与 `mul+add` 互换，直接破 parity。
2. **除法/平方根用 `precise::`**：`precise::divide(1.0f, precise::sqrt(...))`
   （RMSNorm 的 inv、量化的 `1/127`、`127/amax`）、`precise::divide(v, amax)`。
   `fast::` 版本与 CPU 的 IEEE 结果差 1 ulp，会被后续量化放大成不同 token。
3. **同归约树 `tree32`**：CPU 的 32 lane / 8 累加器归约树在 GPU 上用
   `simd_shuffle_xor` 按 (8,16,4,1,2) 的顺序折叠，lane 内累加器按 CPU 的
   `v0+v2` 分组顺序。`rmsnorm_quantize` 的多 simdgroup 版本每个 sg 仍跑同一棵树。
4. **FMA 顺序一致**：`fma(float(p), ws_f * xs_f, acc)` 中 scale 的乘法在 FMA
   外部先算，与 CPU `matmul_q8_0` 的 `fma(dot, ws*xs, acc)` 同序；v4 Q4 的
   `fma(dot_i, ws_f * xs_f, ...)` 同理。点积是纯整数（`int`/`int2` `dot4_bytes`），
   和 CPU 的 `smull` 累加一样无浮点误差。
5. **量化阈值分支逐位照抄**：`quantize_block` 里
   `if (as_type<uint>(amax) < (6u << 23)) qf = precise::divide(v, amax) * 127.0f;
   else qf = v * precise::divide(127.0f, amax);`，再 `int(rint(qf))` 并
   `clamp(-128,127)`；`amax == 0` 时整块为 0。两条路径不能合并成一条。
   fp16 scale 的 `half → float` 转换、`sb = 2 or 4` 的字节步长也照抄 header。
6. **`fast_expf` 同多项式**：`silu_mul*` / attention 里的 exp 用 `math.S` 那份
   LLVM 风格多项式（同系数、同 `EXP_LO/EXP_HI` 截断、`x < EXP_LO` 归零），
   不用 `exp()`。`silu = x / (1 + exp(-x))` 的除法也是 `precise::divide`。
7. **argmax 语义**：`argmax_f32` 用严格 `>`、按索引升序扫描（ties 取最小索引）、
   NaN 不赢；`tid == 0` 的 NaN 要污染整组（`t0_nan`），因为 CPU 串行合并会被
   thread 0 的 NaN 吞掉。索引存成 float（vocab < 2^24）。
8. **不是精度而是“精确点积”**：x4 内核把 4 个 token 的点积都算成精确整数和，
   再各自 `fma` 进累加器；没有为了省算力改成近似或把 4 个 token 合成矩阵乘
   的近似路径（`simdgroup_matrix` 的 int8×int8 会改累加顺序，未引入）。
9. **验证闭环**：`test_kernels.py` 用 NumPy 参考逐内核比（部分 `rtol=atol=0`
   的 bit-exact），`test_parity.py --smoke`（7 prompts / 56 token IDs）、
   `test_q4.py --smoke`、`make logits`（logits 逐位）、0.6B 三模型 token 与 CPU
   一致、TEXT 模式输出与 CPU TEXT 构建一致。改了任何内核先跑这一圈。

---

## 3. 踩过的坑

| 坑 | 现象 | 规避 |
|---|---|---|
| **`SEL` 宏破坏 caller-saved** | `SEL reg, sym` 内部 `bl _sel_registerName`，clobber `x0`、`x16`（以及 ABI 允许的 x1–x18）。在调用者把活值放 `x1`/`x2` 后才 `SEL`，值被冲掉 → `objc_msgSend` 传错对象。 | 宏只保证输出寄存器；在 `SEL` 之后再装 `x0/x1/x2`，或把活值放 callee-saved（x19–x28）。host.S 里所有 `objc_msgSend` 调用点都是「先 SEL 到 x9 → 再装参」。 |
| **`MTLSize` 按引用传** | 传 `&MTLSize`（3 × u64）而不是把 3 个整数塞寄存器，否则 `dispatchThreadgroups:threadsPerThreadgroup:` 读到垃圾。 | host.S 里 `t32/t128/t256/t512/t1024`、`g_*` 都是 `.quad x, y, z`，`addr x5, g_xxx` 传地址；grid 每次只改第一个 `.quad`。 |
| **`newLibraryWithSource:` 要 `NSString`** | 直接传 C 字符串指针 → 崩溃/编译失败。 | 先 `objc_getClass("NSString")` + `stringWithUTF8String:`（`msl_src`）得到 `NSString`，再 `newLibraryWithSource:options:nil error:&err`。错误详情同样要 `localizedDescription` + `UTF8String` 两步。 |
| **`float*` 偏移按元素缩放** | 内核里 `(device float*)buf + off` 会把 `off` 当元素数（×4），而 host 传的是字节偏移。 | 所有偏移都先转 `char*`：`(device const float *)((device const char *)buf + off)`；`device float *y = ...` 之后再按元素索引。kernel 参数一律 `ulong` 字节偏移。 |
| **helper 必须定义在使用前** | MSL 是 C++：`tree32`/`fast_expf`/`quantize_block`/`q8_x4_group` 定义在内核后面 → 编译报未声明。 | 把共享 helper 全放文件顶部（`fast_expf`、`tree32`、`block_dot`、`dot4_bytes`、`load4/load8_bytes`、`quantize_block` 等），内核只调用。 |
| **`xq_stride` 必须等于 `bs_xq`** | batch 内核读量化激活按 `xq_off + t*xq_stride`；host 传了别的 stride（比如 `dim` + 对齐算法不一）→ 4 个 token 里 1..3 读到别的 token 的数据，bit-exact 测试立刻挂。 | `bs_xq` 在 `metal_init` 一次算好（`max(dim,hidden,q_dim)` → `K + (K/32)*4` → 64B 对齐），所有 batch 包装都 `ldr` 同一个 `bs_xq` 填 `xq_stride`（`k_q_b`、`k_rqb`、`k_smq_b`、`k_attnb_b`、`k_gemv_x4`、`k_gemv_q4_x4`）。 |
| **grid 上限 512** | `gemv_*`/`x4` 的 grid 一律 `csel` 到 ≤512（`min(ceil(rows/k), 512)`），kernel 内必须 `ntg = threadgroups_per_grid` 做 grid-stride，否则大行数（lm_head 151936 行）漏算。 | 每个 gemv 内核都有 `for (base = tg*…; base < rows; base += ntg*…)`；host 侧别忘 `threadgroups_per_grid`。放开 512 在 Q8 decode 上实测更慢（PROFILE2 §5），默认保留。 |
| **1 个 encoder 没有隐式顺序** | 连续 dispatch 读写同一 buffer 不加 barrier → 结果随机错。 | 每次 `encode_dispatch` 后 `barrier`（`memoryBarrierWithScope(MTLBarrierScopeBuffers)`）。 |
| **`newBufferWithBytesNoCopy` 长度要页对齐** | 长度按 16 KB 向上取整；若 mmap/arena 实际映射小于取整值则越界或创建失败。 | 沿用 CPU loader 的 mmap（按页取整）与 arena 分配；失败走 `msg_buf_failed`。 |
| **Q4 行步长在 host 也要算对** | 只在内核里按 Q4 读、host 仍按 Q8 行步长算层偏移 → 层内张量错位。 | `transformer_forward`/`metal_prefill` 的层内偏移都按 `m_q4_mask` 的 bit 分支（`sub x8, x24, x23, lsr #1` 即 `K/2 + K/16`）。 |
| **`status == 4`** | `waitUntilCompleted` 后要检查 `MTLCommandBufferStatusCompleted == 4`，否则错误被吞。 | `cb_wait` 打印 `status` 后 `die()`；`METAL_DEBUG=1` 可再 dump 各阶段 16 字节。 |
| **单 token 与 x4 混用的状态** | prompt 的 4-token chunk 与最后单 token 共享 KV cache 与 arena，位置必须接上。 | `metal_prefill` 只处理 `pos+4 <= n-1` 的块（`main.S` 的 `.Lmprefill`），最后一个 token 由 `transformer_forward` 在 `pos = n-1` 跑；`k_qk_b`/`attn_decode_quantize_batch` 按 base_pos..base_pos+3 写/读 KV。 |

---

## 4. 性能调优路径与实测收益

口径：本机（Apple M4 10 核 GPU）端到端取「安静机、3 次 min」；分项用
`GPUStartTime/GPUEndTime` 的链内配对微测（见 README「测量口径」）。有并行
Worker 共用机器时绝对值 ±10–30%，所以下面的 `→` 主要看方向与量级。

| 阶段 | 改动 | 实测收益 |
|---|---|---|
| 0. 基线 | CPU arm64 引擎，Q8_0 | decode ~56 tok/s（55.7） |
| 1. 首个 GPU 版 | 单 token 每层 19 个 dispatch（未融合） | decode ~56–68 tok/s；128-token prompt 1.70 s、384-token 5.65 s |
| 2. 内核融合 | `rmsnorm_quantize`（norm+量化）、`qk_norm_rope`（Q/K norm+RoPE+KV 写）、`silu_mul_quantize`、`attn_decode_quantize`（attn+量化）、`residual_rmsnorm_quantize_128`（残差+norm+量化）；每层 19 → 13 dispatch | 非 gemv 部分从 4.54 ms/token 降到 ~1.1–1.6 ms；decode 67 tok/s 档（14.9 ms/token） |
| 3. 4-token prefill | `metal_prefill` + `gemv_q8_0_x4` 等 batch 内核；权重读一次算 4 token | 128-token prompt **1.70 → 0.73 s**（后续 0.64 s）；384-token **5.65 → 2.73 s**（后续 ~1.7 s） |
| 4. `gemv_q8_0` w8 | 4 字节 → 8 字节 `int2` 加载；16 lane/行（2 行/simdgroup，8 行/128 线程 tg） | 链内等效 48 → 58–64 GB/s（逐投影 60–67，lm_head 76.7）；gemv 链 13.18 → ~10.8 ms/token |
| 5. GPU argmax | 1 tg × 128 串行 → 1 tg × 1024 + simdgroup 两层归约 | 343 µs → 18–27 µs |
| 6. `rmsnorm_quantize` 多 simdgroup | 1 × 32 线程 → 1 × 256（8 sg 交错处理 block，phase 1 冗余算 inv 免 barrier） | 30 µs → 2.8 µs（29 次/token） |
| 7. `qk_norm_rope` 融合 | 4 个内核 → 1，24 tg × 32 | 36.3 µs → 1.7 µs |
| 8. `attn_decode_quantize` / `_gqa2_t256` | 融合量化；`gqa_ratio == 2` 走 256 线程/tg、grid = `n_kv_heads`（一 tg 两 q head） | pos=64：37.1 µs → 10–21 µs（随口径）；0.6B 16/8 走快路径 |
| 9. `residual_rmsnorm_quantize_128` | 启动 512 线程（`vec_add` 全线程，norm+量化仍 128） | 10–11 µs → 3.8–4.5 µs；56 次/token：0.56 → 0.22 ms |
| 10. Q4_0 权重 | v4 asmbin，Q4 行 `K/2 + K/16`；`gemv_q4_0`(8b) / `_16b`、`gemv_q4_0_x4` / `_x4_w8` | 权重流量 **633 → 413 MB/token**；e2e **14.9 → 10.9 ms/token**（67 → ~94 tok/s） |
| 11. Q4 embed/lm_head | `--embed-quant q4_0`（mask bit7 + `Q4_EMBED`），lm_head 165.3 → 87.5 MB | −1.1 ms/token：10.9 → **9.3 ms/token（~107 tok/s）** |
| 12. x4 16b | `rows ≥ 4096` 走 `gemv_q8_0_x4_16b`（32 行/tg） | qkv 4096×1024 **−6.3%**（103.5 → 97.0 µs）；gate_up **+7.6%**（16b grid 只 192 tg，欠饱和；留待调每 tg 行数） |
| 13. Q4_K（CPU + Metal） | `q4k.S` `matmul_q4_k`（F/G 双累加器，对齐 x86 顺序）+ Metal `gemv_q4_k`（x 码预转 float 放 16 KB threadgroup 共享缓存，88–95 GB/s）/ `gemv_q4_k_x4` | 0.6B Q4_K decode ~100–115 tok/s（8.7–10 ms/tok），prefill 384-token **1.47–1.60 s**（此前单 token 回退明显更慢） |
| 14. 批量 prefill 融合 | `attn_decode_quantize_batch`（4×heads 一格，3.3–4.6×）、`rmsnorm_quantize_rows` 256 线程（3.7–5×）、`silu_mul_quantize_batch`、`residual_rmsnorm_quantize_rows`、`qk_norm_rope_batch` v2 | 384-token prefill：Q8 2.29 → 1.70 s；Q4 2.62 → 1.62 s |
| 15. `argmax_f32` 分层归约 + `residual_rmsnorm_quantize` v3（512 线程） | 1024 次串行合并 → simdgroup 树归约；rrq 的 norm 部分 128 → 512 线程 | argmax 38 → 19 µs；rrq 14.6 → 3.7 µs（×56/token ≈ 0.6 ms） |
| 16. 宿主小项 | 热路径 ObjC selector 缓存（`metal_init` 一次解析）、`METAL_DEVICE`、`recommendedMaxWorkingSetSize` warning、`text.S`+`TEXT=1`、`sample.S` 采样 | 每 token 少 ~3000 次 `sel_registerName`；文本/采样与 CPU 构建一致 |

### 实测后决定不做的（负结果也算结论）

- **放开 grid 512 上限**：Q8 decode 的 lm_head isolated 2965 vs 2434 µs（更慢）；
  旧 PROFILE.md 的第 1 条建议作废。
- **把 Q8 x4 换成 Q4 x4 来提速 prefill**：实测 Q4 x4 不比 Q8 x4 快（322.6 vs
  318.2 µs/层，+1.4%）——x4 是 compute-bound，不是带宽-bound。
- **改 `gemv_q4_0` 的 8b grid 到 `ceil(rows/16)`**：无任何可测差异（空转 tg 立即退出）。
- **Q4 8b/16b 阈值**：`rows ≥ 32768 → 16b` 是 PROFILE_Q4 §7 的结论；0.6B 的
  o/down（1024 行）8b 好 6–13%，qkv/gate_up（4096/6144 行）两种 ±3% 平手，
  全 8b 的整链反而快 5–13%（配对比值中位数）。想改阈值只动 `k_gemv_q4` 那一条
  `cmp x4, #32768`，改完必须用 `prof_q4.py` 的「全 8b vs host 混合」配对 A/B 确认。
- **`gemv_q4_0_x4` 的阈值**是 `rows > 2048 → 16b`，否则 `_w8`（`k_gemv_q4_x4`
  的 `cmp x1, #2048 / b.hi`）。
- **Q8 单 token 16 字节加载**（`gemv_q8_16b` 原型）：lm_head 0.93–0.96×（w8 已在
  DRAM 墙），1024 行 0.82–0.90×（32 行/tg 并行度不足）。
- **转置 KV cache 布局**：只转置 v 逐位一致但 pos=64 持平、256/512 反而 −3~−8%
  （输出阶段已被 128 线程沿 d 的合并访问摊平；pos=512 时 kernel 已 ~90–97 GB/s）。
- **prefill 批量 GQA2**：逐位一致但只快 4–9%（每 kv head 的 k/v 仅 ~2 MB，第二份
  读命中 L2）→ 不接入。
- **`gemv_q4_k_x4` 的 int8 共享缓存**（K 1024–4096 存 int8 码）：逐位一致但
  384-token prefill 1.58 vs 1.59 s，无收益 → 回退，保留 K≤1024 浮点缓存 + 设备回退。

### 剩余空间（按收益排序，详见 PROFILE_Q4 §8 / PROFILE2 §6）

1. gemv 带宽效率（Q4 decode 理论还差 ~1.27 ms/token 到 82 GB/s 上限，最大单点
   gate_up / down）。
2. 长上下文 attention（pos=512 时 28 层 ~3.4 ms，占 Q4 token 的 31%）；按 key
   区间切 tg 或加宽展开。
3. ~~`residual_rmsnorm_quantize_128` 只有 128 线程~~ → 已改 512 线程 v3
   （14.6 → 3.7 µs）。
4. CPU 侧开销实测只有 ~0.08 ms/token（`/usr/bin/time -l`：n=128 时 user 0.02 s
   / sys 0.05 s，启动固定开销占大头），不是瓶颈；此前估计的 1.4–2.1 ms 不成立。
5. 更大的 prefill chunk（8/16）或 `simdgroup_matrix` GEMM tile——会改累加顺序，
   需要精度许可，当前不做。
