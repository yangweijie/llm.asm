# 第一性原理 GPU 推理优化决策规程

> 适用范围：Apple M4 / Metal 单 token decode（可迁移到同类统一内存 GPU）。
> 本文不是技巧清单：每条规则给出**代价项、迁移层、判据、失效边界、一手证据**。
> 一手素材 = 硬件/ISA 规范、生产内核源码、原始台账与测量输出；不以 `findings.md` 或总结为据。

## 1. 代价模型（先立模型，再谈手段）

单 token decode 时间分解为：

```
T = max(计算时间, 必读字节 / 可达带宽, 流式字节 / 设备可达带宽)
    + dispatch 开销 + 串行关键路径
```

五个可测量量，缺一不可（第三个是本轮新增：权重放不进 RAM 时，设备成为独立的上限）：

| 量 | 测量方法 | 本仓库一手数据 |
|---|---|---|
| **必读字节** | GGUF/q4idx 张量表逐项求和 | qwen35 `938,502,144 B/token`（`qwen35_gguf.py` offset 审计 426/426 匹配，payload `938512384`）；qwen4 `413.03 MB/token`（`PROFILE_Q4.md:244`）、pass `2.005 GB`（`VERIFICATION.md:21`） |
| **可达带宽** | 隔离流式读探针，不是理论峰值 | M4 同机流式上限 `80–84 GB/s`（`PROFILE_Q4.md:244`）；qwen35 18 步链内有效 `~50.4 GB/s`；VERIFICATION C5 实测 `60.9 GB/s` 上限的 `59.6%`（`VERIFICATION.md:21`） |
| **dispatch 开销** | 逐内核微秒 × 次数 | qwen4 `255 dispatch`，gemv 6307 µs / 非 gemv 907 µs（13%）（`PROFILE_Q4.md:161-176`）；C shim 使单次重放 `4.5 µs → 0.7 µs`（`.auto/log.jsonl` S4-E15） |
| **设备可达带宽** | `F_NOCACHE` + `preadv` 在**未被触碰**的偏移上做 bs × 队列深度扫描 | Pack-of-Pups（USB SSD、HFS+、91% 满）：4 KiB 0.05 / 256 KiB 0.56 / 1 MiB 0.85 / 16 MiB 1.05 GiB/s（QD1）；**1 MiB @ QD32 = 1.20 GiB/s（10 Gbps 链路上限）**；我们真实的 566 KiB 随机记录 QD1 **0.12**、QD8 0.98、QD16 1.01（`tools/pups/prof_storage.py curve`） |
| **串行关键路径** | 按依赖图找最长链 + CPU/GPU 重叠窗口 | qwen4 forward2 CPU-only `1.61 ms` 与 draft GPU `6.4 ms` 并行化（S5-E6/E7）；qwen35 单 command buffer `564 dispatch` |

**第零分叉（先问，最容易问错）**：权重能不能全部常驻？16 GiB 机器上 `roles 3.2 GB + state 0.9 GB + MTP 0.46 GB` 之外，8.7 GB 的三值专家放不下 —— 此时"每 token 从设备读多少字节"和它的队列深度才是主项，GPU 侧的常数争夺全部是次要的。判据：`流式字节 / 设备带宽` 是否与 `T` 同量级。

**第一分叉**：若 `必读字节 / 可达带宽` 已接近 `T` 的 80%+，则任何不减少字节或不提高该带宽的手段都是常数项争夺；此时唯一结构性杠杆是**改变算法使每 token 的必读字节数变化**（如多 token 共享权重 / 投机解码）。

## 2. 按可迁移性分五层（不是"算法 vs 数据结构"二分）

| 层 | 与什么无关 | 作用机理 | 判据 | 已验证实例 |
|---|---|---|---|---|
| **A 代数/数据流** | 与硬件、模型都无关 | 沿数据流边消除中间读写；同一激活被多个权重复用时只算一次 | 边无 fan-out 或 fan-out 可合并；融合后并行度不低于被融合内核 | `q35_add_rmsnorm_w` / `q35_silu_fwht` / `q35_gdn_gate_fwd` / `q35_gemv_f32_ba`：`701→564 dispatch`；qwen4 `q4_gdn_conv_step`、`q4_gdn_norm_gate`（S4-E1/E2） |
| **B GPU 微架构** | 与模型无关、与硬件强相关 | 提高 bytes in flight、降低每字节指令数、减小 barrier 作用域、控制占用率 | 目标内核处于指令/延迟受限而非饱和 DRAM；线程组内存预算不压低占用率 | `q35_gemv_ptq1_lut`（`kernels_qwen35.msl:100`，移植自 `llama.cpp-PrismML/ggml/src/ggml-metal/kernels/mul_mv.metal:1518` 与 `dequantize.h:202`）：half 次正规 LUT 把每 trit 的乘/取整/分支降为 1 次 FMA，lm_head `4.620→2.323 ms`（`59.9 GB/s`）；FWHT 改 256 线程 + `simdgroup_barrier`（`kernels_qwen35.msl:13`）`3.06→1.21 ms`；RMS 改 128 线程 4-warp（`kernels_qwen35.msl:201,218`）`1.93→1.03 / 0.95→0.51 ms`。**同法迁移到 CPU NEON**：`q35_asm.S` 用 `mul.8b` 取 mod-256 + `umull/shrn/scvtf/sshll2/fmla` 一次解 8 个三值，`test_q35_asm.py` 在 256×2560 上比 numpy 参考快 `118×`（`0.0967 ms` vs `11.42 ms`，`1.5 GB/s` 单核）——角色是独立 CPU oracle，不是生产 decode 路径（CPU 单核 1.5 GB/s vs Metal 链内 ~50 GB/s） |
| **C 运行时/系统** | 与模型无关、与 OS 强相关 | 消除页对齐拷贝、降低每次提交/编码开销、让 CPU 与 GPU 重叠 | 存在串行 CPU 窗口或小 dispatch 风暴 | 16 KiB 页对齐 `buffer_nocopy`（`qwen35_host.py:84-108`，`base=11026432, delta=11104, size_aligned=938524672`）；C shim `0.7 µs/dispatch`（S4-E15）；CPU 编码与 draft GPU 重叠（S5-E7，配对 `−2.0~2.7%`）；GPU argmax 免 1 MB 回读（S5-E8，`−1.9%`） |
| **D 数据结构/表示** | 与模型强相关 | 每字节编码更多有效信息；状态按内核消费布局存放；缓存键语义正确 | 改动前后位级或受控容差可证；不得靠重排破坏现有内核的连续行读 | PTQ1_0 28 B/128 值 base-3 打包（`dequantize.h:202`）；GDN 状态 j 连续复用 `q4_gdn_rec`（`kernels_qwen4.msl:863-891`，`QWEN35_BONSAI_SPEC.md:363-379`）；FWD_K 按激活张量身份缓存（F2，`src/llama-graph.cpp:1600-1607`） |
| **S 存储层级** | 与模型无关、与设备/OS 强相关 | 让"必读字节"要么变成缓存命中（RAM）、要么以设备曲线的**最优点**（大请求、高队列深度）流式读入 | 命中率 × 每次未命中的字节可解释 `T` 的存储项；放大因子（设备实读 / 逻辑必读）≈ 1 | Pack-of-Pups：专家 LRU（64 token 里 20,480 次选择只有 2,023 个不同对 = 90.1% 重复）+ 缺失切片展平成 48 个 `preadv` 交给常驻 16 线程池、`F_NOCACHE` → 稳态 226 → 109.8 ms/token；`iostat -Id disk6` 对账放大 **1.07×**（`prof_storage.py reconcile`）。4B Bonsai 的对照：0.94 GB 全常驻 → 50–60 GB/s，与存储项无关 |

## 3. 失效边界与反例机理（必背）

| 手段 | 失效条件 | 机理与一手证据 |
|---|---|---|
| 提高并行度（split-K / warp-per-row） | 系统已饱和、或单线程工作量翻数倍 | S5-E2 `qg` 孤立 `189.7→155.9 µs`，链内 `35.59 vs 35.60`；S5-E5 `q4_gemv2_split4k` 孤立 `1.27×`，链内 `36.06 vs 36.35`（+0.02 ms，3/6）；qwen35 32-lane 合作 GEMV 在 K=2560 上 `0.65×`（x 读取放大）。**孤立计时只能用于否决，不能用于确立。** |
| 减少字节但增加单线程计算 | 1 线程/行、少数几行、4× FMAs | S5-E11 `eh_proj` 4-stream 融合少读 `14 MB`，链内 `+1.44%`（2/6 胜）；S2-E13 warp-per-row 小投影 discard |
| 融合到过大的线程组 | 线程组内存挤占占用率 | qwen35 FWHT+matvec 融合：数值正确 `≤1.9e-7`，但因 `4×512` 线程组内存 + 7 次 barrier，lm_head `15.64 vs 0.40 ms`（`39×` 慢） |
| 4B 经验迁移到 Qwen4-35B-A3B 的两条否决 | 源模型已做等价优化或瓶颈不在该层 | PLAYBOOK 的稳态逐内核剖析（`forward2_encode` 1134 dispatch，预热后 76.8 ms）：`q4_moe_gu8_2` 11.96、`q4_gemv2_split` 9.03、`q4_gemv2wr_2` 8.76、`q4_hc_norm4_w2` 6.78 ms；2.005 GB/pass @ 35.3 GB/s = 60.9 GB/s 上限的 58.0%。① 4B 的 128 线程 4-warp RMS 迁到 `q4_hc_norm4_w2_4w`：0.0837→0.0879 ms（无收益，回退）；② 4B 的 LUT 消乘/减迁到 MoE 主力 IQ1_S（`fma(dl, g_bits, dl*(delta-1))`，relerr 8.2e-7）：0.0882→0.0864 ms（1.02×，低于分辨率，回退）。结论：4B 的 2–3× 来自 PTQ1_0 每 trit 7 条指令的原始解码而 IQ1_S 早有 `iq1s_pack` LUT 与 `q4_u32` 宽读；qwen4 的 MTP 已是「学习草稿 + 0.9 接受率」的更强多 token 方案 |
| 降低每 token 必读字节（多 token 共享权重验证） | 状态类内核（GDN 递推/注意力）随 token 数翻倍，吞掉权重字节减半的收益 | qwen35 字节账本 938,502,144 B/token（FFN 52.8%、GDN 23.5%、lm_head 14.8%）；n-gram 零权重草稿在散文上 n=2 匹配率 28.3%、总体接受率 16.5%，重复文本 66.9%/50.4%。两个 2-token 共享权重 GEMV 门：`lut2`（单 128 线程组算 2 token）lm_head 3.69→4.51 ms（0.82×，寄存器压力）；`lut2s`（2 simdgroup 各算 1 token 共享权重读）lm_head 4.13→3.08 ms（1.34×）、ffn_gate 0.90×，数值 ≤1.8e-7；但非 GEMV 5→10 ms 抵消收益，且需重写 2-token 状态内核与回滚 → 否决 |
| 改变归约顺序的融合 | 深层递推会放大单层 1e-7 差异到全模型 logits 门之外 | qwen35 `q35_add_norm_fwd`（256 线程 10 元素/线程 RMS + 同序 FWHT，564→500 dispatch）：单层 vs 两步仅 `max|Δ|=7.15e-7`，但经 24 层 GDN 状态反馈后 19-id 末位 logits `max|Δ|=0.5086`（门 0.10），已回退。**门必须打在全模型 logits 上，不能只打单层** |
| 融合到并行度不匹配的阶段 | 需要全组归约却只按通道切分 | qwen35 `q35_silu_fwht` / `q35_gdn_gate_fwd` 成功（两者都是 512 元素/线程组、同构 FWHT）；qwen4 S4-E19 `q4_row_dot` 2-block 展开 discard |
| 增大每线程展开度 | 寄存器溢出 / 在途 load 不变反而串行 | S5-E3 8-block `hc_down` 赢（bit-exact，`53.5→44.7 µs`，4/4 胜），U=16 溢出回退；S4-E19 2-block `q4_row_dot` 输 |
| 向量化 trit 解包的边界条件 | 补零字节会被解成 trit 0 → 权重 `-1`；字节步进与浮点步进混淆 | arm64 `q35_asm.S` 实测两处：① `x` 每块步进是 `128 f32 = 512 B`，写成 `lsl #7`（128 B）在多块时串位；② stage 3 的 qh 向量补零会产生虚假 `-1` 贡献，须用中性填充字节 `0x7f`（在 p3=1,3,9,27 下 digit 恒为 1 → 权重 0）。Apple 汇编器另有 `fmov v.4s,wzr`、`mul` 立即数、`scvtf` 宽度等语法限制，须用 `movi`/`add lsl #1`/`sshll+scvtf` 替代 |
| 离线权重重排 | 行字节连续读已平铺扇区，或改动被 Off Limits 禁止 | qwen4 重排 `models/**` 被禁且无收益（`.auto/prompt.md:324`）；qwen35 PTQ1_0 行字节仅 16 B 对齐，不可假定逐行 32 B 对齐或向量化（`QWEN35_BONSAI_SPEC.md:435`）；实验内核 `q35_gemv_ptq1_0_v2` 寄存器 hoist 0.78–1.12×、`_v3` 3-bit 表 1.01–2.11×、`nr0=8` 正确但更慢 |
| **用 mmap 缺页做冷流式读** | 权重放不进 RAM、需要按需流式 | 缺页驱动的 readahead 等价于 **QD1**，正好落在设备曲线最差点（我们 566 KiB 随机记录 QD1 = 0.12 GiB/s，QD8 = 0.98）；冷 mmap == 冷 pread == `F_NOCACHE`（都 0.33 GiB/s）证明瓶颈是设备而非系统调用方式，但**并行度**差 8×。必须显式 `preadv` + 线程池 |
| **零拷贝槽位池（缓存放在 GPU 槽里）** | 缓存总量逼近机器内存 | 命中只改 rowmap、未命中 pread 进槽，热态确实赢（贪心 109.8 → 82.2、投机 92.2 → 60.4 ms/token）；但 6.2 GB 池在 16 GiB 机器上触发内存压缩，**冷 token 从 0.45–0.85 s 涨到 1.57–1.9 s**（关掉 staging 仍 623 ms → 是 GPU 首次访问池页，不是读盘；预触 memset 无效；池越小冷态越好但命中率掉到 266–281 ms/token）。32 token 生成：memmove 版 3.7 s，池版 17.3 s → 回退。判据：**冷态和热态都要量**，别只报热态 |
| **只用自己的两个实现互相对拍** | 两套实现共享同一个语义错误 | Pack-of-Pups 的 Metal 与 numpy 参考逐位一致（argmax 相同、logits 1.8e-5、路由 40/40），但模型输出是退化文本 —— 因为 pack 的 norm 权重存 `w` 而内核期望 `1+w`，两个实现都照抄了错误约定。发现它的唯一方法：**与同 base 的另一个实现（q4idx）逐层比残差**（embedding 0.93–0.98、layer 0 0.62、layer 3 0.06 且 std 放大 3×），再逐 role 比均值（正好 norm roles 差 +1.0）。加一条门：**模型必须写出连贯文本**，且能与同 base 模型对齐 |
| **投机解码的盈亏** | 接受率低，或验证 pass 成本高于单 token | 增益 ≈ `(1 + accept) / (单 pass 成本比 + draft/verify)`。Pack-of-Pups：MTP 草稿头（从 base 的 q4idx layer 40 提取，464 MiB）接受率 78–85%，2-token 验证 pass = 1.2–1.5× 单 pass，draft ≈ 9 ms → 实测 **1.11–1.19×**（随 load1 从 4 到 5.6 变化）。draft 的成本主要是 lm_head（515 MiB）—— 草稿头也要读整个输出头，这是它便宜不了的下限 |
| 投机/多 token 草稿 | 接受率低于盈亏平衡 | 散文 p2=0.48 < 盈亏平衡 0.55–0.66，且第二草稿无法共享 lm_head 读（`QWEN35_BONSAI_SPEC.md` 决策切片） |

## 4. 决策规程与验证协议

1. **先量设备**：`F_NOCACHE` + `preadv` 扫 bs × QD（未被触碰的偏移），确定请求大小与队列深度的最优点；再判断"每 token 的流式字节"落在曲线的哪一段。mmap 缺页永远是 QD1。
2. **先算账**：张量表求和 → 必读字节；纯读归约探针量可达带宽（注意探针本身也可能调度不佳：本仓库早期纯读归约仅 `24.8 GB/s`，而 llama.cpp 同负载 `41.7 GB/s`，说明瓶颈在 bytes in flight 而非 DRAM）。
3. **先建 oracle，再优化**：逐层 numpy 参考 `qwen35_ref.py --verify`（19-id `max|Δ|=0.003025`）→ 逐内核对拍 `test_qwen35_kernels.py`（6 例）→ 跨实现 oracle（llama.cpp Metal/CPU、ARM64 `q4exp_model.S`、HF `golden_2b.json`）。
4. **容差标定**：用独立 oracle 自身两条算术路径之差定门，不拍脑袋。llama.cpp Metal vs CPU `max|Δ|=0.08978701`、`mean=0.012853818`（`QWEN35_BONSAI_SPEC.md:419-420`）→ 门取 `max|Δ|≤0.10`、`mean≤0.02`、argmax 与 top-5 严格相等。
5. **确立收益只用同会话交错 A/B**：配对中位数 + 胜场数；同会话噪声 ~1.8%，跨会话漂移 ~13%（`.auto` 台账 S5 多轮）。低于分辨率即按 noop 回退，不做事后解释。**热态和冷态必须分开报**：本轮同一个改动热态 1.36×、冷态 0.26×。
6. **预注册否决门槛**：任何优化若无法用代价模型解释"动了哪一项"，或无法在交错 A/B 中给出配对胜率，不得保留。

## 5. 速查表

| 手段 | 代价项 | 层 | 判据 | 失效边界 | 证据 |
|---|---|---|---|---|---|
| half-subnormal LUT 解码 | 计算/指令 | B | 量化位打包密集、每字节多值 | 已是带宽饱和、或表放不进常量缓存 | `kernels_qwen35.msl:100`；`mul_mv.metal:1518`；`dequantize.h:202` |
| 展开预取提高 bytes in flight | 可达带宽 | B | 单线程串行加载多块 | 寄存器溢出 | S5-E3 keep 35.428；S4-E15/E16 keep |
| 轻量 barrier 作用域 | dispatch 内延迟 | B | 前几级蝶形在 warp 内 | 跨 warp 读写缺全组内存栅栏（本仓库实测曾出 NaN/错值） | `kernels_qwen35.msl:13`；`test_qwen35_kernels.py` 6 例 |
| 对齐零拷贝 mmap | 系统拷贝 + 页错 | C | 大权重、页未对齐 | 长度向下截断丢尾部张量 | `qwen35_host.py:84-108`；`QWEN35_BONSAI_SPEC.md:422-435` |
| prepared dispatch + C shim | dispatch 开销 | C | dispatch 数 > 数百 | 无 | `qwen4_host.py` `_SpecBuilder`；S4-E15 `4.5→0.7 µs` |
| CPU/GPU 重叠 | 串行关键路径 | C | CPU 编码窗口与 GPU 执行可并行 | 的依赖环（如第二草稿共享 lm_head） | S5-E7；S5-E6 窗口量化 |
| 沿无 fan-out 边融合 | dispatch + 中间读写 | A | 并行度同构 | 归约粒度不匹配 | `q35_add_rmsnorm_w` / `q35_silu_fwht` / `q35_gdn_gate_fwd`；S4-E1/E2/E3 |
| 按激活身份缓存变换 | 重复计算 | D | 同一激活被多个折叠权重读取 | 以 `(width, buffer)` 为键会串改 | `QWEN35_BONSAI_SPEC.md:327` F2；`src/llama-graph.cpp:1600-1607` |
| 并行 pread（QD 8–16）+ `F_NOCACHE` | 设备带宽 | S | 流式字节 / 设备带宽 是主项 | 缓存已覆盖大部分、或设备已是瓶颈 | `prof_storage.py curve`；缺失切片展平成一个请求列表（8 专家 × 2 投影 × 3 张量 = 48 个） |
| 专家 LRU（按 (layer, expert)） | 流式字节 | S | 路由复用率高（重复率 > 80%） | 工作集超过缓存、或 compulsory miss 占比高 | 90.1% 重复；命中 98.5–99.4%；每层 185 槽是 16 GiB 下的实际上限 |
| 借用 base 模型的 MTP 草稿头 | 多 token/权重读 | S+A | 接受率高、验证 pass 共享权重读 | 草稿头需要读完整 lm_head（515 MiB） | 464 MiB 的 layer-40 头，78–85% 接受，1.11–1.19× |
| 状态布局对齐内核 | 转置/拷贝 | D | 与既有内核消费布局一致 | 与参考布局混用会全错 | `QWEN35_BONSAI_SPEC.md:363-379` F1；`kernels_qwen4.msl:868-891` |

## 6. 独立可证性与未证实项

- **确定性机器门**（可复现）：`test_qwen35_kernels.py`（6 例）、`qwen35_host.py --verify`（19-id + step1）、`qwen35_gguf.py`（426/426 offset）、`test_q4exp_quants.py`（bit-exact）、`test_q35_asm.py`（arm64 NEON GEMV 4 类真实张量 relerr ≤4.7e-7）、`.auto/checks.sh`（5 项 qwen4 回归）。
- **独立 oracle**：llama.cpp Metal/CPU（`tools/llama-oracle/dump_logits.cpp`）、手写 ARM64 汇编 `q4exp_model.S`（`oracle_three_way.py`）、HF safetensors `scripts/qwen35/ref_numpy.py` + `golden_2b.json`、参考 C `ggml-quants.c` / `test-backend-ops` / `check_dequant.py --ref`。
- **本轮新增的独立可证性**：`prof_storage.py`（设备曲线 / 字节账本 / `iostat` 对账 1.07× / 相位剖析 / 内核 GB/s）；MTP 草稿头的**协议验证**（同一个探针在 q4idx 上 71%，在 pups 上 97.9% —— 证明协议本身没问题）；40 层门在 norm 修复后 argmax 10417、logits 9.775e-06、路由 40/40。
- **仅由单次测量支持、尚未证实**：
  - 各内核的**硬件计数器归因**（DRAM 吞吐、ALU 利用率、occupancy）：本仓库未导出 Instruments / `powermetrics` trace，"从指令受限转为带宽受限"目前只是由 LUT 前后耗时与字节账本推断，非计数器直接证实。
  - `q35_gemv_ptq1_lut` 在 `lm_head` 的 `59.9 GB/s` 来自单次 5 轮循环计时，未做跨负载 / 跨温度复测。
  - MSL 编译器对 `simdgroup_barrier` 与线程组内存的具体寄存器分配 / 溢出：未检查 AIR/LLVM IR 或 `metal-objdump`。
  - arm64 `sshll2` 替换 `ext + sshll` 的 `0.1041→0.0967 ms`（约 7%）只做过单次 50 轮计时，未做交错 A/B，按规程标记为**未证实**。
  - 零拷贝槽位池"冷态慢是内存压缩"目前是**推断**：池越大越慢（6.2 GB 1570 ms → 2 GB 1005 ms）与预触无效支持它，但没有 `vm_stat` 压缩器计数或 Instruments trace 直接证实。
  - 投机解码的 `1.11–1.19×` 只在 32–64 token 链上测过，未做 p95/长链；`accept` 对 prompt 类型敏感（本仓库只有散文/代码/重复三类样本）。
  - 每 token 2.57 GiB 的 GPU 相位停在 33–40 GiB/s（qwen4 引擎同量级 39.7 GB/s），**没有做硬件计数器归因**：小内核（1.1 MiB 共享专家）18–20 GiB/s 是延迟受限这一结论来自隔离计时，不是计数器。
