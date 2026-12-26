# Qwen3.5 / Ternary-Bonsai-2-4B-PTQ1_0 Metal 后端

在 Apple M4 上以纯汇编宿主 + MSL 内核运行 `Ternary-Bonsai-2-4B-PTQ1_0.gguf`（`arch=qwen35`，32 层，24 个 Gated DeltaNet 线性注意力 + 8 个 GQA 全注意力，Prism Hadamard 折叠权重 + tied output，PTQ1_0 三值量化）。规格见 [QWEN35_BONSAI_SPEC.md](QWEN35_BONSAI_SPEC.md)，逐层数值参考见 [qwen35_ref.py](qwen35_ref.py)。

## 运行与验收

```sh
cd 01-qwen3-inference/arm64/metal
python3 -I test_qwen35_kernels.py          # 6 个新内核对拍
python3 -I qwen35_host.py --verify         # 19-id + step1 logits 门 + 吞吐
python3 -I qwen35_gguf.py                  # GGUF 426 张量 offset 校验
python3 -I qwen35_text.py                  # qwen35 pre 正则分词器
python3 -I ../test_q4exp_quants.py         # PTQ1_0 汇编解码位级一致
```

`--verify` 对照 `/tmp/q35_probe/recheck_gpu.bin`（llama.cpp Metal oracle，可由 `tools/llama-oracle/dump_logits.cpp` 生成）判定：

| 门 | 要求 | 实测 |
|---|---|---|
| 19-id 末位 logits | `max\|Δ\| ≤ 0.10`、`mean ≤ 0.02` | `0.003025`、`0.000395` |
| argmax / top-5 | `9419` / `[9419,12675,44240,18103,8160]` | 完全一致 |
| step1 logits | `argmax = 1017` | `1017`（`max\|Δ\|=0.001570`） |
| 精度容差来源 | llama.cpp Metal vs CPU 自身差 `max\|Δ\|=0.0898` | 见规格 §6.1 |

## 吞吐（同机 6 轮交错 A/B，load1 ≈ 4.5–5.5）

| 实现 | 中位 | 最好 | 说明 |
|---|---:|---:|---|
| 本仓库 `qwen35_host.py` | **53.36 t/s**（18.74 ms/token） | 54.01 t/s | 单 token 明文贪心，18 步计时，564 dispatch/token |
| `llama.cpp-PrismML` b12389 Metal | 51.55 t/s（19.40 ms/token） | 52.0 t/s | `llama-cli -n 64`，同 prompt / seed |

权重 `938,502,144 B/token` 对应有效带宽约 **50 GB/s**。

## 文件

| 文件 | 职责 |
|---|---|
| `qwen35_host.py` | 宿主：`BonsaiMetal` 预录 564 条 dispatch，零拷贝 mmap 权重，单 command buffer decode |
| `kernels_qwen35.msl` | 9 个新 MSL 内核（与 `q4exp_tables.msl` + `kptq1_table.msl` + `kernels_qwen4.msl` 拼接编译） |
| `kptq1_table.msl` | `ptq1_0_lut[256]`（llama.cpp `dequantize.h:202` 的 half-subnormal 表） |
| `qwen35_gguf.py` | GGUF v3 头/张量表解析、PTQ1_0 按需反量化、offset 复算校验 |
| `qwen35_hadamard.py` / `fwht_ref.c` | 512 块归一化 Sylvester-Walsh H、sign 三段、PERM_GDN、tied embedding 双向变换 |
| `qwen35_text.py` | qwen35 GPT-2 byte-level BPE（`[\p{L}\p{M}]+` pre 正则） |
| `qwen35_ref.py` | 纯 numpy 全 32 层数值参考（内核对拍隔离用） |
| `test_qwen35_kernels.py` | 新 MSL 内核逐例对拍 |

## 关键实现约束

- **F3 页对齐**：`data_start=11037536` 只 32 B 对齐；从 16 KiB 页基 `11026432` 映射，`delta=11104`，所有张量偏移加 `delta`，长度不向下截断。
- **F1 SSM 状态**：复用 `q4_gdn_rec` 的 **j 连续**布局（`gdn*2097152 + hv*65536 + i*512 + j*4`），`eg` 传原始 log-decay `g`，不做转置。
- **F2 Hadamard 缓存**：`FWD_K` 按激活张量身份计算，不能以 `(width, buffer)` 为键；`hn`、`hn2`、`hn_final` 必须分别算。
- **数值**：所有 RMS 为标准 `RMS × w`（GGUF 已折进 `+1`）；GDN q/k l2norm 的 `eps` 在 `max` 外；GDN 输出门是 `silu(z)`（qwen4 是 `sigmoid(z)`）；RoPE 为 64 维 NEOX `(i,i+32)` 半旋转。
- **PTQ1_0 LUT GEMV**：`q35_gemv_ptq1_lut` 移植自 llama.cpp `mul_mv.metal:1518`，4 行/线程组、128 线程、每 128 值块 3 次加载；比原 `q4_gemv` case 143 快 2–3×。
