# 代码约定

- **逐位一致优先**：新内核/优化必须与 CPU 参考按位一致（相同累加顺序、舍入、量化阈值分支）；MSL 用 `#pragma clang fp reassociate(off)` / `contract(off)` 关掉 fast-math 重排。
- **性能判定规则**：只认同一会话内**交错 A/B 的中位数**（跨会话漂移可达 ~13%）；孤立内核计时只能用于否决；低于分辨率（<1%）的差异按 noop 回退，不得保留。
- **asm 文件**：Apple 语法 `.S`；全局符号 `.globl`，局部标签 `.L*`；Darwin `adrl` 对 `__TEXT,__const` 解析不可靠 → 常数放 `.bss` 或由 C/Python shim 直接读。
- **MSL 文件**：`kernels_qwen4.msl` 等以 `.incbin` 嵌入二进制；**Serena/ripwire 都不索引 `.msl`**（asm LSP 只覆盖 `.S/.asm/.inc`）→ 只能精确文本补丁 + 编译 + 对拍验证。
- **Python 宿主**：ctypes 走 ObjC runtime（`sel_registerName` + `objc_msgSend`）；缓冲区用显式字节偏移；`newBufferWithBytesNoCopy` 零拷贝包装模型 mmap。
- **量化格式**：自有 q4idx（role/layer 索引）与 GGUF dtype 并存；Bonsai 三值格式 PQ2_0=142 / PTQ1_0=143 / PQ1_0=144 已端到端支持，参考 C（`ggml-quants.c`）为 oracle。
- **提交信息**：英文、前缀式（`m11: …`、`quant: …`、`qwen4: …`），写清机制与实测数字。
- **规划文件**：`task_plan.md` / `findings.md` / `progress.md` 是持久记忆，保持 untracked；`.auto/` 同样不提交。
- **共享 dot 开关**：在共享 `case` 分派里放寄存器重的 body 会拖慢兄弟格式 → 新格式优先独立内核或轻量 body。
