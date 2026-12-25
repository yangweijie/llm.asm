# Qwen3 arm64 Metal 后端（M0–M8 产物）

- `host.S`：Metal 版 `transformer_forward`（decode，每 token 一个 command buffer）+ `metal_prefill`（4-token 批量）+ 设备/队列/运行时 MSL 编译/pipeline 表/零拷贝 buffer。
- `kernels.msl`：`gemv_q8_0(_x4)`、`rmsnorm(_quantize/_rows)`、`qk_norm_rope`、`attn_decode`、`argmax_f32`、`quantize_q8_0` 等；全部镜像 CPU 累加顺序以保 bit-exact。
- 构建：`make` → `build/asm-llm-metal`；`-defsym,METAL=1`、`Q4=1` 由 Makefile 传给 `main.S`/`transformer.S`/`host.S`。
- 测试：`test_metal.py`（hello 32/32）、`test_kernels.py`（逐内核 numpy 对拍，含字节偏移回归）、`test_parity.py --smoke`（合成模型 token parity）。
- 量化覆盖：Q8_0（asmbin v1/v2）、Q4_0（v4）、Q4_K；Q5_K/Q6_K/IQ4_XS 未接入。
- 文档：`01-qwen3-inference/arm64/metal/README.md`、`PORTING_APPLE_M4.md`、`PROFILE*.md`（历史剖析快照，非 API）。
- 结论：不走裸机 GPU（Apple Silicon 无 UEFI，AGX 无公开文档）；走 macOS 用户态 Metal + ObjC runtime。
