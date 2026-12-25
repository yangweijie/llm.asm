# Qwen4-35B-A3B Metal 推理路径

- 宿主：`01-qwen3-inference/arm64/metal/qwen4_host.py`；`M4Metal`（设备/队列/pipeline/buffer/commit/异步提交）与 `Qwen4Metal`（`forward`、`forward2`、`generate`、`generate_mtp`、`rollback_to_tok0`、`reset`）。
- 内核：`kernels_qwen4.msl`（q4_gemv 系列、hc_read/write、gdn、qsa、moe、ple、mtp 草稿头）。
- 权重：`scripts/qwen4_pack.py` 产出 q4idx（role/layer 表）；arm64 CPU 引擎 `q4exp_model.S` 读同一份权重 → 天然的第二实现 oracle；`scripts/qwen4_ref.py` 是 numpy 参考。
- 投机解码：MTP/nextn 草稿头，接受率 ~0.9，32 token ~1.36–1.44×；第二个自条件草稿不划算（盈亏平衡 p2 ≈ 0.55–0.66，散文实测 0.48）。
- 指标：`.auto/measure.sh` 冻结 16-token MTP 的 `ms_per_token`；历史 best 32.480（721e096），segment 5 keep：a601e5f（hc down 8-block）、78a0392（编码/提交重叠）、cb24547（GPU argmax）。
- 字节账本：forward2 读 2.18 GB @ ~39.7 GB/s（hc 26.1、qsa 32.4、moe 35.0、gdn 49.6、lm_head 60.9 GB/s）。
- 性能陷阱（已实测否决）：少 warp 内核受在途字节限制（~16 KB ≈ 45 GB/s）→ 加深展开而非加 warp；单线程多流融合（eh_proj 4-stream）更慢；split-K 变体无收益。
- 文档：`PROFILE_Q4.md`、`VERIFICATION.md`、`01-qwen3-inference/arm64/QWEN4_METAL_PLAN.md`。
