# Pack-of-Pups 不解包 Metal 推理规格（PUPS_PACKED_SPEC）

> 本文汇总五个领域已复核的规格，只收录复核通过的事实与可执行公式；复核中被推翻的结论（错误的对齐尾长、单文件 scale 极值冒充全局、自相矛盾的字节预算、混淆 mmap offset 与缓冲区偏移、错误的 role35/36 映射、错误的分片选择公式、GiB/GB 混用等）已全部剔除并按正确值书写。
>
> 模型目录：`/Volumes/data/.lmstudio/models/LoyalAI/Pack-of-Pups/`（下称 `D/`）；引擎基线：`01-qwen3-inference/arm64/metal/qwen4_host.py`、`kernels_qwen4.msl`、`kernels_qwen35.msl`、`qwen35_host.py`。
> 目标机实测：Apple M4、16 GiB 统一内存（`17,179,869,184 B`）、页大小 `16384 B`、`maxBufferLength = 9,534,832,640 B (8.880 GiB)`、`recommendedMaxWorkingSetSize = 13,631,488,000 B (12.695 GiB)`（swift `MTLCreateSystemDefaultDevice()` / ctypes 发送 `maxBufferLength` 选择器实测）。
>
> **红线**：不得调用 `D/unpack.py:121-142` 的 `main()`/`save_file()`——它会把 1102 个逻辑张量全部解码为约 `111,036,131,654 B`（≈111 GB）的 bf16 目录；只读对拍一律用 `python3 -B` 直接实例化 `Pack(D)` 后调 `Pack.tensor(key)`，禁止导入时生成 `__pycache__`。

---

## ① 文件与张量分类清单（含精确字节偏移换算与 128 个 lookup shard 映射）

### 1.1 总览与四类张量清单

`D/pack.json:1` 为单行 JSON（`229,870 B`）：`format=pack-of-pups`、`version=2`、`files` 恰为 11 个磁盘 safetensors；`weight_map` 有 1102 个逻辑键，映射到 33 个**不存在于磁盘**的 `model-XXXXX-of-00033.safetensors` 输出分片名（只是解包目标名）。输入文件共 `11 + 128 = 139` 个，权重文件字节总量 `16,022,190,056 B = 14.9218 GiB`。

逻辑键划分（`shapes` 894 / `expert_shapes` 80 / `lookup` 128 两两不交，并集恰等于 `weight_map` 1102；`894 = 426 个 8-bit 基名 + 468 个原生张量`）：

| 类别 | 逻辑键 | 物理条目 | 磁盘文件 | 精确字节量（含 safetensors 头） |
|---|---|---|---|---|
| 8-bit `.q`(U8)/`.s`(F16) 对 | 426 对 | 852 | `shared.safetensors` 424 对；`embeddings.safetensors` 2 对（`lm_head.weight`、`model.language_model.embed_tokens.weight`） | `2,839,836,096 B`（`embeddings 1,033,011,616 + shared 1,806,824,480`；payload `2,839,715,840 B` = q `2,796,027,904` + s `43,687,936`） |
| 原生直通 BF16/I64 | 468 | 468 | 全在 `small.safetensors`：465 BF16 + 3 I64（`layer_multipliers[3]`、`ngram_heads_offsets[16]`、`ngram_heads_vocab_sizes[16]`） | `58,710,536 B`（payload `58,649,112 B`） |
| 专家三值（4 行部件） | 80（40 层 × `{down_proj, gate_up_proj}`） | 960 + 320 = 1280 | `experts-0000i` 每键 3 条目 `.shape`(I64[2]) / `.scale`(F16[o,n/256]) / `.trits`(U8[ceil(o*n/5)])；`expert-steps-0000i` 每键 1 条目 `.ratio`(U8[o*n/16])；i=1..4 同序号配对 | `experts ×4 = 6,694,236,352 B`；`expert-steps ×4 = 2,013,308,128 B`；合计 `8,707,544,480 B` |
| Engram 查找三值表 | 128 | 128 | `lookup/NNN.tern`（NNN=000..127），各 `34,500,773 B` = `32,000,717 B` 5base-3 码 + `2,500,056 B` f16 尺度 | `4,416,098,944 B`（codes `4,096,091,776` + scales `320,007,168`） |

物理条目合计 `852 + 468 + 960 + 320 = 2600`；字节合计 `2,839,836,096 + 58,710,536 + 6,694,236,352 + 2,013,308,128 + 4,416,098,944 = 16,022,190,056 B`。

> 口径区分：`16,022,190,056 B` 是 11 个 safetensors + 128 个 `.tern` 的权重文件总量；`SHA256SUMS` 列出的 149 个文件（含 tokenizer/config/README 等）下载总量为 `16,046,338,932 B = 16.0463 GB`（含 `.DS_Store` 为 `16,046,362,706 B`），与 `D/README.md:34-36,116-125` 的 16.05 GB 一致。二者不矛盾，仅统计范围不同。

专家部件几何（`D/unpack.py:77-96`；`D/pack.json:1`）：`down_proj` 每部件 `(o,n)=(131072,512)` 共 40 键、还原 `[256,2048,512]`；`gate_up_proj` 每部件 `(65536,2048)` 共 40 键、还原 `[256,1024,2048]`。四部件 `.shape` 一致但 `.trits` 数据不同，**不可只载一个 experts 文件**。元数据：`codes='ternary, five base-3 digits per byte'`、`scale_group=256`、`step_group=4`、`steps='2-bit'`、`rotation_block=512`；`levels=[-0.478715181350708, -0.10835796594619751, 0.3102559745311737, 0.83894282579422]`；`signs` 键 `'512'/'2048'/'4096'`（各为长度 n 的 ±1 向量；80 个专家只用 n=512/2048，勿误用 4096）。

8-bit 对尺寸公式 `len(q)=prod(shape)`、`len(s)=prod(shape)/128` 实测 426 对 0 错；426 个 `.q` 最大值均为 254、无 255；426 个 `.s` 全部非负非零（`min=5.960464477539063e-08`、`max=0.062255859375`），故 `clamp_min_(1e-8)` 对现有权重是 no-op。示例：`lm_head.weight.q` `[508559360]` U8、`lm_head.weight.s` `[3973120]` F16（128:1，s 范围 `0.0001239776611328125..0.00301361083984375`）；`embed_tokens.weight.s` 范围 `5.960464477539063e-08..0.0020923614501953125`（二者 q 均为 0..254）。

### 1.2 精确字节偏移换算与页对齐零拷贝契约

```
header_len    = u64_le(file[0:8])
data_start    = 8 + header_len
abs_begin     = data_start + entry['data_offsets'][0]
abs_end       = data_start + entry['data_offsets'][1]
nbytes        = abs_end - abs_begin
```

`data_offsets` 相对 `data_start=8+header_len`，**不是**相对文件起点；实测 11 个文件 `data_offsets` 连续无空隙，末尾恰等于 `file_size - data_start`。示例：`lm_head.weight.q` 的 `data_offsets=[15892480, 524451840]` → 文件绝对 `[15892896, 524452256]`（在 `embeddings.safetensors`）。

本机 `P=16384 B`，11 个 safetensors 的 `data_start` **全部非页对齐**，2600 个物理张量绝对起点无一落在 16 KiB 页边界。正确零拷贝做法（依据 `QWEN35_BONSAI_SPEC.md:422-435`、`qwen35_host.py:94-108,160-162`、`qwen4_host.py:231-236`，并经 swift `makeBuffer(bytesNoCopy:length:options:deallocator:)` 实测 `MTLDevice.h:692-695`）：

```
base                 = data_start & ~(P - 1)      # 向下页对齐
delta                = data_start - base          # 页内偏移补偿
buf_len              = align_up(file_size - base, P)  # 向上对齐，绝不截尾
mmap 指针            = mmap(fd, offset=0, length=file_size) + base   # mmap offset 必须页对齐
mtl_buf              = device.newBufferWithBytesNoCopy(mmap_ptr, buf_len, 0, None)
tensor_offset_in_buf = delta + entry['data_offsets'][0]
assert delta + entry['data_offsets'][1] <= buf_len   # 等价于 <= file_size - base
```

- `mmap(fd, offset=delta)` 会失败（实测 `mmap offset=31 FAILED`、`mmap offset=5152 FAILED`）；只有从页对齐 mmap 基址加 `delta` 得到的指针可被驱动接受（`page_aligned_base_plus_5152 buf OK`）。驱动在 M4/macOS 27.2 上容忍未对齐指针与非整页长度，但跨机器实现应坚持页对齐基址 + kernel 内偏移，且按 `QWEN35_BONSAI_SPEC.md:434-435` 在驱动拒绝超文件尾的 `size_aligned` 时先把文件零填充到整页；**禁止**照抄 `qwen4_host.py:382-388` 的 `length &= ~0x3FFF`（向下截尾会丢失尾部权重）。

11 个 safetensors 页对齐表（全部 `delta+data_offsets[1]<=buf_len` 为 True，全部单文件 `< 4 GiB`）：

| 文件 | `file_size` | `header_len` | `data_start` | `base` | `delta` | `buf_len` | 物理键数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `embeddings.safetensors` | 1,033,011,616 | 408 | 416 | 0 | 416 | 1,033,027,584 | 4 |
| `expert-steps-00001-of-00004.safetensors` | 503,327,032 | 10,544 | 10,552 | 0 | 10,552 | 503,332,864 | 80 |
| `expert-steps-00002-of-00004.safetensors` | 503,327,032 | 10,544 | 10,552 | 0 | 10,552 | 503,332,864 | 80 |
| `expert-steps-00003-of-00004.safetensors` | 503,327,032 | 10,544 | 10,552 | 0 | 10,552 | 503,332,864 | 80 |
| `expert-steps-00004-of-00004.safetensors` | 503,327,032 | 10,544 | 10,552 | 0 | 10,552 | 503,332,864 | 80 |
| `experts-00001-of-00004.safetensors` | 1,673,559,088 | 30,480 | 30,488 | 16,384 | 14,104 | 1,673,543,680 | 240 |
| `experts-00002-of-00004.safetensors` | 1,673,559,088 | 30,480 | 30,488 | 16,384 | 14,104 | 1,673,543,680 | 240 |
| `experts-00003-of-00004.safetensors` | 1,673,559,088 | 30,480 | 30,488 | 16,384 | 14,104 | 1,673,543,680 | 240 |
| `experts-00004-of-00004.safetensors` | 1,673,559,088 | 30,480 | 30,488 | 16,384 | 14,104 | 1,673,543,680 | 240 |
| `shared.safetensors` | 1,806,824,480 | 119,832 | 119,840 | 114,688 | 5,152 | 1,806,712,832 | 848 |
| `small.safetensors` | 58,710,536 | 61,416 | 61,424 | 49,152 | 12,272 | 58,671,104 | 468 |

dtype 绝对最小 2 的幂对齐实测：`embeddings`/`shared` U8/F16 = 32 B；`small` BF16/I64 = 8 B；`expert-steps` U8 = 8 B；`experts` F16/I64 = 8 B、trits U8 = 1 B；`lookup/*.tern` 的 f16 scale 起点 `32,000,717` 为**奇字节**（`%16384=2765`），不能直接把 mmap 区 zero-copy 重解释为 `half*`。

### 1.3 128 个 lookup shard 精确映射

- 键映射（`D/pack.json:1`、`D/unpack.py:100-105`）：`model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight` ↔ `lookup/{i:03d}.tern`，i=0..127 一一对应（`set equal True`、`name==index True`、128/128 不同 4K 前缀）。
- `lookup_shape=[1250028,128]`，`rows*width=160,003,584`；每文件 codes 字节 `= (160003584+4)//5 = 32,000,717`（仅 1 个填充三进制位，解码须截断到 `count`），scale `= 1250028*2 = 2,500,056`，合计 `34,500,773 B`。
- 128 文件 codes 字节最大 242（≤242，无越界）；scale 全部有限、全局 `min=0.0129241943359375`（`lookup/127.tern`）、`max=0.85205078125`（`lookup/025.tern`）。
- 每文件零拷贝：`base=0, delta=0, buf_len=align_up(34500773,16384)=34,504,704 B`（2106×16384，尾填充 `3,931 B` 由 mmap 零填充或预先零填充文件提供）。**scale 必须按字节 `.copy().view('<f2')` 或错位加载**；不能把整文件直接 cast 为 `half*`。
- 行 `r`（全局 `r_global` 在 `[0,160003584)`）定位：`shard = r_global // 1250028`，`row_local = r_global % 1250028`，逻辑码下标 `k = row_local*128 + j`（j=0..127），码字节 `k//5`、base-3 位 `k%5`（低位先）；scale 文件偏移 `32,000,717 + row_local*2`（奇字节）。

完整 128 项映射如下（键名 = `model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight`；"全局码流首字节 / 位" 是把 128 个分片视作一条 160,003,584 行的拼接表时，该分片首行的码字节 / 位，用于跨分片校验；文件内偏移见下表后的统一公式）：

| shard | 文件 | 键名后缀 | 全局行区间（含端点） | 全局码流首字节 / 位 |
|---:|---|---|---|---:|
| 0 | `lookup/000.tern` | `shard_0` | 0..1250027 | 0 / 0 |
| 1 | `lookup/001.tern` | `shard_1` | 1250028..2500055 | 32000716 / 4 |
| 2 | `lookup/002.tern` | `shard_2` | 2500056..3750083 | 64001433 / 3 |
| 3 | `lookup/003.tern` | `shard_3` | 3750084..5000111 | 96002150 / 2 |
| 4 | `lookup/004.tern` | `shard_4` | 5000112..6250139 | 128002867 / 1 |
| 5 | `lookup/005.tern` | `shard_5` | 6250140..7500167 | 160003584 / 0 |
| 6 | `lookup/006.tern` | `shard_6` | 7500168..8750195 | 192004300 / 4 |
| 7 | `lookup/007.tern` | `shard_7` | 8750196..10000223 | 224005017 / 3 |
| 8 | `lookup/008.tern` | `shard_8` | 10000224..11250251 | 256005734 / 2 |
| 9 | `lookup/009.tern` | `shard_9` | 11250252..12500279 | 288006451 / 1 |
| 10 | `lookup/010.tern` | `shard_10` | 12500280..13750307 | 320007168 / 0 |
| 11 | `lookup/011.tern` | `shard_11` | 13750308..15000335 | 352007884 / 4 |
| 12 | `lookup/012.tern` | `shard_12` | 15000336..16250363 | 384008601 / 3 |
| 13 | `lookup/013.tern` | `shard_13` | 16250364..17500391 | 416009318 / 2 |
| 14 | `lookup/014.tern` | `shard_14` | 17500392..18750419 | 448010035 / 1 |
| 15 | `lookup/015.tern` | `shard_15` | 18750420..20000447 | 480010752 / 0 |
| 16 | `lookup/016.tern` | `shard_16` | 20000448..21250475 | 512011468 / 4 |
| 17 | `lookup/017.tern` | `shard_17` | 21250476..22500503 | 544012185 / 3 |
| 18 | `lookup/018.tern` | `shard_18` | 22500504..23750531 | 576012902 / 2 |
| 19 | `lookup/019.tern` | `shard_19` | 23750532..25000559 | 608013619 / 1 |
| 20 | `lookup/020.tern` | `shard_20` | 25000560..26250587 | 640014336 / 0 |
| 21 | `lookup/021.tern` | `shard_21` | 26250588..27500615 | 672015052 / 4 |
| 22 | `lookup/022.tern` | `shard_22` | 27500616..28750643 | 704015769 / 3 |
| 23 | `lookup/023.tern` | `shard_23` | 28750644..30000671 | 736016486 / 2 |
| 24 | `lookup/024.tern` | `shard_24` | 30000672..31250699 | 768017203 / 1 |
| 25 | `lookup/025.tern` | `shard_25` | 31250700..32500727 | 800017920 / 0 |
| 26 | `lookup/026.tern` | `shard_26` | 32500728..33750755 | 832018636 / 4 |
| 27 | `lookup/027.tern` | `shard_27` | 33750756..35000783 | 864019353 / 3 |
| 28 | `lookup/028.tern` | `shard_28` | 35000784..36250811 | 896020070 / 2 |
| 29 | `lookup/029.tern` | `shard_29` | 36250812..37500839 | 928020787 / 1 |
| 30 | `lookup/030.tern` | `shard_30` | 37500840..38750867 | 960021504 / 0 |
| 31 | `lookup/031.tern` | `shard_31` | 38750868..40000895 | 992022220 / 4 |
| 32 | `lookup/032.tern` | `shard_32` | 40000896..41250923 | 1024022937 / 3 |
| 33 | `lookup/033.tern` | `shard_33` | 41250924..42500951 | 1056023654 / 2 |
| 34 | `lookup/034.tern` | `shard_34` | 42500952..43750979 | 1088024371 / 1 |
| 35 | `lookup/035.tern` | `shard_35` | 43750980..45001007 | 1120025088 / 0 |
| 36 | `lookup/036.tern` | `shard_36` | 45001008..46251035 | 1152025804 / 4 |
| 37 | `lookup/037.tern` | `shard_37` | 46251036..47501063 | 1184026521 / 3 |
| 38 | `lookup/038.tern` | `shard_38` | 47501064..48751091 | 1216027238 / 2 |
| 39 | `lookup/039.tern` | `shard_39` | 48751092..50001119 | 1248027955 / 1 |
| 40 | `lookup/040.tern` | `shard_40` | 50001120..51251147 | 1280028672 / 0 |
| 41 | `lookup/041.tern` | `shard_41` | 51251148..52501175 | 1312029388 / 4 |
| 42 | `lookup/042.tern` | `shard_42` | 52501176..53751203 | 1344030105 / 3 |
| 43 | `lookup/043.tern` | `shard_43` | 53751204..55001231 | 1376030822 / 2 |
| 44 | `lookup/044.tern` | `shard_44` | 55001232..56251259 | 1408031539 / 1 |
| 45 | `lookup/045.tern` | `shard_45` | 56251260..57501287 | 1440032256 / 0 |
| 46 | `lookup/046.tern` | `shard_46` | 57501288..58751315 | 1472032972 / 4 |
| 47 | `lookup/047.tern` | `shard_47` | 58751316..60001343 | 1504033689 / 3 |
| 48 | `lookup/048.tern` | `shard_48` | 60001344..61251371 | 1536034406 / 2 |
| 49 | `lookup/049.tern` | `shard_49` | 61251372..62501399 | 1568035123 / 1 |
| 50 | `lookup/050.tern` | `shard_50` | 62501400..63751427 | 1600035840 / 0 |
| 51 | `lookup/051.tern` | `shard_51` | 63751428..65001455 | 1632036556 / 4 |
| 52 | `lookup/052.tern` | `shard_52` | 65001456..66251483 | 1664037273 / 3 |
| 53 | `lookup/053.tern` | `shard_53` | 66251484..67501511 | 1696037990 / 2 |
| 54 | `lookup/054.tern` | `shard_54` | 67501512..68751539 | 1728038707 / 1 |
| 55 | `lookup/055.tern` | `shard_55` | 68751540..70001567 | 1760039424 / 0 |
| 56 | `lookup/056.tern` | `shard_56` | 70001568..71251595 | 1792040140 / 4 |
| 57 | `lookup/057.tern` | `shard_57` | 71251596..72501623 | 1824040857 / 3 |
| 58 | `lookup/058.tern` | `shard_58` | 72501624..73751651 | 1856041574 / 2 |
| 59 | `lookup/059.tern` | `shard_59` | 73751652..75001679 | 1888042291 / 1 |
| 60 | `lookup/060.tern` | `shard_60` | 75001680..76251707 | 1920043008 / 0 |
| 61 | `lookup/061.tern` | `shard_61` | 76251708..77501735 | 1952043724 / 4 |
| 62 | `lookup/062.tern` | `shard_62` | 77501736..78751763 | 1984044441 / 3 |
| 63 | `lookup/063.tern` | `shard_63` | 78751764..80001791 | 2016045158 / 2 |
| 64 | `lookup/064.tern` | `shard_64` | 80001792..81251819 | 2048045875 / 1 |
| 65 | `lookup/065.tern` | `shard_65` | 81251820..82501847 | 2080046592 / 0 |
| 66 | `lookup/066.tern` | `shard_66` | 82501848..83751875 | 2112047308 / 4 |
| 67 | `lookup/067.tern` | `shard_67` | 83751876..85001903 | 2144048025 / 3 |
| 68 | `lookup/068.tern` | `shard_68` | 85001904..86251931 | 2176048742 / 2 |
| 69 | `lookup/069.tern` | `shard_69` | 86251932..87501959 | 2208049459 / 1 |
| 70 | `lookup/070.tern` | `shard_70` | 87501960..88751987 | 2240050176 / 0 |
| 71 | `lookup/071.tern` | `shard_71` | 88751988..90002015 | 2272050892 / 4 |
| 72 | `lookup/072.tern` | `shard_72` | 90002016..91252043 | 2304051609 / 3 |
| 73 | `lookup/073.tern` | `shard_73` | 91252044..92502071 | 2336052326 / 2 |
| 74 | `lookup/074.tern` | `shard_74` | 92502072..93752099 | 2368053043 / 1 |
| 75 | `lookup/075.tern` | `shard_75` | 93752100..95002127 | 2400053760 / 0 |
| 76 | `lookup/076.tern` | `shard_76` | 95002128..96252155 | 2432054476 / 4 |
| 77 | `lookup/077.tern` | `shard_77` | 96252156..97502183 | 2464055193 / 3 |
| 78 | `lookup/078.tern` | `shard_78` | 97502184..98752211 | 2496055910 / 2 |
| 79 | `lookup/079.tern` | `shard_79` | 98752212..100002239 | 2528056627 / 1 |
| 80 | `lookup/080.tern` | `shard_80` | 100002240..101252267 | 2560057344 / 0 |
| 81 | `lookup/081.tern` | `shard_81` | 101252268..102502295 | 2592058060 / 4 |
| 82 | `lookup/082.tern` | `shard_82` | 102502296..103752323 | 2624058777 / 3 |
| 83 | `lookup/083.tern` | `shard_83` | 103752324..105002351 | 2656059494 / 2 |
| 84 | `lookup/084.tern` | `shard_84` | 105002352..106252379 | 2688060211 / 1 |
| 85 | `lookup/085.tern` | `shard_85` | 106252380..107502407 | 2720060928 / 0 |
| 86 | `lookup/086.tern` | `shard_86` | 107502408..108752435 | 2752061644 / 4 |
| 87 | `lookup/087.tern` | `shard_87` | 108752436..110002463 | 2784062361 / 3 |
| 88 | `lookup/088.tern` | `shard_88` | 110002464..111252491 | 2816063078 / 2 |
| 89 | `lookup/089.tern` | `shard_89` | 111252492..112502519 | 2848063795 / 1 |
| 90 | `lookup/090.tern` | `shard_90` | 112502520..113752547 | 2880064512 / 0 |
| 91 | `lookup/091.tern` | `shard_91` | 113752548..115002575 | 2912065228 / 4 |
| 92 | `lookup/092.tern` | `shard_92` | 115002576..116252603 | 2944065945 / 3 |
| 93 | `lookup/093.tern` | `shard_93` | 116252604..117502631 | 2976066662 / 2 |
| 94 | `lookup/094.tern` | `shard_94` | 117502632..118752659 | 3008067379 / 1 |
| 95 | `lookup/095.tern` | `shard_95` | 118752660..120002687 | 3040068096 / 0 |
| 96 | `lookup/096.tern` | `shard_96` | 120002688..121252715 | 3072068812 / 4 |
| 97 | `lookup/097.tern` | `shard_97` | 121252716..122502743 | 3104069529 / 3 |
| 98 | `lookup/098.tern` | `shard_98` | 122502744..123752771 | 3136070246 / 2 |
| 99 | `lookup/099.tern` | `shard_99` | 123752772..125002799 | 3168070963 / 1 |
| 100 | `lookup/100.tern` | `shard_100` | 125002800..126252827 | 3200071680 / 0 |
| 101 | `lookup/101.tern` | `shard_101` | 126252828..127502855 | 3232072396 / 4 |
| 102 | `lookup/102.tern` | `shard_102` | 127502856..128752883 | 3264073113 / 3 |
| 103 | `lookup/103.tern` | `shard_103` | 128752884..130002911 | 3296073830 / 2 |
| 104 | `lookup/104.tern` | `shard_104` | 130002912..131252939 | 3328074547 / 1 |
| 105 | `lookup/105.tern` | `shard_105` | 131252940..132502967 | 3360075264 / 0 |
| 106 | `lookup/106.tern` | `shard_106` | 132502968..133752995 | 3392075980 / 4 |
| 107 | `lookup/107.tern` | `shard_107` | 133752996..135003023 | 3424076697 / 3 |
| 108 | `lookup/108.tern` | `shard_108` | 135003024..136253051 | 3456077414 / 2 |
| 109 | `lookup/109.tern` | `shard_109` | 136253052..137503079 | 3488078131 / 1 |
| 110 | `lookup/110.tern` | `shard_110` | 137503080..138753107 | 3520078848 / 0 |
| 111 | `lookup/111.tern` | `shard_111` | 138753108..140003135 | 3552079564 / 4 |
| 112 | `lookup/112.tern` | `shard_112` | 140003136..141253163 | 3584080281 / 3 |
| 113 | `lookup/113.tern` | `shard_113` | 141253164..142503191 | 3616080998 / 2 |
| 114 | `lookup/114.tern` | `shard_114` | 142503192..143753219 | 3648081715 / 1 |
| 115 | `lookup/115.tern` | `shard_115` | 143753220..145003247 | 3680082432 / 0 |
| 116 | `lookup/116.tern` | `shard_116` | 145003248..146253275 | 3712083148 / 4 |
| 117 | `lookup/117.tern` | `shard_117` | 146253276..147503303 | 3744083865 / 3 |
| 118 | `lookup/118.tern` | `shard_118` | 147503304..148753331 | 3776084582 / 2 |
| 119 | `lookup/119.tern` | `shard_119` | 148753332..150003359 | 3808085299 / 1 |
| 120 | `lookup/120.tern` | `shard_120` | 150003360..151253387 | 3840086016 / 0 |
| 121 | `lookup/121.tern` | `shard_121` | 151253388..152503415 | 3872086732 / 4 |
| 122 | `lookup/122.tern` | `shard_122` | 152503416..153753443 | 3904087449 / 3 |
| 123 | `lookup/123.tern` | `shard_123` | 153753444..155003471 | 3936088166 / 2 |
| 124 | `lookup/124.tern` | `shard_124` | 155003472..156253499 | 3968088883 / 1 |
| 125 | `lookup/125.tern` | `shard_125` | 156253500..157503527 | 4000089600 / 0 |
| 126 | `lookup/126.tern` | `shard_126` | 157503528..158753555 | 4032090316 / 4 |
| 127 | `lookup/127.tern` | `shard_127` | 158753556..160003583 | 4064091033 / 3 |

每文件内部字节换算（对所有 128 个分片统一，`r_local ∈ [0,1250028)`）：
- 三值码字节 `= (r_local*128 + j)//5`、base-3 位 `= (r_local*128 + j)%5`（j=0..127，低位先）；codes 段 `[0, 32000716]`。
- f16 行尺度字节 `= 32,000,717 + 2*r_local`（**奇字节起点**，必须 `.copy()` 后按 `<f2` 解释）；scale 段 `[32,000,717, 34,500,772]`。
- 整文件零拷贝 `base=0, delta=0, buf_len=34,504,704 B`（尾 3,931 B 零填充）。
- 校验示例：`shard_0` 行 0 → 码字节 0、位 0，尺度字节 32,000,717；`shard_127` 行 1,250,027（全局行 160,003,583）→ 码字节 `(1250027*128)//5 = 32,000,691`、位 `(1250027*128)%5 = 1`，尺度字节 `32,000,717 + 2,500,054 = 34,500,771`（文件最后一行的尺度，占满到 34,500,772 结束）。

---

## ② 四类解码公式的逐行伪代码

来源：`D/unpack.py:47-118`。派发优先级：`lookup(128) > expert_shapes(80) > where 直通(468) > 8-bit .q/.s(426) = 1102`。

### 2.0 公共初始化与 base-3 解包

```
# Pack.__init__ (unpack.py:48-65)
meta   = json.load(D/'pack.json')
files  = [safe_open(D/f, framework='pt') for f in meta['files']]   # 保持 files 顺序
where[key] = [h for h in files if key in h.keys()]                 # 同键按 files 顺序追加
levels = float32(meta['levels'])                       # [-0.47871518,-0.10835797,0.31025597,0.83894283]
signs  = {int(n): float32(s) for n, s in meta['signs'].items()}    # n ∈ {512,2048,4096}，±1
h      = [[1.0]]
repeat 9 times: h = concat([concat([h,h],1), concat([h,-h],1)], 0) # 512x512 Sylvester H
rotation = float32(h / sqrt(512))                      # R512 = H512/sqrt(512)，对称正交

# ternary(packed, count) (unpack.py:67-75)：每字节 5 个 base-3，最低位(3^0)优先
b      = packed.reshape(-1).short()                    # U8 原值 0..242
digits = [(b // (3**i)) % 3 for i in 0..4]             # 循环 5 次 (packed%3, packed//=3)
trits  = stack(digits, -1).flatten()[:count] - 1       # {-1,0,+1}；第 k 字节第 p 位 = ((b[k]//3**p)%3)-1
# 索引 i -> 字节 i//5、位 i%5；243=3^5 使 243..255 与 0..12 重复，真实字节 <=242
```

`signs[n]` 必须从 `pack.json` 读取，不能从 H 推导（实测 `signs[512]` 与 H 各行最大点积 `3.977`，远小于 `sqrt(512)=22.627`）。

### 2.0b norm 权重的 +1 语义（2026-12-26 修正）

pack 的 norm 权重（roles 3、20、23、43、44、52、53、63、64、65）存的是 `w`，而引擎内核直接乘 W，期望 `1+w`。逐 role 与 q4idx 对比：这些 role 的均值差恰好 +1.0000，std 与相关系数不变，其他 role 一个都不差。staging 时必须 `w += 1.0`（`pups_dense.NORM_ROLES`），否则模型输出退化。

### 2.1 ① 8-bit 权重（426 对 `.q`/`.s`）

```
# unpack.py:114-118；每 128 个连续 U8 码共享 1 个 F16 scale，全程 float32 计算、末尾舍入 bf16
codes  = where[key+'.q'][0].get_tensor(key+'.q')                  # U8[N]
scale  = where[key+'.s'][0].get_tensor(key+'.s').float().clamp_min_(1e-8)  # F16[N/128]
values = (codes.float().view(scale.numel(), -1) - 127) * scale.view(-1, 1)
w      = values.view(meta['shapes'][key]).bfloat16()

# 按元素直解（行 r、列 j，K=shape[-1]）
w[r,j] = (float(q[r*K + j]) - 127) * max(float(s[(r*K + j)//128]), 1e-8)
```

零解包复用 Q8_0 路径的条件：426 个 `.q` 最大值 254（`q-127 ∈ [-127,127]`，无 int8 溢出）、426 个 `.s` 全正且远大于 1e-8；把每个 F16 scale 复制 4 次即可无损转 Q8_0（130 B/128 值 → 136 B/128 值），复用 `q4_gemv_sg4` 等 dtype-8 内核。

### 2.2 ② 原生直通（468 个 BF16/I64）

```
# unpack.py:112-113；data_start/abs_begin 按 §1.2 换算
w = raw[abs_begin:abs_end].view(dtype=BF16或I64, shape=header[key]['shape'])
# small.safetensors：465 BF16 + 3 I64（layer_multipliers[3], ngram_heads_offsets[16], ngram_heads_vocab_sizes[16]）
```

### 2.3 ③ 专家三值权重（80 个逻辑键，4 部件沿行拼接）

```
# unpack.py:77-96；严格按此顺序，全程 float32，只在写回时舍入 bf16
out  = empty(meta['expert_shapes'][key], bfloat16)   # [256,2048,512] 或 [256,1024,2048]
rows = out.view(-1, out.shape[-1]); at = 0
for part, extra in zip(where[key+'.trits'], where[key+'.ratio'], strict=True):
    # 同序号配对：experts-0000i 与 expert-steps-0000i，按 meta['files'] 顺序
    o, n   = part.get_tensor(key+'.shape').tolist()          # down:(131072,512), gate_up:(65536,2048)
    trits  = ternary(part.get_tensor(key+'.trits'), o*n).view(-1, 4)   # 每 4 个连续三值一组，G=o*n/4
    scale  = part.get_tensor(key+'.scale').float().reshape(-1, 1)      # F16→f32，每 256 三值 1 个，S=o*n/256=G/64
    r      = extra.get_tensor(key+'.ratio').reshape(-1)                # U8，每字节 4 个 2-bit 码，R=o*n/16=G/4
    codes  = stack([(r >> (2*i)) & 3 for i in 0..3], -1).flatten().long()  # 低 2 位先，索引 levels
    used   = (trits != 0).sum(1, dtype=int32).float().clamp_min_(1).sqrt()  # 仅取 {1,√2,√3,2}
    steps  = (1 + levels[codes] / used).clamp_(0.125, 2.0)             # 现有 levels 下实际 [0.5213,1.8389]，clamp 不触发
    w      = trits.float() * (scale * steps.view(-1, 64)).reshape(-1, 1)    # 64 step 对 1 scale
    w      = (w.view(-1, n) * signs[n]).view(-1, 512) @ rotation        # 先全宽乘 signs[n]，再每 512 列右乘 R512
    rows[at:at+o] = w.view(o, n).bfloat16(); at += o
assert at == rows.shape[0]

# 按输出行 row 不解包直解（si=row//o_shard, r0=row%o_shard, base=r0*n, idx=base+j, j=0..n-1）
trits_i = ((trits_bytes[idx//5] // (3**(idx%5))) % 3) - 1
g       = idx // 4                                  # 4 三值一组
used_g  = sqrt(max(1, count_nonzero(trits_i.reshape(-1,4), axis=1)))
# 通用 ratio 码公式（不假设 base 是 16 的倍数；现有 n=512/2048 下 base 均为 16 的倍数）
code_g  = (ratio_bytes[(base + 4*(arange(n)//4))//16]
           >> (2*(((base + 4*(arange(n)//4))//4) % 4))) & 3
step_g  = clip(1 + levels[code_g] / used_g, 0.125, 2.0)
w_pre   = trits_i * (scale_flat[idx//256] * repeat(step_g, 4)) * signs[n]
out_row = bfloat16((w_pre.reshape(n//512, 512) @ rotation).reshape(n))
# 注意：R512 按每 512 列分块右乘，要得到任一输出列须取同块全部 512 个旋转前值
```

激活侧等价（免去逐权重行 FWHT，`kernels_qwen35.msl:13-75` 的 `q35_fwht_sign(inverse=1, perm=0)`）：

```
W·x = w_pre · (signs[n] ⊙ (R512 · x))
x_rot = q35_fwht_sign(x, signs=signs[n], inverse=1, perm=0)   # 输出 signs ⊙ (H512 x)/sqrt(512)
y     = dot(w_pre, x_rot)
# 实测前 4 行真实 down_proj：max|W·x - w_pre·x_rot| ≈ 1.6e-6（相对 ~1e-7）；
# inverse=0（先乘 signs 再 H）顺序错误。
```

### 2.4 ④ Engram lookup 三值表（128 个 `.tern`）

```
# unpack.py:98-105；rows=1250028, width=128, count=160003584, size=(count+4)//5=32000717
raw   = np.fromfile(D / meta['lookup'][key], dtype=np.uint8)       # 34500773 B = 32000717 + 2500056
codes = ternary(torch.from_numpy(raw[:size]), count).view(rows, width)
scale = torch.from_numpy(raw[size:].copy().view('<f2')).view(rows, 1)  # 奇字节起点，必须 .copy()
w     = (codes.float() * scale.float().clamp_min_(1e-8)).bfloat16()     # 无 signs / steps / Hadamard

# 单行直解（r_global -> shard=r_global//1250028, row=r_global%1250028, k=row*128+j）
byte_off = k // 5; p = k % 5
trit_j   = ((raw[byte_off] // (3**p)) % 3) - 1
scale_r  = f16_le(raw[32000717 + 2*row : 32000719 + 2*row])
w[j]     = trit_j * max(scale_r, 1e-8)
```

---

## ③ 与 qwen4_host.py 的几何差异表和内核复用/新增清单

### 3.1 骨架几何：一致项与差异项

| 项目 | Pack-of-Pups（`D/config.json`、`D/pack.json`） | q4idx / `qwen4_host.py` | 结论 |
|---|---|---|---|
| `hidden_size` / `num_hidden_layers` | 2048 / 40 | 2048 / 40 | 一致 |
| 层调度 | `full_attention=[3,7,11,15,19,23,27,31,35,39]`（另 30 层 GDN）；`ple_layer_ids=[2]` 为 **1-based**，张量挂在 `layers.1.ple.*`（0-based 层 1） | `rec_mask=0b1110...111`（30 个 GDN 位），0 位同上；`cfg[15]=1`（0-based）；`qwen4_host.py:35-37,1277-1281` | 一致（注意 0/1-based 歧义） |
| 专家 | 256 experts、top-8、`moe_intermediate_size=512`、`shared_expert_intermediate_size=512` | `experts=256, top_k=8, ff=512, shexp_ff=512` | 几何一致；格式不同 |
| 注意力 | `num_attention_heads=16`、`num_key_value_heads=2`、`head_dim=256` | 16 / 2 / 256 | 一致 |
| HC | `hc_count=4`、`hc_lowrank=256`（down 拆 256 Q8 + 4 BF16 = 260） | `hc=4`、role21/24 260 行 | 一致（拆/合需拼接） |
| PLE / ngram | `ngram_size=3`、`heads_per_ngram=8`、`ple_conv_kernel_size=4`、`ple_embed_dim=2048`、`split_ngram_parts=128`；`ple_layer_ids=[2]` | `cfg[15..19]=1,3,8,4,128`；`ple_eos=248044,topk_cells=2048,ikr_heads=4,ikr_kd=128` | 一致；哈希三元组 `[23703573157769,20109073645365,8052911324071]`、16 组 offset/vocab（和为 `160,003,086`，对齐后 `160,003,584=128×1250028`）完全相同 |
| 词表 / eps / theta | `vocab_size=248320`、`eps=1e-6`、`theta=1e7` | 248320 / 1e-6 / 1e7 | 一致 |
| Engram 表 | 128 × 1,250,028 × 128 三值 | role6 dtype20(IQ4_NL) dims `(128,160003584)` = `20,480,458,752` 元素（= 128×160,003,584） | 同一张表；抽样 `.tern` 000/001/127 首行与 GGUF 对应行相关度 0.91/0.90/0.90，错行 ≈0 |
| 上下文上限 | `max_position_embeddings=1048576`（`D/config.json:76`） | `CTX=4096`（`qwen4_host.py:35`、`q4exp_model.S:29-36`） | **不同**：不解包路径须明确 CTX 上限或扩 QSA/GDN 缓存 |
| MTP 草稿头 | `config` 声明 `mtp_num_hidden_layers=1`，但 `pack.json` 无任何 `mtp/nextn/layers.40` 键 | roles 70..75（`qwen4_host.py:1311-1355`） | **缺失**，已从本地 q4idx layer 40 提取到 `<pack>/mtp/`（464.2 MiB / 30 张量 / sha256 `bc2406f4...`，逐字节核对 PASS）：roles 10-17 router+shared+256 experts、20-25 HC、40-45 attention、50-53 indexer、70-75 norm/eh_proj/hc |
| Vision | `config.json:128-143` 有 `vision_config`，但权重键 0 命中 | 引擎无 vision 路径 | pack 不含 vision |

### 3.2 逻辑名 → q4idx role 映射差异表

| Pack 张量 | q4idx role | 差异 / 已验证数值 |
|---|---|---|
| `lm_head.weight`、`embed_tokens.weight` | role 2 / role 1 | pack 为 Q8_128；q4idx role2=dtype12(Q4_K)、role1=dtype20(IQ4_NL)；抽样行相关度 0.9918~0.9972 |
| `attn_hyper_connection.input_mix_weight_down[256,8192]` + `block_inject_weight[4,8192]` | role 21 / 24（260 行） | 前 256 行 Q8 + 后 4 行 BF16 纵向拼接；层 0 对 role21 `maxerr 0.02422 / 0.00504`（float32 不经 bf16 舍入时精确复现） |
| `input_mix_weight_up[8192,256]` / `hc_norm` | role 22/25 / role 20/23 | 格式由 Q8_128 直通替换 |
| `linear_attn.in_proj_qkv[8192,2048]` | **role35[0:8192]** | role35 是 12288 行 fused qkvz；qkv 的 `[4224:8192]` 行存在 128 行交错置换（恒等直比 `maxerr 1.0839`、该段 corr 中位 0.0018；按置换匹配后所有行 corr ≥0.98999） |
| `linear_attn.in_proj_z[4096,2048]` | **role35[8192:12288]** | 逐行 corr 最小 0.9939021；与 role36 的 corr 中位仅 -0.0025（role36 不是 z） |
| `linear_attn.out_proj[2048,4096]` | **role36（ssm_out）** | `qwen4_host.py:720` 以 role36 作 GDN 输出投影；与 pack out_proj 在 K 方向每 128 值块 corr 0.9951~0.9966（存在 K 置换） |
| `in_proj_b[32,2048]` / `in_proj_a[32,2048]` | role31 `[0:32]` / `[32:64]` | 含偶/奇行置换（`even,odd` 交错）；层 0 置换后 maxerr 0.00245/0.00383，直拷 0.613 |
| `linear_attn.A_log` / `dt_bias` | role30 (`= -exp(A_log)`) / role33 | 偶/奇元素置换；层 0 `log(-r30)=concat(A_log[::2],A_log[1::2])` maxerr 0.000244，`r33=concat(dt[::2],dt[1::2])` maxerr 0.0 |
| `self_attn.indexer.index_qk_proj[640,2048]` | role50 `[0:512]` + role51 `[512:640]` | 层 3 数值校验 maxerr 0.00352 / 0.00336 |
| `mlp.experts.gate_up_proj` / `down_proj` | roles 12/13 / 14 | 形状一致 `[256,1024,2048]` / `[256,2048,512]`；格式完全不同（三值+scale+ratio+Hadamard），必须新解码 |
| `lookup/shard_*.tern` | role 6 | 128×1250028×128 三值 ↔ IQ4_NL `(128,160003584)` |
| MTP roles 70..75 | 无对应 | pack 中不存在 |

> 偶/奇与交错置换目前仅数值确认层 0（以及层 3 indexer），其余 GDN 层须在单层数值门逐层验证。

### 3.3 内核复用 / 新增清单

**可直接复用**（`kernels_qwen4.msl` 行号）：`q4_moe_route(1168)`、`q4_silu_mul(1321)`、`q4_moe_combine8(2636)`、`q4_hc_norm4_w(3530)`、`q4_hc_mix(725)`、`q4_hc_combine(735)`、`q4_rmsnorm_rope(1089)`、`q4_gdn_conv_step(817)`、`q4_gdn_rec(863)`、`q4_gdn_norm_gate(986)`、`q4_qsa_attn(1222)`、`q4_indexer_scores(1269)`、`q4_topk_blocks(1288)`、`q4_expand_cells(1382)`、`q4_ple_gate(780)`、`q4_ple_conv(849)`、`q4_shexp_finish1(1061)`、`q4_argmax(1394)`，以及 BF16/F32/F16 分支 `q4_gemv(551,3104,3203)` 和 dtype-8 `q4_gemv_sg4(1985)`。

**条件复用**：
1. 8-bit Q8_128：宿主把 F16 scale 复制 4 次、`(q-127)→int8` 无损转 Q8_0 后可复用全部 dtype-8 内核（已验证 426 个 `.q` 无 255、426 个 `.s` 全正）；若要严格零拷贝则新增 Q8_128 内核。
2. 专家 Hadamard 转置到激活侧：`kernels_qwen35.msl:13` 的 `q35_fwht_sign(inverse=1, perm=0, signs=signs[n])` 复用为 `signs ⊙ (H512 x)/sqrt(512)`，避免逐权重行 FWHT。

**必须新增 / 替换**：
1. `pp_moe_gu8` / `pp_moe_down8`（及 2-token 变体）：直接消费 trits/scale/ratio，配激活侧 FWHT；替换 `kernels_qwen4.msl:2526-2634,2800-2830` 中依赖 GGML 块布局的 `q4_moe_gu8/down8/...`。
2. `pp_q8_128_gemv`（若不做 Q8_0 宿主转换）或 Q8_0 转换 staging 逻辑。
3. `pp_ple_emb_row` / Engram 行 gather：按 `r_global//1250028` 与 `%1250028` 定位，解 26 B 三值码 + 2 B F16 scale → 128 floats；替换 `qwen4_host.py:596-608` 的 `qq.dequant_row` 路径（接 `q4_gemv` role60/61 做 `ple_emb` GEMV）。
4. **新建 pack 索引**取代 `q4idx`（`scripts/qwen4_pack.py:17-37,53-120` 的 `(role,layer,ggml_dtype,ndims,dims[4],file_id,pad,offset)` 绑定 GGUF 偏移与 GGML 块布局）：建议条目 `(role:u32, layer:u32, fmt:u32, ndims:u32, dims[4]:u64, file_id:u32, pad:u32, offset:u64)`，`fmt` 扩展 `200=Q8_128(.q|.s)`、`201=PP_EXPERT_TRITS(.trits|.scale|.shape|.ratio)`、`202=PP_TERN_ROW(.tern)`、`203=Native(BF16/I64)`；专家每 part 需 4 个偏移/长度，共 4 part/层/proj；内核偏移经 `(file_id, uint32_offset)` 或 139 个 MTLBuffer 传入。
5. MTP 相关路径（`qwen4_host.py:1311-1355`）禁用或改单 token 贪心；`_alloc_state` 中 MTP scratch 可省。
6. 分词器接入：`qwen4_text.py:21-23` 的 `PAT` 仍是 qwen2 版 `\p{L}+`（缺 `\p{M}`），模型 `D/tokenizer.json` 的 `Split` 正则使用 `[\p{L}\p{M}]+`（`D/tokenizer_config.json` 同源），需对齐。

---

## ④ 不解包条件下的分层验收门（逐张量位级对拍 → 单层数值 → 端到端）

所有门在**不调用 `unpack.main()`、不写 111 GB 解包目录**的前提下运行；对拍脚本使用 `python3 -B`；bf16 比较一律用整数位视图 `torch.equal(a.contiguous().view(torch.uint16), b.contiguous().view(torch.uint16))` 并检查 `max_abs_diff == 0.0`，避免 NaN 位模式的 `==` 假阴性。

### L0 索引与偏移门（可独立运行）
- 校验 `pack.json`：`files=11`、`weight_map=1102`、`33` 个输出分片名、四类键集合两两不交且并集恰为 1102；物理条目 2600、权重总字节 `16,022,190,056 B`。
- 校验每个 safetensors：`data_offsets` 连续无空隙且末尾 `== file_size-data_start`；按 §1.2 计算 `base/delta/buf_len` 并断言 `delta+data_offsets[1]<=buf_len`；2600 张量绝对起点落在 16 KiB 页边界的个数为 0；`mmap offset` 页对齐且 `buffer_nocopy` 创建成功。
- 校验 128 个 `.tern`：一一映射、大小全为 `34,500,773 B`、`align_up=34,504,704`（尾 3,931 B）、codes 字节 ≤242、scale 全有限（全局 `0.0129241943359375..0.85205078125`）。
- `SHA256SUMS`（149 行，`16,046,338,932 B`）完整哈希校验：**本次未运行**（需读 16 GB）。

### L1 逐张量位级对拍门（可独立运行）
独立 oracle 从 `pack.json` + `safe_open` + numpy 重实现 §2 四条公式，**不调用 `Pack.ternary/expert/lookup/tensor`**，仅调 `Pack(D).tensor(key)` 取参考值；已实测全部 `bit_exact True, max_abs_diff 0.0` 的条目：

| 类别 | 对拍对象 | 形状 | 结果 |
|---|---|---|---|
| 8-bit | `model.language_model.layers.0.mlp.shared_expert.down_proj.weight` | `(2048,512)` | bit_exact, 0.0 |
| lookup | `...ngram_embedding.shard_0.weight`（`lookup/000.tern`） | `(1250028,128)` | bit_exact, 0.0 |
| expert | `...layers.0.mlp.experts.down_proj` | `(256,2048,512)` | bit_exact, 0.0 |
| expert | `...layers.0.mlp.experts.gate_up_proj` | `(256,1024,2048)` | bit_exact, 0.0 |
| 行直解 n=512 | down_proj 行 0/1/131071/131072/300000/524287 | 跨 4 分片 | 6/6 bit_exact, 0.0 |
| 行直解 n=2048 | gate_up_proj 行 0/65535/65536/131072/150000/196607/200000/262143 | 跨 4 分片 | 全部 bit_exact, 0.0 |

新内核（`pp_moe_gu8/down8`、`pp_q8_128_gemv`、`pp_ple_emb_row`）同样必须经过此门：与其对应 oracle 的 bf16 位模式逐位相等；任何中间 bf16 舍入都会破坏等价。

### L2 单层数值门（可独立运行）
- 复用 `qwen4_host.py:1275-1289` 的 `stop_stage_layer / stop_stage` 分层导出机制（1=HC 前、2=块后、3=HC 写后、4=MoE 前），对 Pack 权重逐层（30 GDN + 10 QSA + PLE 层 1）比对独立 CPU/numpy 单层前向与 Metal 单层输出。
- 专家激活侧 FWHT 等价门：`max|W·x - w_pre·(signs[n]⊙(H512 x)/sqrt(512))| ≈ 1.6e-6`（相对 ~1e-7），且禁用 `inverse=0` 顺序。
- 逐层核验偶/奇与 128 行交错置换：已确认层 0（HC/GDN 小向量）与层 3（indexer），其余 29 个 GDN 层须全部过门。

### L3 端到端门（可独立运行）
- **贪心序列一致性**：Metal 与独立 numpy/oracle 在 **Pack-of-Pups 权重**上逐 token 比较 ≥32 个生成 token 的 argmax id；注意不能与 q4idx 的 `WANT` 序列直接对拍，因为两套权重不等价（抽样相关度 0.90~0.997 而非逐位相同），q4idx 的 `oracle_three_way.py`（numpy + `q4exp_model.S` + Metal 三方一致）仅适用于 q4idx 权重。
- **既有回归基线**：仓库 `.auto/checks.sh:1-11` 的 5 个脚本（`test_qwen4_kernels.py`、`test_qwen4_ops.py`、`test_qwen4_gemv2.py`、`test_qwen4_host.py`、`test_qwen4_spec.py 8`）、`.auto/measure.sh:1-27` 的 `METRIC ms_per_token`（16-token 贪心 MTP best-of-3）与 `VERIFICATION.md:15-23` 的 C1–C7 针对 q4idx 模型；可作为新引擎门的形式模板与回归，但**不是 Pack 权重的通过结果**。本次仅阅读这些脚本，**未运行**。
- **内存门（已实测，2026-12-26 修正为可归因判据）**：原「`vm_stat` 四个增量必须为 0」在共享 16 GiB 宿主机上**不可归因**——实测空闲对照窗出现过 `Swapouts=+163040`、`Pages stored in compressor=-144814`（其他进程在换页），而解码窗内 `Pages stored in compressor=+78249~+166227`。修正后的门只打本进程可归因的量：① 解码期常驻峰值 ≤14.0 GiB（实测 2.89–4.01 GiB，含 8 层与 40 层）；② 解码窗内 `Swapouts` 增量 == 0（实测两次均 `+0`，空闲对照出现 `+163040`）；③ 系统级 compressor/`Swapins` 增量仅**报告**并附两个空闲对照，不作门。`majflt` 不作换页信号：`+16226~+40129` 是自身 mmap 权重文件首次触碰的合法页入。预算门槛 ≤14.0 GiB 高于设备 `recommendedMaxWorkingSetSize=12.695 GiB`。
- **分词器门**：`D/tokenizer.json` BPE、`vocab=248044`、`merges=247587`、`added_tokens=33`、`byte_fallback=False`、`ignore_merges=True`；`D/tokenizer_config.json` `add_bos_token=False`、`eos_token='<|im_end|>'`、`pad_token='<|endoftext|>'`、`split_special_tokens=False`；`D/generation_config.json` `eos_token_id=[248046,248044]`。须先对齐 `qwen4_text.py:21-23` 的 `\p{M}` 正则；`QWEN35_BONSAI_SPEC.md:123-131` 的 11 条串对照本次未重跑。

> **关于第 5 份领域规格（「分词器与验收判据」）**：其原文 `summary="test"`、`formulas/claims/pitfalls` 三数组全空，不含任何可核验的公式、结论或坑点。因此本文件未把该规格的任何陈述作为条目写入；本节中的分词器与验收事实均直接取自上文引用的实际文件与脚本。

---

## ⑤ 16 GB 内存预算与流式加载策略

### 5.1 硬上限与禁止事项

- 硬件：`17,179,869,184 B` 统一内存、`16,384 B` 页、`maxBufferLength=9,534,832,640 B (8.880 GiB)`、`recommendedMaxWorkingSetSize=13,631,488,000 B (12.695 GiB)`。
- 权重文件：`11 safetensors = 11,606,091,112 B (10.809 GiB)`，`128 .tern = 4,416,098,944 B (4.113 GiB)`，合计 `16,022,190,056 B (14.922 GiB)`；整目录下载（`SHA256SUMS` 149 文件）`16,046,338,932 B = 14.944 GiB`，占 RAM `93.4%`（含 `.DS_Store` 时下载为 `16,046,362,706 B`，比例同为 93.4%）。
- GPU 状态：按 `qwen4_host.py:35-37,420-458` 的 `CTX=4096, NQSA=11`，`b=300,805,260 B (286.87 MiB)`、`b2=601,610,520 B (573.74 MiB)`、`snap=67,174,400 B (64.06 MiB)`，合计 `969,590,180 B (0.903 GiB)`（含 MTP scratch；单 token 路径可再减）。
- 全量常驻不可行：`14.944 + 0.903 + 2.202 (wired 基线，随时间变化) ≈ 18.05 GiB > 16 GiB`。
- 禁止 `unpack.py` 式展开：全量 bf16 `111,036,131,654 B`（≈111 GB）；单层专家 bf16 `1.5 GiB`（down 512 MiB + gate_up 1024 MiB）；单个 Engram 分片 bf16 `320,007,168 B = 305.2 MiB`（全表 40.96 GB）。
- 偏移量与缓冲：`16,022,190,056 B` 超过 32 位偏移空间与 `maxBufferLength`，**必须建 139 个 MTLBuffer 或用 `(file_id, uint32_offset)` 编址**；单文件均 `<4 GiB`（最大 `1,806,824,480 B`），不存在单文件分块需求。

### 5.2 分项预算表（单位 GiB，按 `1024^3` 换算）

| 项 | 大小 | 说明 |
|---|---:|---|
| GPU 状态（b + b2 + snap） | 0.903 | 按 `qwen4_host.py:_alloc_state` 算术推导；单 token 可减 |
| 稠密共享常驻（shared + small + embeddings） | 2.699 | `(1,806,824,480 + 58,710,536 + 1,033,011,616)/1024^3` |
| 热专家上限 | ≤ 6.0 | 按选中专家稀疏字节区间加载/缓存 |
| 热 Engram 上限 | ≤ 0.964 | **30 片 × 34,500,773 B / 1024^3 = 0.964 GiB**（= 1.035 GB 十进制；每片 32.90 MiB） |
| 系统 wired 保留 | ≥ 2.2 | 实测基线随时间变化，须现场量取 |
| **合计** | **≈ 12.766** | ≤14.0 GiB 工程上限，但高于 `recommendedMaxWorkingSetSize 12.695 GiB`，须以实测增量门为准 |

### 5.3 流式加载策略

1. **页对齐 mmap + `buffer_nocopy`**：按 §1.2 的 `base/delta/buf_len` 契约（参照 `qwen35_host.py:94-108,160-162`，不照抄 `qwen4_host.py:385` 的向下截尾）；`mmap offset` 必须为 `0` 或 `base`，绝不能用 `delta`；若驱动拒绝 `buf_len` 超出文件尾，先零填充文件到整页（`QWEN35_BONSAI_SPEC.md:434-435`）。虚拟映射 139 文件不等于全部物理常驻，但 GPU 逐页缺页会把文件页推入 page cache。
2. **Engram 按需查行**：PLE 线性哈希用 `layer_multipliers[3]` 与 `ngram_heads_offsets[16]/ngram_heads_vocab_sizes[16]`（和为 `160,003,086`，对齐 `160,003,584=128×1250028` 行）得 `r_global ∈ [0,160003584)`；`shard=r_global//1250028` → `lookup/{shard:03d}.tern`，`row=r_global%1250028`；每文件在层 1 查 16 行 × 128 维，每行仅 26 B 三值码 + 2 B F16 scale = 28 B/行；冷片 `MADV_DONTNEED`、热片 `MADV_RANDOM`、LRU ≤30 片均为**设计建议（仓库中尚未实现或验证）**。16 KiB 页粒度物理 I/O 远大于 28 B 逻辑读取，且 `QWEN4_METAL_PLAN.md:114-115` 明确指出 mmap 页被换出时 GPU 缺页行为需要实测，必要时退回 CPU 读 mmap → staging buffer → GPU。
3. **专家稀疏读**：每 part `54,421,095 B` 覆盖 64 个专家，`850,330 B/专家`；top-8 × 40 层 ≈ `0.253 GiB/token`。若按整 part 读，超几何期望命中 `3.614` part/层 → ≈ `7.868 GB/token`（禁止）。`.tern` 的 scale 为奇字节，只读行时亦须 `.copy()` 后再解释 `<f2`。
4. **小元数据常驻**：`levels[4]`、`signs[512/2048/4096]`、`rotation[512,512]` 与 safetensors 头索引常驻小 buffer，避免逐 token 重建。

### 5.3b 2-token 验证路径（MTP 投机解码，2026-12-26）

`PupsMetal` 的 2-token pass 需要重写三处：`_qsa2_a_emit`/`_gdn2_emit`（基础类的 `q4_gemv2wr_*` 按 256 值块 stride，pack 的 Q8_0 staging 是 32 值块 → 改走逐行 `_gemv2`）、`_ple2`（role 62 已 F32，去掉 `q4_deq_f16`）、`_moe2_experts`（16 槽流式专家，rowmap 偏移 0/32）。`snap_ssm` 必须是完整 48 MiB（2-token 的 SSM ping-pong 要写 token 0 的状态）。64 token：149.3 → 94.6 ms/token，接受率 88%，输出与贪心一致。

### 5.4 存储层级实测与专家 LRU（2026-12-26，已实现于 `tools/pups/pups_host.py`）

**设备读曲线**（`F_NOCACHE` + `preadv`，`experts-00004-of-00004.safetensors`，冷偏移；卷为 USB SSD、HFS+、91 % 满）：

| 请求大小 | QD 1 | QD 32 |
|---|---|---|
| 4 KiB | 0.05 GiB/s | |
| 64 KiB | 0.23 | |
| 256 KiB | 0.56 | 1.14 |
| 1 MiB | 0.85 | **1.20**（10 Gbps 链路上限） |
| 16 MiB | 1.05 | |
| **我们的 566 KiB 随机记录** | **0.12** | QD 8 → 0.98，QD 16 → 1.01 |

结论：mmap 缺页驱动的 readahead 等价于 QD 1，正好落在曲线最差点（0.12 GiB/s）；同一批字节在 QD 8–16 下快约 8×。**不要用 mmap 做冷读**。

**路由复用**（64 token 贪心链）：20,480 次 (layer, expert) 选择只有 2,023 个不同对 → 重复率 90.1 %，工作集 ≈1.7 GB。LRU 模拟：512 MiB → 79.6 %，1 GiB → 88.9 %，2 GiB → 90.1 %。

**每 token 字节账本**：lm_head 515.3 MiB（全局）+ 其他全局 51.5 + 每层稠密 1808.1（40 层）+ 专家槽 261.2 = **2.57 GiB/token**。

**文件系统对照**：同一卷上的 APFS 稀疏镜像（拷入一个分片）比 HFS+ 原文件**更慢**（顺序 0.63 vs 1.05 GiB/s，QD16 随机 0.46 vs 0.98）；镜像是 HFS+ 上的单个文件，所以这是「APFS + 新分配 extent」，不是真正的 APFS 分区，但足以说明 HFS+ 不是瓶颈。镜像已分离删除。

**设备计数器对账**（`prof_storage.py reconcile`）：64 token 解码窗内 `iostat -Id disk6` 报 1866.9 MB，我们请求 1752.5 MB → 放大 **1.07×**（设备 27.8 MiB/token vs 请求 26.1 MiB）。

**实现**：`(layer, expert)` → 6 个字节切片（gate_up/down × trits/scale/ratio）存 `OrderedDict` LRU，容量 `PUPS_XCACHE_MB`（默认 4096，0 关闭即走 mmap 对照路径）。命中 = 849 KiB memmove 进既有槽缓冲（26 GiB/s），内核不变；未命中 = 该层所有缺失专家的 48 个切片展平成一个请求列表，交给常驻 16 线程池（`PUPS_XCACHE_QD`）并行 `preadv`。效果：稳态 226 → 125–150 ms/token；冷启动首 token 1383 → 449 ms；`PUPS_XCACHE_MB=0` 与 `1536` 的 logits 逐位相同。

**稳态与地板**（32 token，`PUPS_XCACHE_MB=1536`）：tokens 17–32 p50 **119.6** / p95 **146.7** / min **101.2** ms，命中率 96–97 %，设备读 7–9 MiB/token；**缓存大小随链长而变**：32 token 时 1536 与 4096 无差别（工作集 1.7 GB）；256 token 时缓存涨到 2.50 GiB / 3151 项，4096 比 1536 快 ~6 % p50、~11 % p95（末半 p50 108.5 vs 115.3），6144 无进一步收益（工作集在此 prompt 上饱和）。剩余 9.9 % compulsory miss 是地板。3 类文本 × 512 token（缓存跨 prompt 保留，4096 MiB）：命中率 98.5 %（散文）/ 99.4 %（代码）/ 99.3 %（重复文本），末半 p50 109.3 / 106.8 / 125.3 ms，缓存涨到 3.17–4.00 GiB（5050 项即到顶）。去掉 80 次 route→gather 同步（用过期专家）的纯 GPU 时间是 59–67 ms → 2.57 GiB @ ~40 GiB/s，同步仅占 ~13 ms，内核效率与 qwen4 引擎（39.7 GB/s）同量级。地板 ≈ GPU 65 + staging 35（25 ms 设备 + 10 ms memmove）≈ 100 ms。40 层 numpy 门在缓存开启下全 PASS（argmax 96932 相等、logits max|Δ|=1.812e-5、路由 40/40、流式==已验证逐位）。

---

## ⑥ 分阶段实现计划（每阶段一个可独立运行的门）

| 阶段 | 交付物 | 可独立运行的门（通过条件） |
|---|---|---|
| **S0 布局与零拷贝加载器** | pack 索引结构 + 11 safetensors / 128 `.tern` 页对齐 mmap + `buffer_nocopy` + `(file_id, uint32_offset)` 编址 | 运行索引/偏移校验脚本：11 头长度与 `data_start` 匹配 §1.2 表；2600 条目 `delta+data_offsets[1]<=buf_len` 全真；128 shard 一一映射；139 个 nocopy buffer 创建成功（11 safetensors + 128 `.tern`）、无 `mmap offset` 非页对齐 |
| **S1 四类解码 oracle 与行直解** | 独立 numpy/torch oracle（不调用 `Pack` 方法）+ 8-bit / 原生 / expert / lookup 四类逐张量与按行直解 | 运行 L1 位级对拍：四类代表张量 + 两种 n 宽度各 4 分片行直解全部 `bit_exact True, max_abs_diff 0.0`（复核基线已通过） |
| **S2 稠密 Q8_128 路径接入** | 8-bit Q8_0 无损转换 staging（或新 `pp_q8_128_gemv`）+ `embed_tokens` / `lm_head` / HC / GDN / QSA 小权重角色映射（含偶奇与交错置换） | 单 token embed→lm_head 与 30 GDN + 10 QSA 层 0/3 及全层置换后的 GEMV 输出与 oracle 位级/数值一致；复用 `q4_gemv_sg4` 或新内核不读错字节 |
| **S3 Engram 行 gather 与 PLE** | `pp_ple_emb_row`（26 B codes + 2 B F16 scale → 128 floats）+ PLE 哈希行空间 `160,003,584` + LRU ≤30 片（建议） | 层 1 的 16×128 `ple_emb` 行与 `Pack.lookup` 逐位相等，PLE 层输出与独立 CPU 参考一致；热片上限与 `buf_len=34,504,704` 断言通过 |
| **S4 专家三值 + 激活侧 FWHT** | `q35_fwht_sign(inverse=1)` 激活侧变换 + `pp_moe_gu8` / `pp_moe_down8`（及 2-token 变体）+ 4 part 同序配对 | 专家 GEMV 与 `Pack.expert` 位级对拍；激活侧等价 `max|W·x - w_pre·(signs⊙(H512 x)/sqrt(512))| ≈ 1.6e-6`；路由 top-8 与 `q4_moe_combine8` 数值一致 |
| **S5 全层前向与内存流式门** | 40 层端到端单 token 贪心（禁 MTP）+ 按选中专家字节区间加载 + 内存压缩/换出增量监测 | L2 单层数值门 40 层全过（含 29 个未验证 GDN 层置换）；100 token 解码常驻 ≤14.0 GiB 且记录 `vm_stat` 压缩/换入换出增量（门本身此前未运行，此阶段首次实测） |
| **S6 分词器对齐与端到端验收** | `qwen4_text.py:21-23` 正则对齐 `\p{M}` + 贪心 ≥32 token 三向/两向一致性脚本 + 延迟基线 | Metal 与独立 numpy oracle 在 Pack 权重上 ≥32 token argmax id 全等；`\p{M}` 串对照通过；以 `.auto/checks.sh` / `VERIFICATION.md` 形式输出本模型的 C1–C7 记分卡 |

---

## 附：复核与证据口径

- 本文数值来自对 `D/pack.json`、`D/unpack.py`、`D/config.json`、`D/tokenizer.json`、`D/tokenizer_config.json`、`D/generation_config.json`、`D/SHA256SUMS` 及 11 个 safetensors 二进制头、128 个 `.tern` 的只读解析，以及本仓库 `qwen4_host.py`、`qwen35_host.py`、`kernels_qwen4.msl`、`kernels_qwen35.msl`、`QWEN35_BONSAI_SPEC.md:422-435`、`QWEN4_METAL_PLAN.md:106-115`、`scripts/qwen4_pack.py`、`scripts/qwen4_quants.py`、`.auto/checks.sh`、`.auto/measure.sh`、`VERIFICATION.md` 的只读查阅；并含 swift/ctypes 对 Metal `maxBufferLength`、`recommendedMaxWorkingSetSize`、`makeBuffer(bytesNoCopy:)` 的实测。
- 所有逐张量/逐行 oracle、几何/置换数值比对在本次汇总所属的五份复核中已执行且 `bit_exact True`；`SHA256SUMS` 全量哈希、40 层完整解码、`device='cuda'` 路径、100 token 内存增量、`.auto/checks.sh` 五个脚本与 11 条 tokenizer 串对照均**未运行**，不得视为已通过。
- 本文对输入材料的两处算术做了订正并直接采用订正值：`align_up(34,500,773, 16,384) = 34,504,704`（尾填充 3,931 B）；Engram 元素数 `20,480,458,752 = 128 × 160,003,584`。其余在复核中被推翻的结论（见文首列举的错误类别）一律未收录。
