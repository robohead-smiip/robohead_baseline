# Track 1 实验台账

运行编号 `track1-oseYHpwm`，目录 `/data/projects/roboheard/workspaces/zhuyongqi/workdir/runs/track1-oseYHpwm/`。

## 环境快照

| 组件 | 版本 |
| --- | --- |
| NeMo Speech | 3.1.0+dff4ec85a0（外层 `dff4ec85a0bc99956448da1c2978077fe6999ee1`） |
| robohead_baseline | `2b7947e3…` + 分支 `v100-precision`（`819104d`） |
| torch / torchaudio | 2.10.0+cu128 |
| transformers | 4.57.6 |
| qwen-asr | 0.0.6（nagisa 0.2.11、soynlp 0.0.493） |
| lhotse | 2.0.1（由 2.0.0a6 升级） |
| meeteval | 0.4.3 |
| cupy | 13.6.0 |
| GPU | Tesla V100-PCIE-32GB ×2（共享） |
| 精度 | 分段 FP32，识别 FP16 |

## 模型

| 权重 | 目录 | 大小 | 校验 |
| --- | --- | ---: | --- |
| Nemotron-3-Diarization | `track1/models/Nemotron-3-Diarization` | 190 MB | sha256 `867c53f552998f77…` |
| Qwen3-ASR-1.7B | `track1/models/Qwen3-ASR-1.7B` | 4.4 GB | 分片 4220320824 + 478200688 bytes；来源 `Qwen/Qwen3-ASR-1.7B` commit `7278e1e7…` |
| Qwen3-ASR-FT-robohead | `track1/models/Qwen3-ASR-FT-robohead` | 3.9 GB | `model.safetensors` 4,076,191,640 B，sha256 `c918057dd9ba05a0b9dda02ab7ba4e2fb2c5ebd3f014b369a9ef5f47e6c023f2`；来源 `SMIIP-lab/Qwen3-ASR-FT-robohead` commit `1edb3ddadb9c96833cbfdc8c8b9b382d21009a64`（README 声明 base_model 为 Qwen3-ASR-1.7B、在 RoboHEARD train 上微调） |

数据侧：官方 17 分卷拼接后 `RoboHEARD2027_train.zip` 的 sha256 为 `ff42d3b9be524b3ea97d138b2c953b00cce525f99c248b83e75ec0b9d069361d`，与分卷逐卷累加值一致（双向校验，读 579 GB / 35 min）。组委会未发布官方 checksum，无法再向上溯源。

## 实验记录

| 序号 | 日期 | 分区 | 内容 | 结果 | 备注 |
| ---: | --- | --- | --- | --- | --- |
| 1 | 2026-12-11 | — | 环境自检（ODAS 编译、依赖修正、check_setup --gpu） | 通过 | 无 root，ODAS 用 micromamba 依赖前缀编译 |
| 2 | 2026-12-11 | train/val | stage 0 生成固定划分 | 135/24.893 h，28/5.044 h | 与官方数字一致 |
| 3 | 2026-12-11 | smoke（S031） | 前端 + B001 识别 + 评分 | tcpCER 40.27% | 前端 2:28，识别评分 2:09，显存约 5 GB |
| 3b | 2026-12-12 | smoke（S031） | 换用新运行目录 track1-OLedDZ4Z 复跑，带显存采样 | tcpCER 40.2678%（782/1942，ins 121/del 330/sub 331） | 前端 107 s、识别评分 116 s；本进程显存峰值 **6822 MiB**，整卡采样最高 30334 MiB（含他人 22.6 GB） |
| 4 | 2026-12-11 | val | 前端 stage 2–3 | 46 min | 28/28 会话产出 pred.rttm 与 segments.json |
| 5 | 2026-12-11 | val | B001（Qwen3-ASR-1.7B） | **50.18%** (I 5055 / D 16793 / S 10401, N 64272) | 官方 52.82% |
| 6 | 2026-12-11 | val | B002（Qwen3-ASR-FT-robohead） | **47.90%** (I 5602 / D 15517 / S 9665) | 官方 50.49% |
| 7 | 2026-12-11 | val | 用保存预测重算（stage 1） | 50.1758% / 47.8964% | 与首次评分逐位一致 |
| 8 | — | dev | 独立开发分区（真实数据） | 待评分 | 截至 2026-12-12 组委会 dev 包未到服务器 |
| 9 | 2026-12-12 | val | 新运行目录 track1-OLedDZ4Z 全量复跑（前端 2724 s → B001 3022 s → B002 2772 s，合计 2 h 22 min） | **50.1758% / 47.8964%** | 与第 5–7 行逐位一致；两份预测 6970 段、28/28 会话、空文本 0、非法时间戳 0；本进程显存峰值前端 7626 MiB、识别 5216 MiB |
| 10 | 2026-12-12 | dev（模拟） | `bin/run_dev.sh` 端到端演练：S031、S032 仅音频构造 `data/devsim/`，无参考标注 | 两模型各 472 片段、2/2 会话、空文本 0、tcpCER 待评分 | 前端 4:00、B001 4:08、B002 3:24，合计 **11 min 32 s**，产物 485 MB；覆盖形态 B（仅音频）路径 |
| 11 | 2026-12-14 | val | 主用目录 track1-OLedDZ4Z 用保存预测重算分数（`--stage 1`，B001+B002 各 4 s） | **50.17581528503858 / 47.896440129449836** | 与原评分逐位一致，`accuracy` 整块明细亦相同；首轮 oseYHpwm 已于 2026-12-11 21:01 做过同样复核，结论一致 |
| 12 | 2026-12-14 | val | 第三轮独立复跑：新目录 `track1-OLedDZ4Z-r3`，复用同一 DATA（两份清单 sha256 双向校验一致），脚本 `bin/run_val_r3.sh`，前端 2700 s → B001 3219 s → B002 2658 s，11:42:16→14:05:13，合计 **2 h 22 min 57 s** | **50.175815% / 47.896440%** | 与第 9 行不止分数相同：`hypothesis.seglst.json` 与 `scores.json` 四个文件 sha256 全部相同（位级一致）；两份预测 6970 段、28/28 会话、空文本 0、非法时间戳 0；整卡峰值前端 30314 / B001 27632 / B002 27884 MiB，估算本进程 7646 / 4964 / 5216 MiB；60 s 细采样本进程峰值 8084 MiB |
| 13 | 2026-12-14 | val | 在 `track1-OLedDZ4Z-r3` 上再做一次 rescore（`--stage 1`，3 s / 4 s） | 50.17581528503858 / 47.896440129449836 | `scores.json` 整块（含 accuracy）与原评分完全相同；至此三轮 × 两权重共 6 次重算全部一致 |

## 异常与处理

| 现象 | 原因 | 处理 |
| --- | --- | --- |
| `nemo.collections.asr` 导入报 `has_graph_restorable_sources` 缺失 | lhotse 2.0.0a6 过旧 | 升级到 lhotse 2.0.1 |
| `qwen_asr` 导入缺 `nagisa` | 依赖未装 | 装 nagisa 0.2.11、soynlp 0.0.493 |
| `funasr` 导入缺 `kaldiio` | 依赖未装 | 装 kaldiio |
| ODAS 编译 `fftw3.h not found` | 系统无开发包 | 依赖前缀 + `-I$BUILD/include`、`-L$BUILD/lib` |
| 数据解压全部 “incorrect password” | 分卷 ZIP 为 ZipCrypto 加密 | 用口令 `RoboHEARD` 解压 |
| 权重下载 `Network is unreachable` | huggingface.co 不可达 | 改用 `hf-mirror.com` |
| V100 上 bf16 精度不可用 | Volta 无原生 BF16 | 分段 FP32 / 识别 FP16，环境变量控制精度 |
| dev 演练前端报 `LibsndfileError: Error opening .../data/dev/Audio_AEC/S031.wav` | `prepare_manifest.py` 写相对 `--data-root` 的路径，前端按 `data_dir` 解析 | `run_dev.sh` 增加一步把 `audio_filepath`、`audio_channels` 转绝对路径后重跑通过 |