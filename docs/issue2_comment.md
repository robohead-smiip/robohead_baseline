# Issue #2 更新正文（Track 1 复现 · V100）

> 用法：整段复制到 Issue #2 评论。若仓库已配置 PAT，可直接用 `gh issue comment` 发布。

## 一、环境与代码台账

| 项目 | 值 |
| --- | --- |
| 主机 | layoutgpu（Red Hat 9.4，5.14.0-427.35.1.el9_4），2× Tesla V100-PCIE-32GB（共享） |
| 外层 NeMo Speech | `dff4ec85a0bc99956448da1c2978077fe6999ee1` |
| 内层 robohead_baseline | 基准 `2b7947e3198288c01f2ee149c7e832fe248f5e43`；精度分支 `v100-precision`（`819104d`） |
| 文档分支 | `docs/reproduction` |
| torch / CuPy / lhotse / meeteval / qwen-asr | 2.10.0+cu128 / 13.6.0 / 2.0.1 / 0.4.3 / 0.0.6 |
| 精度 | 分段 FP32（`ROBOHEARD_DIAR_PRECISION=32`）、识别 FP16（`ROBOHEARD_ASR_DTYPE=float16`） |

V100（sm_70）无原生 BF16，故把写死的 `bf16` / `torch.bfloat16` 改为环境变量控制，默认值仍为 bf16，对非 V100 环境零影响（提交 `819104d`）。

依赖修正（仅环境，不改基线逻辑）：`lhotse 2.0.0a6 → 2.0.1`（缺 `has_graph_restorable_sources`）；补 `nagisa==0.2.11`、`soynlp==0.0.493`、`kaldiio`。无 root 无法装系统包，ODAS 用 micromamba 建独立依赖前缀编译 `odaslive`。

## 二、数据与权重溯源

| 对象 | 来源 | 校验 |
| --- | --- | --- |
| 数据 | 官方 17 分卷（前 16 卷各 17,179,869,184 B + `part-016` 14,685,145,367 B = 289,563,052,311 B），ZipCrypto，口令 `RoboHEARD` | 拼接后 `RoboHEARD2027_train.zip` sha256 `ff42d3b9be524b3ea97d138b2c953b00cce525f99c248b83e75ec0b9d069361d`，与分卷累加一致（双向校验 579 GB / 35 min） |
| B001 权重 | `Qwen/Qwen3-ASR-1.7B` commit `7278e1e7…` | 分片 4,220,320,824 + 478,200,688 B |
| B002 权重 | `SMIIP-lab/Qwen3-ASR-FT-robohead` commit `1edb3ddadb9c96833cbfdc8c8b9b382d21009a64`（README 声明 base_model 为 Qwen3-ASR-1.7B，在 RoboHEARD train 上微调） | `model.safetensors` sha256 `c918057dd9ba05a0b9dda02ab7ba4e2fb2c5ebd3f014b369a9ef5f47e6c023f2`，与 HF LFS 记录一致 |

huggingface.co 在本机不可达，统一下载走 `HF_ENDPOINT=https://hf-mirror.com`。

## 三、划分校验（stage 0）

| 分区 | 会话数 | 音频时长 | 参考片段 |
| --- | ---: | ---: | ---: |
| train | 135 | 24.893 h | 26180 |
| val | 28 | 5.044 h | 5940 |

与官方公布数字一致。清单校验值：`val/sessions.csv` `1f3345393b6cb5c6…`、`val/reference.seglst.json` `a20f40916b70c6e7…`、`train/sessions.csv` `563817a424a967e7…`。

## 四、单会话 smoke（S031）

- tcpCER **40.2678%**（782/1942，ins 121 / del 330 / sub 331）
- 229 段非空、4 说话人（0: 187.67 s / 1: 100.72 s / 2: 17.86 s / 3: 23.72 s），RTTM 259 段，覆盖 0.21→701.39 s
- 耗时 107 s（前端）+ 116 s（识别评分）；本进程显存峰值 6822 MiB
- 已抽听 4.5–10.5 s 片段，原始峰值仅 0.0494（≈ −26 dBFS），素材本身电平很低

## 五、val 全量双权重（三轮，位级一致）

| 权重 | 官方 tcpCER | 复现 tcpCER | I / D / S（N=64272） |
| --- | ---: | ---: | --- |
| B001 原始 Qwen3-ASR-1.7B | 52.82% | **50.17581528503858%** | 5055 / 16793 / 10401 |
| B002 官方微调 Qwen3-ASR-FT-robohead | 50.49% | **47.896440129449836%** | 5602 / 15517 / 9665 |

复现值比官方低约 2.6 个百分点，方向一致（微调权重更优）；差异来源主要是 V100 上的精度降级（FP32/FP16 替代 BF16）与共享卡算力。

| 轮次 | 运行目录 | 时间 | 前端 | B001 | B002 | 合计 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 1 | `track1-oseYHpwm` | 2026-12-11 | ≈46 min | ≈54 min | ≈45 min | — |
| 2 | `track1-OLedDZ4Z` | 2026-12-12 11:43→14:05 | 2724 s | 3022 s | 2772 s | 2 h 22 min |
| 3 | `track1-OLedDZ4Z-r3` | 2026-12-14 11:42→14:05 | 2700 s | 3219 s | 2658 s | 2 h 22 min 57 s |

第三轮为独立新目录，复用同一 DATA（两份清单 sha256 双向校验一致），结果不止分数相同——

| 文件 | sha256（r3 与 r2 完全相同） |
| --- | --- |
| B001 `hypothesis.seglst.json` | `b73fc6bba1f0d4ca6a9ce169c4cfc4b1ecb5c73b243263e7aac95d9384d6f36b` |
| B001 `scores.json` | `5946719c57acf9f83f023b10e80ed423bc5241298bf6156a2baf8d5708555455` |
| B002 `hypothesis.seglst.json` | `43aed6d5feb5269e1f704dd4cdcad20e52586ec1fa3874f1ce4356e67f27971a` |
| B002 `scores.json` | `21046b078eae2d69dee8dde7e157a156ded4a0ec353eff67d75194ad90c67001` |

即识别输出与评分文件**位级一致**，说明该基线在固定 DATA、固定精度、固定卡型下确定性可复现。

## 六、手册要求的核验项

| 检查项 | B001 | B002 |
| --- | --- | --- |
| 覆盖会话 | 28/28，无缺失 | 28/28，无缺失 |
| 预测片段数 | 6970 | 6970 |
| 空识别会话 / 空文本片段 | 无 / 0 | 无 / 0 |
| 非法时间戳（start≥end、负起点） | 0 / 0 | 0 / 0 |
| 会话内时间递增 | 全部正常 | 全部正常 |
| 重复文本 | 253 种 / 1310 段；相邻完全重复 163 次 | 312 种 / 1321 段；相邻完全重复 141 次 |

重复文字判读：高频重复全部是语气词（B001 最高「嗯。」S067×51；B002 最高「哦」S067×34），属原素材填充词密度高，不是 GSS 重复投喂；无整段长句原样重复。

## 七、用保存预测重算分数（复核）

`--stage 1` 只读已保存 `hypothesis.seglst.json` 重跑 meeteval，不碰 GPU、不重跑推理。三轮 × 两权重 = 6 次，全部与首次评分逐位一致（含 `accuracy` 整块明细），单份耗时 3–4 s。因此 50.1758% / 47.8964% 只依赖已保存预测与参考标注，可被第三方独立复核。

## 八、耗时与显存

| 阶段 | 耗时（val，5.044 h 音频） | RTF | 整卡峰值 | 估算本进程峰值 |
| --- | --- | ---: | ---: | ---: |
| 前端 stage 2–3（WPE + ODAS + Nemotron 分段 + GSS） | 2700 s | 0.149 | 30314 MiB | 7646 MiB |
| B001 识别 + 评分 | 3219 s | 0.177 | 27632 MiB | 4964 MiB |
| B002 识别 + 评分 | 2658 s | 0.146 | 27884 MiB | 5216 MiB |

同卡另有他人常驻约 22.6 GB，故整卡峰值高、本进程占用仅 5–8 GB。60 s 细采样本进程峰值 8084 MiB（前端 GSS 段）。跑完 GPU0 回落至 22668 MiB，无残留进程。

## 九、独立 dev 分区（流程就绪，成绩待官方数据包）

组委会 dev 包截至 2026-12-14 仍未发布（`shared/datasets/` 只有 train 相关）。已写好 `bin/run_dev.sh`，自动识别三种形态：

| 形态 | 目录特征 | 清单生成 | 评分阶段 |
| --- | --- | --- | --- |
| A | `Audio_AEC/` + `DOC_AEC/` | `utils/prepare_data.py` | stage 7 |
| B | 仅 `Audio_AEC/` | `utils/prepare_manifest.py` | stage 6（登记"待评分"） |
| C | 已有 `sessions.csv` | 直接使用 | 有参考则 7，否则 6 |

已用形态 B 端到端演练（S031+S032 仅音频，无参考）：472 窗口（229/243），两模型各 472 片段、0 空文本、非法时间戳 0，前端 4:00 + B001 4:08 + B002 3:24 = 11 min 32 s。演练中修掉一个真实坑：`prepare_manifest.py` 输出相对 `--data-root` 的路径，前端按 `data_dir` 解析会报 `LibsndfileError`，脚本内已转为绝对路径。

dev 两行成绩（官方 67.19% / 63.36%）待数据包到达后按同一流程补齐。

## 十、指标覆盖与工具链限制（不是漏跑）

| 指标 | 官方文档 | 发布版代码 | 本次 |
| --- | --- | --- | --- |
| tcpCER | 成绩表主指标 | `utils/score.py` 输出 `tcpcer_pct` | 已完整复现 |
| cpCER | 成绩表并列列出 | `score.py` 无 cpCER 计算 | 未实现，属工具链限制 |
| DER | 说明可 `--score-der true` | `robohead_evaluate_v1.sh` 与 `score.py` 均无该参数解析 | 未实现，属工具链限制 |

## 十一、未关闭项

1. dev 包未发布，dev 两行成绩待补。
2. stage 1 / 4 / 5 训练链路未跑（`data/train` 只有清单与参考，无 `train.jsonl`，未生成 `exp/qwen3_asr/`）。当前目标是复现已发布权重与分数，未自训；若手册要求跑通训练链路需另行确认。
3. 提交包 ZIP 与 `utils/submission.py` 入库自检尚未做。
4. 中间 ZIP（289 GB）仍保留，确认无需重解压后可删除。

## 十二、产物

三个运行目录（结果位级相同）：`workdir/runs/track1-oseYHpwm`（2026-12-11）、`track1-OLedDZ4Z`（12-12 主用）、`track1-OLedDZ4Z-r3`（12-14 第三轮）。

每个目录含：`data/val/{sessions.csv,reference.seglst.json}`、`frontend/val/{pred.rttm,segments.json}`、`{B001,B002}/val/{hypothesis.seglst.json,scores.json}`、`rescore/{B001,B002}/val/scores.json`、`logs/`（分块日志、总输出、显存采样、每块耗时）。
