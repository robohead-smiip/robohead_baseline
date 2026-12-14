# Track 1 基线复现说明（V100）

本文件记录 RoboHEARD Track 1 官方基线在 V100 服务器上的复现过程、适配改动与实测结果。

## 1. 环境与代码

| 项目 | 值 |
| --- | --- |
| 服务器 | layoutgpu（Red Hat 9.4，5.14.0-427.35.1.el9_4） |
| GPU | Tesla V100-PCIE-32GB ×2（与他人共享，空闲约 10 GB/卡） |
| Conda 环境 | `robohead`（Python 3.12.16） |
| torch / torchaudio | 2.10.0+cu128 / 2.10.0+cu128 |
| CuPy | 13.6.0（cupy-cuda12x） |
| NeMo Speech（外层） | `dff4ec85a0bc99956448da1c2978077fe6999ee1` |
| robohead_baseline（内层） | 基准 `2b7947e3198288c01f2ee149c7e832fe248f5e43`（官方标签应为该提交，仓库内无 `baseline-official` 标签） |
| 复现分支 | `v100-precision`，HEAD `819104df43fd0e37121be74d80d497e307b1fa8b` |

依赖侧修正（均为环境问题，不改动基线逻辑）：

- `lhotse 2.0.0a6 → 2.0.1`：原版本缺少 `has_graph_restorable_sources`，`nemo.collections.asr` 无法导入。
- 补装 `nagisa==0.2.11`、`soynlp==0.0.493`、`kaldiio`：`qwen_asr` / `funasr` 导入所需。

## 2. 前端（ODAS）构建

服务器无 cmake、fftw3 等开发包且无 root，故用 micromamba 在用户目录建独立依赖前缀后编译：

```bash
BUILD=/data/projects/roboheard/workspaces/zhuyongqi/envs/odas-build
micromamba create -y -p "$BUILD" -c <conda-forge 镜像> \
  cmake pkg-config fftw libconfig alsa-lib pulseaudio libsndfile
cmake -S <odas src> -B "$PREFIX/build" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$PREFIX" -DODAS_INSTALL_EXECUTABLES=ON \
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  -DCMAKE_C_FLAGS="-I$BUILD/include" \
  -DCMAKE_EXE_LINKER_FLAGS="-L$BUILD/lib -Wl,-rpath,$BUILD/lib"
```

`odaslive` 安装到 `$CONDA_PREFIX/opt/odas/bin`，运行时需把 `$BUILD/lib` 加入 `LD_LIBRARY_PATH`。统一环境变量见 `workspaces/zhuyongqi/env.sh`。

## 3. 数据准备

组委会数据为分卷加密 ZIP（17 个 `.part-*`，289 GB），口令 `RoboHEARD`。

```bash
cat RoboHEARD2027_train.zip.part-* > RoboHEARD2027_train.zip
unzip -P RoboHEARD <zip> 'train/Audio_AEC/*' 'train/DOC_AEC/*' 'train/speakers.csv'
```

只解压 AEC 音频与对应标注（跳过 `Video/`，约 26 GB）。

`run_track1.sh --stage 0` 生成的划分与官方一致：

| 分区 | 会话数 | 音频时长 | 参考片段 |
| --- | ---: | ---: | ---: |
| train | 135 | 24.893 h | 26180 |
| val | 28 | 5.044 h | 5940 |

清单校验（sha256 前缀）：

- `val/sessions.csv`：`1f3345393b6cb5c6`
- `val/reference.seglst.json`：`a20f40916b70c6e7`
- `train/sessions.csv`：`563817a424a967e7`

### 3.1 数据与权重溯源

原始发布物为 17 个等大分卷（`part-000`…`part-016`，前 16 卷各 17,179,869,184 B，`part-016` 为 14,685,145,367 B，合计 289,563,052,311 B）。按卷号顺序拼接：

```bash
ls -v /data/projects/roboheard/shared/datasets/RoboHEARD2027_train_ok/RoboHEARD2027_train.zip.part-* | cat > list.txt
cat $(cat list.txt) > RoboHEARD2027_train.zip
sha256sum RoboHEARD2027_train.zip
```

拼接产物与分卷各自 sha256 的双向校验结果（读 579 GB，35 min 29 s）：

| 对象 | sha256 | 结论 |
| --- | --- | --- |
| 拼接后 `RoboHEARD2027_train.zip` | `ff42d3b9be524b3ea97d138b2c953b00cce525f99c248b83e75ec0b9d069361d` | 与分卷逐卷累加一致（`RESULT: SAME`） |

该校验只证明拼接无损，组委会未提供官方 checksum，故无法再向上溯源到原件。

权重来源与校验：

| 权重 | 来源 | commit | 本地校验 |
| --- | --- | --- | --- |
| Qwen3-ASR-1.7B（B001） | `Qwen/Qwen3-ASR-1.7B` | `7278e1e7…` | 两分片 4,220,320,824 + 478,200,688 B |
| Qwen3-ASR-FT-robohead（B002） | `SMIIP-lab/Qwen3-ASR-FT-robohead`（官方微调仓库，README 声明 base_model 为 Qwen3-ASR-1.7B、在 RoboHEARD train 上微调） | `1edb3ddadb9c96833cbfdc8c8b9b382d21009a64` | `model.safetensors` sha256 `c918057dd9ba05a0b9dda02ab7ba4e2fb2c5ebd3f014b369a9ef5f47e6c023f2`，与 HF LFS 记录一致 |

huggingface.co 在本服务器不可达，下载统一走 `HF_ENDPOINT=https://hf-mirror.com`。

## 4. V100 精度适配

V100 属 Volta（sm_70），无原生 BF16。固定版基线在 `track1/local/diarization.py` 写死 `precision=bf16`，在 `track1/local/recognize.py` 写死 `torch.bfloat16`。

改动（branch `v100-precision`，commit `819104d`）：把两处精度改为环境变量控制，默认值保持 `bf16` 不变，因此对非 V100 环境的行为完全一致。

- `track1/local/diarization.py`：`precision={os.environ.get('ROBOHEARD_DIAR_PRECISION', 'bf16')}`
- `track1/local/recognize.py`：`dtype=getattr(torch, os.environ.get('ROBOHEARD_ASR_DTYPE', 'bfloat16'))`

实测采用：分段 `precision=32`（FP32），识别 `float16`。两模型单会话推理均输出有效结果，无 NaN / 空输出。

## 5. 运行命令

```bash
source workspaces/zhuyongqi/env.sh
export ROBOHEARD_DIAR_PRECISION=32
export ROBOHEARD_ASR_DTYPE=float16
RUN=<运行目录>; DATA=$RUN/data; GPU=0

cd $BASE/track1
# 单会话
bash run_track1.sh --stage 2 --stop-stage 3 --split smoke --data-dir $DATA \
  --frontend-dir $RUN/frontend --gpu-id $GPU
bash run_track1.sh --stage 6 --stop-stage 7 --split smoke --data-dir $DATA \
  --frontend-dir $RUN/frontend --gpu-id $GPU \
  --asr-model models/Qwen3-ASR-1.7B --output-dir $RUN/B001/smoke
# 完整 val
bash run_track1.sh --stage 2 --stop-stage 3 --split val --data-dir $DATA \
  --frontend-dir $RUN/frontend --gpu-id $GPU
bash run_track1.sh --stage 6 --stop-stage 7 --split val --data-root $DATA/val \
  --frontend-dir $RUN/frontend --gpu-id $GPU \
  --asr-model models/Qwen3-ASR-1.7B --output-dir $RUN/B001/val
bash run_track1.sh --stage 6 --stop-stage 7 --split val --data-root $DATA/val \
  --frontend-dir $RUN/frontend --gpu-id $GPU \
  --asr-model models/Qwen3-ASR-FT-robohead --output-dir $RUN/B002/val
```

## 6. 结果

| 分区 | 权重 | 官方 tcpCER | 本次实测 | 运行编号 |
| --- | --- | ---: | ---: | --- |
| val 28 会话 | B001 原始 | 52.82% | **50.18%** | track1-oseYHpwm |
| val 28 会话 | B002 官方微调 | 50.49% | **47.90%** | track1-oseYHpwm |
| 独立 dev | B001 原始 | 67.19% | 待评分（未拿到 dev 包） | — |
| 独立 dev | B002 官方微调 | 63.36% | 待评分（未拿到 dev 包） | — |

补齐/删除/替换（val，N=64272）：

- B001：I 5055 / D 16793 / S 10401，共 32249
- B002：I 5602 / D 15517 / S 9665，共 30784

两份预测均覆盖 28/28 会话，空识别会话 0，空词片段 0，参考与假设无自重叠。

### 6.1 用保存预测重算分数（复核）

评分与识别解耦：只读取已保存的 `hypothesis.seglst.json`，重新执行 meeteval 评分，不触碰 GPU、不重跑推理。

```bash
cd "$BASE/track1"; export PYTHONPATH="$SPEECH"
bash ../robohead_evaluate_v1.sh --track 1 --stage 1 \
  --manifest-csv "$DATA/val/sessions.csv" \
  --reference-json "$DATA/val/reference.seglst.json" \
  --hypothesis-json "$RUN/B002/val/hypothesis.seglst.json" \
  --output-dir "$RUN/rescore/B002/val"
```

两个运行目录均已各做一遍，结果与首次评分逐位一致（含 `accuracy` 整块明细）：

| 运行目录 | 权重 | 首次评分 | 重算 | 一致 |
| --- | --- | ---: | ---: | --- |
| track1-oseYHpwm（2026-12-11 21:01） | B001 | 50.17581528503858 | 50.17581528503858 | 是 |
| track1-oseYHpwm | B002 | 47.896440129449836 | 47.896440129449836 | 是 |
| track1-OLedDZ4Z（2026-12-14 11:38） | B001 | 50.17581528503858 | 50.17581528503858 | 是 |
| track1-OLedDZ4Z | B002 | 47.896440129449836 | 47.896440129449836 | 是 |
| track1-OLedDZ4Z-r3（2026-12-14 14:07） | B001 | 50.17581528503858 | 50.17581528503858（3 s） | 是（`scores.json` 整块相等） |
| track1-OLedDZ4Z-r3 | B002 | 47.896440129449836 | 47.896440129449836（4 s） | 是（`scores.json` 整块相等） |

因此 50.1758% / 47.8964% 只依赖已保存的预测文件与参考标注，可被第三方独立复核。

### 6.2 指标覆盖与工具链限制（不是漏跑）

官方 `track1/README.md` 的成绩表列 tcpCER，正文另提及 cpCER 与 `--score-der`。核对发布版代码后确认：

| 指标 | 官方文档 | 发布版代码实现 | 本次处理 |
| --- | --- | --- | --- |
| tcpCER | 成绩表主指标 | `utils/score.py` 输出 `tcpcer_pct` | 已完整复现 |
| cpCER | 成绩表并列列出 | `utils/score.py` 无 cpCER 计算分支 | 未实现，属工具链限制 |
| DER | 说明可 `--score-der true` | `robohead_evaluate_v1.sh` 与 `score.py` 均无该参数解析 | 未实现，属工具链限制 |

因此本次仅交付 tcpCER 口径的对照，cpCER / DER 需仓库补实现后才能给出，不能视为复现遗漏。

### 6.3 第三轮独立复跑（track1-OLedDZ4Z-r3，可复核性最强的一组）

为把"复现稳定"从"分数相同"提升到"文件相同"，用全新运行目录再跑一轮完整 val。脚本 `workspaces/zhuyongqi/bin/run_val_r3.sh`：复用同一 DATA（`sessions.csv` 与 `reference.seglst.json` 从上一目录复制并 sha256 双向校验，均一致），输出到独立目录 `workdir/runs/track1-OLedDZ4Z-r3`，不覆盖前两轮任何产物。

运行：2026-12-14 11:42:16 → 14:05:13，合计 2 h 22 min 57 s（8577 s）。

| 块 | 阶段 | 起止 | 耗时 | 与第二轮对比 |
| --- | --- | --- | ---: | --- |
| 1 | val 前端 stage 2–3 | 11:42:16 → 12:27:16 | 2700 s（45.0 min） | 第二轮 2724 s |
| 2 | B001 识别 + 评分 | 12:27:16 → 13:20:55 | 3219 s（53.7 min） | 第二轮 3022 s |
| 3 | B002 识别 + 评分 | 13:20:55 → 14:05:13 | 2658 s（44.3 min） | 第二轮 2772 s |

一致性（与 `track1-OLedDZ4Z` 逐文件 sha256 比对，四个文件全部相同）：

| 文件 | sha256 | 与第二轮 |
| --- | --- | --- |
| B001/val/hypothesis.seglst.json | `b73fc6bba1f0d4ca6a9ce169c4cfc4b1ecb5c73b243263e7aac95d9384d6f36b` | 相同 |
| B001/val/scores.json | `5946719c57acf9f83f023b10e80ed423bc5241298bf6156a2baf8d5708555455` | 相同 |
| B002/val/hypothesis.seglst.json | `43aed6d5feb5269e1f704dd4cdcad20e52586ec1fa3874f1ce4356e67f27971a` | 相同 |
| B002/val/scores.json | `21046b078eae2d69dee8dde7e157a156ded4a0ec353eff67d75194ad90c67001` | 相同 |

即：不止分数相同，**识别输出文件逐字节相同**，评分文件亦逐字节相同。tcpCER 50.175815% / 47.896440%；两份预测各 6970 段、28/28 会话、空文本 0、非法时间戳 0。

结论：在固定 DATA、固定精度（FP32 分段 / FP16 识别）、固定卡型的条件下，该基线在本机是**确定性可复现**的（三轮、两目录，输出位级一致）。

## 7. 耗时与显存

| 阶段 | 耗时（val 28 会话，5.044 h 音频） | RTF |
| --- | --- | --- |
| 前端（stage 2–3：WPE + ODAS + Nemotron 分段 + GSS） | 46 min | ≈0.15 |
| B001 识别 + 评分（6970 窗口） | 54 min | ≈0.18 |
| B002 识别 + 评分 | 45 min | ≈0.15 |
| 单会话 smoke（S031，707 s） | 前端 2 min 28 s + 识别评分 2 min 09 s | — |

显存：本任务在 GPU0 上峰值约 5–8 GB（同卡另有他人 22.6 GB 常驻，整卡采样峰值 27604 MiB）。共享卡是当前主要风险，显存吃紧时 `--gpu-id` 需切换到空闲卡。

第三轮（`-r3`，300 s 采样 30 点，同卡他人基线 22668 MiB）：

| 阶段 | 整卡峰值 | 估算本进程峰值 |
| --- | ---: | ---: |
| 前端 stage 2–3 | 30314 MiB | 7646 MiB |
| B001 识别评分 | 27632 MiB | 4964 MiB |
| B002 识别评分 | 27884 MiB | 5216 MiB |

另有 60 s 细采样（`logs/mem60.log`，覆盖前端后段与两块识别），本进程估算峰值 8084 MiB，出现在前端 GSS 段，与上一轮 7626 MiB 同量级。跑完 GPU0 回落到 22668 MiB（仅他人进程），无残留。

## 7.1 独立 dev 分区（流程已就绪，成绩待官方数据包）

组委会 dev 包截至 2026-12-12 未到服务器（`shared/datasets/` 只有 train 相关，`workspaces/zhuyongqi/data/RoboHEARD/` 只有 `train`）。为让 dev 段一到就能一键出结果，已写好 `workspaces/zhuyongqi/bin/run_dev.sh`，自动识别三种数据形态：

| 形态 | 目录特征 | 清单生成 | 评分阶段 |
| --- | --- | --- | --- |
| A | `Audio_AEC/` + `DOC_AEC/` | `utils/prepare_data.py --split-dir --output-dir` | stage 7 |
| B | 仅 `Audio_AEC/` | `utils/prepare_manifest.py`（需 16 kHz PCM16、单文件 6 声道或 6 个同步单声道） | stage 6（成绩登记“待评分”） |
| C | 已有 `sessions.csv`（可含 `reference.seglst.json`） | 直接使用 | 有参考则 7，否则 6 |

调用方式（数据到齐后仅这一行）：

```bash
run_dev.sh /path/to/dev包或dev目录 [运行目录]
```

流程内部分块执行 stage 2–3 → stage 6（B001、B002），每块独立日志，末尾自动汇总片段数、覆盖会话数、空片段数与 tcpCER。

**已用形态 B 做过端到端演练**（模拟 dev 分区 `workspaces/zhuyongqi/data/devsim/`，取 train 的 S031、S032 两个会话仅保留音频，无参考标注），运行编号 `track1-devsim`：

| 块 | 耗时 | 结果 |
| --- | --- | --- |
| 清单（prepare_manifest + 路径绝对化） | < 1 s | 2 会话，707.12 s / 669.01 s |
| 前端 stage 2–3 | 4 min 00 s（14:42:36→14:46:36） | segments.json 472 窗口（S031 229 / S032 243） |
| B001 stage 6 | 4 min 08 s（→14:50:44） | 472 片段、2/2 会话、空文本 0、非法时间戳 0、4772 字符 |
| B002 stage 6 | 3 min 24 s（→14:54:08） | 472 片段、2/2 会话、空文本 0、非法时间戳 0、4092 字符 |

合计 11 min 32 s，产物 485 MB。时间戳范围 0.06→701.54 s，与音频时长一致。

演练中发现并已修掉的问题：`prepare_manifest.py` 写出的 `audio_filepath` 是相对 `--data-root` 的路径，而前端按 `data_dir` 解析，直接跑会报 `LibsndfileError: Error opening .../data/dev/Audio_AEC/xxx.wav`；`run_dev.sh` 中增加了一步把 `audio_filepath` / `audio_channels` 全部转绝对路径。

重复文字抽检（手册要求的一项）：

- B001 最高频文本 `小亮，小亮。` ×18、`嗯。` ×15、`啊。` ×9
- B002 最高频文本 `小量小量` ×23、`哦` ×14、`对` ×14

两者都把同一呼语反复识别成同形文本，属 ASR 在低信噪比片段上的常见退路（非重复解码循环，片段数与时间戳均正常、无重叠）。

## 8. 产物位置

三个运行目录互相独立，任选其一即可复核（三者结果位级相同）：

| 运行目录 | 时间 | 用途 |
| --- | --- | --- |
| `track1-oseYHpwm` | 2026-12-11 | 首轮全量（smoke + val + rescore） |
| `track1-OLedDZ4Z` | 2026-12-12 / 12-14 | 主用目录（smoke + val + rescore，带细采样） |
| `track1-OLedDZ4Z-r3` | 2026-12-14 | 第三轮独立复跑（val + rescore，位级一致证据） |

以 `track1-OLedDZ4Z-r3` 为例：

- `data/val/`：会话清单与参考标注（与上一目录 sha256 一致）
- `frontend/val/pred.rttm`、`frontend/val/segments.json`
- `B001/val/`、`B002/val/`：`hypothesis.seglst.json`、`scores.json`
- `rescore/{B001,B002}/val/scores.json`：用保存预测重算的分数
- `logs/`：`r3_all.out`（总输出）、`r3-val-{frontend,B001,B002}.log`（分块日志）、`blocks.txt`（每块耗时）、`snapshots.log`（300 s 显存采样）、`mem60.log`（60 s 细采样）、`rescore-*.log`

## 9. 已知问题与待办

1. 独立 dev 分区数据包尚未拿到，dev 两行成绩待补。`bin/run_dev.sh` 已就绪并用“仅音频”模拟分区验证通过（见 7.1）；拿到官方包后执行一行即可出成绩（仅有音频时止于 stage 6，登记“待评分”）。
2. 服务器到 huggingface.co 不通，权重经 `hf-mirror.com` 下载；网络抖动时需重试。
3. GPU 与他人共享，长时间运行需关注他人任务对显存的抢占。
4. 数据解压后中间 ZIP（289 GB）仍在 `workspaces/zhuyongqi/`，确认无需重解压后可删除。