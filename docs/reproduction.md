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

## 7. 耗时与显存

| 阶段 | 耗时（val 28 会话，5.044 h 音频） | RTF |
| --- | --- | --- |
| 前端（stage 2–3：WPE + ODAS + Nemotron 分段 + GSS） | 46 min | ≈0.15 |
| B001 识别 + 评分（6970 窗口） | 54 min | ≈0.18 |
| B002 识别 + 评分 | 45 min | ≈0.15 |
| 单会话 smoke（S031，707 s） | 前端 2 min 28 s + 识别评分 2 min 09 s | — |

显存：本任务在 GPU0 上峰值约 5–8 GB（同卡另有他人 22.6 GB 常驻，整卡采样峰值 27604 MiB）。共享卡是当前主要风险，显存吃紧时 `--gpu-id` 需切换到空闲卡。

## 8. 产物位置

运行目录 `/data/projects/roboheard/workspaces/zhuyongqi/workdir/runs/track1-oseYHpwm/`：

- `data/{train,val,smoke}/`：会话清单与参考标注
- `frontend/{val,smoke}/pred.rttm`、`segments.json`
- `B001/val/`、`B002/val/`：`hypothesis.seglst.json`、`scores.json`
- `rescore/{B001,B002}/val/scores.json`：用保存预测重算的分数（与首次评分逐位一致）
- `logs/`：各阶段完整日志

## 9. 已知问题与待办

1. 独立 dev 分区数据包尚未拿到，dev 两行成绩待补；拿到后按同流程跑 stage 2/3/6/7（仅有音频时止于 stage 6，登记“待评分”）。
2. 服务器到 huggingface.co 不通，权重经 `hf-mirror.com` 下载；网络抖动时需重试。
3. GPU 与他人共享，长时间运行需关注他人任务对显存的抢占。
4. 数据解压后中间 ZIP（289 GB）仍在 `workspaces/zhuyongqi/`，确认无需重解压后可删除。