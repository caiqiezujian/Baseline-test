# 七个流式 ASR 推理入口

每个模型目录的 `config.json` 保存本地路径和解码参数，`inference.py` 实现流式推理，`run_folder.py` 负责在一个测试集上运行该模型。每次运行生成一个 JSONL 文件，内容为原语种转写。

## 每个模型独立设置 batch_size

七个模型的 `config.json` 都有 `"batch_size": 1`。这是一次共同处理的录音数量上限，要求为正整数。默认值 1 保留逐条运行。将 [qwen3_asr/config.json](qwen3_asr/config.json) 的这一行改成 `"batch_size": 4,`，就能让 Qwen3-ASR 在同一进程中每组处理最多四条录音。其他模型的设置保持不变。

下面第一条命令使用配置文件。第二条命令临时指定 2，不写回配置。

```bash
python qwen3_asr/run_folder.py --input-dir /data/test_en --output results/qwen.jsonl
python infer_folder.py --model qwen3_asr --input-dir /data/test_en --batch-size 2 --output results/qwen-b2.jsonl
```

| 模型配置 | 每个批次如何运行 |
| --- | --- |
| [Qwen3-ASR](qwen3_asr/config.json) | 每轮把不同录音当前已收到的音频及各自的回退前缀一起传给 vLLM。音频塔分条、分窗处理，文本生成由 vLLM 合批。 |
| [Whisper Large-v3](whisper_large_v3/config.json) | 同一轮的请求一起提交给 vLLM。编码器保留单条音频的完整预算，解码器可以并行处理多条序列。 |
| [Voxtral Realtime](voxtral_realtime/config.json) | 同帧合批计算频谱、卷积、音频编码和文本解码。某条结束时移除对应缓存行。 |
| [Nemotron 3.5 ASR](nemotron_3_5_asr_streaming/config.json) | 相同形状和相同首尾状态的特征一起执行 NeMo 流式步骤，每条保留自己的编码器缓存及 RNN-T 假设。 |
| [Canary-1B-v2](canary_1b_v2/config.json) | 等长窗口在声学编码器合批。每条分别维护 AlignAtt 或 Wait-k 解码状态。 |
| [Paraformer](paraformer_zh_streaming/config.json) | 多路模式在 SANM 编码器合并等长特征和相应缓存。在线前端、CIF 预测和贪心解码按录音隔离。单路和多路均关闭前端随机扰动（`dither=0`），结束时统一处理跨块子词和数字。 |
| [Parakeet](parakeet_rnnt_multilingual/config.json) | 设置并发 gRPC 识别流的上限，每条录音占一条流。服务端是否合批由 NIM 部署决定。 |

文件按路径排序后分组。每条流只读当前推理步骤所需的音频，短录音结束后不再参与计算。当前组全部完成后再开始下一组，尾批可小于 `batch_size`。输出按文件顺序写入，字段与单路一致。批量大小不改变时间步长、语言提示或窗口长度。固定语种的模型仍需核对 `language` 是否适合测试集。

对两个 vLLM 模型，`max_num_seqs` 自动取该模型本次的 `batch_size`，每个请求只包含一条录音。`gpu_memory_utilization` 仍由 [runtime.json](runtime.json) 共用。Whisper 的 448 个解码位置与 1500 个音频编码位置分别计数，显式设置的批次 token 预算可能触发 vLLM 的 `max_num_seqs * max_model_len` 提醒。详见 [vLLM 0.11.1 批次默认值](https://github.com/vllm-project/vllm/blob/v0.11.1/vllm/engine/arg_utils.py#L2012-L2026)和[编码器预算检查](https://github.com/vllm-project/vllm/blob/v0.11.1/vllm/v1/core/encoder_cache_manager.py#L323-L340)。

同一张卡上可先用相同的小测试集对比 1、2 和 4，观察峰值显存、总耗时和逐条转写。批量大小只表示处理上限，实际并行量受音频时长、状态、显存与后端调度影响。离线吞吐和实时流延迟应分开报告。

## vLLM 生成达到长度上限时

Qwen3-ASR 和 Whisper Large-v3 共用以下规则。默认单次生成上限分别为 512 和 440 个 token。vLLM 返回 `finish_reason=length` 时，脚本只丢弃该条录音本轮生成的文本，不重试、不扩大预算。音频继续累积，其他录音照常推进。Qwen 的下一轮前缀仍由上次成功生成的内容回退得到，Whisper 只对成功的结果计算一致前缀。

窗口或录音结束时，脚本保留该窗口最后一次正常转写。整个窗口都被截断时，该窗口不追加文字。整条录音从未成功解码时，仍写一行 JSONL，转写字段为 `""`。**末轮截断可能使窗口末尾的语音缺失。** 其他错误（如 `abort`、返回条数异常或音频损坏）仍会中止运行。

文件夹推理将每次截断的警告写到标准错误流，包含录音路径、原始批内索引（从 0 开始）、累计音频秒数、当前窗口秒数、输入和生成的 token 数及配置上限。日志和 JSONL 都不保存被丢弃的文本。可用下面的命令保存日志并筛选受影响的录音。

```bash
mkdir -p results
python qwen3_asr/run_folder.py --input-dir /data/test_en --batch-size 32 \
    --output results/qwen.jsonl 2> results/qwen.log
grep 'finish_reason=length' results/qwen.log
```

## 从音频文件夹生成 JSONL

先按下文配置服务器上的本地模型或 Riva 服务。在仓库根目录运行以下命令，Qwen3-ASR 会递归读取 `/data/test_en` 下的录音，写入 `results/test_en.qwen3_asr.jsonl`。

```bash
CUDA_VISIBLE_DEVICES=0 python qwen3_asr/run_folder.py --input-dir /data/test_en
```

可用 `--output` 指定输出文件，父目录会自动创建。每个模型也可以通过仓库根目录的 [infer_folder.py](infer_folder.py) 运行，适合在服务器脚本里用变量切换模型。下面两条命令等价，任选一条即可。

```bash
python whisper_large_v3/run_folder.py --input-dir /data/test_en --output /results/test_en/whisper.jsonl
python infer_folder.py --model whisper_large_v3 --input-dir /data/test_en --output /results/test_en/whisper.jsonl
```

每条音频占一行，UTF-8 编码，只有 `audio` 和该模型的转写字段。以 Qwen3-ASR 为例，每条记录的结构如下。

```json
{"audio":"/data/test_en/session_01/001.wav","transcript_qwen3_asr":"Welcome to the meeting."}
```

| 模型脚本 | JSONL 转写字段 |
| --- | --- |
| [qwen3_asr/run_folder.py](qwen3_asr/run_folder.py) | `transcript_qwen3_asr` |
| [voxtral_realtime/run_folder.py](voxtral_realtime/run_folder.py) | `transcript_voxtral_realtime` |
| [nemotron_3_5_asr_streaming/run_folder.py](nemotron_3_5_asr_streaming/run_folder.py) | `transcript_nemotron_3_5_asr_streaming` |
| [parakeet_rnnt_multilingual/run_folder.py](parakeet_rnnt_multilingual/run_folder.py) | `transcript_parakeet_rnnt_multilingual` |
| [canary_1b_v2/run_folder.py](canary_1b_v2/run_folder.py) | `transcript_canary_1b_v2` |
| [paraformer_zh_streaming/run_folder.py](paraformer_zh_streaming/run_folder.py) | `transcript_paraformer_zh_streaming` |
| [whisper_large_v3/run_folder.py](whisper_large_v3/run_folder.py) | `transcript_whisper_large_v3` |

- 默认输出为当前工作目录下的 `results/<输入目录名>.<模型目录名>.jsonl`。若多个测试集的目录都叫 `audio`，请用 `--output` 区分它们。
- `audio` 保存录音的绝对路径。文件按路径排序，扩展名不区分大小写，非音频文件会被跳过。支持 WAV、FLAC、MP3、M4A、OGG、Opus 等，完整扩展名见 [AUDIO_EXTENSIONS](infer_folder.py)。
- 16 kHz 的单声道和双声道 PCM16 WAV 由 Python 直接读取，双声道取左右声道平均值。其他格式需要在 `PATH` 中提供 `ffmpeg`，脚本会在内存中转换为 16 kHz 单声道。每次传入最多 100 ms 的 PCM，各模型按自己的配置分块，不等待真实播放时长。
- 模型只加载一次，每条录音独立启动流。只保存 `final=True` 时的完整 `text`，保留模型返回的空字符串。进度写到标准错误流。全部成功后才替换同名输出，遇到损坏音频或推理失败会报出文件路径并退出，保留上一次的结果。

## 运行环境

[公共配置](runtime.json) 对齐 OmniCommit Fourth 的 `Flex_web` 流式推理环境。目标版本为 vLLM `0.11.1+cu129`、Transformers `4.57.1`、tokenizers `0.22.1`、PyTorch `2.9.0+cu129`。加载时接受只报告公共版本号的轮子，拒绝不一致的显式构建标记。项目不会安装或升级依赖。

统一版本用于复现实验环境。只有 Qwen3-ASR 和 Whisper 调用 vLLM。其余模型使用自己的推理接口，具体见下表。建议每个进程只加载一个模型。GPU 由服务器的 `CUDA_VISIBLE_DEVICES` 指定，配置中的 `cuda:0` 指第一个可见设备。

## 本地资产和配置

`weights_root` 默认为本目录下的 `checkpoints`。可改成服务器绝对路径，也可单独指定每份配置里的绝对 `model_path`。`model_id` 仅标识来源，不用于下载。缺少本地文件时直接报错。Parakeet 使用预先部署的本地 gRPC 服务。

| 配置 | 本地资产 | 推理方式与初始参数 |
| --- | --- | --- |
| [Qwen3-ASR](qwen3_asr/config.json) | [Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B/tree/main) 完整 HF 目录 | 单卡。每秒用已收到的音频重解码，前 2 块不加前缀，此后回退 5 个文本 token。60 秒重置音频窗口。指定语言用 `English`、`Chinese` 等，`null` 表示自动识别。 |
| [Voxtral Realtime](voxtral_realtime/config.json) | [2602 的 HF 文件](https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602/tree/main) 中的 `model.safetensors`、`config.json`、`processor_config.json`、`tekken.json` | 本地 PyTorch 实现因果卷积、编码器和解码器各自的 KV 缓存以及延迟条件。预填充后每 80 ms 生成一个 token，默认延迟 6 个 token。只读取 HF 命名的张量。 |
| [Nemotron 3.5 ASR](nemotron_3_5_asr_streaming/config.json) | [nemotron-3.5-asr-streaming-0.6b.nemo](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) | NeMo 的 cache-aware RNN-T。默认 `[56,6]`，右侧可选 0、1、3、6、13。语言可选 `en-US`、`zh-CN`、`auto` 等。 |
| [Parakeet RNNT Multilingual](parakeet_rnnt_multilingual/config.json) | [NVIDIA 1.1B 多语 NIM](https://docs.nvidia.com/nim/speech/latest/asr/deploy-asr-models/parakeet-rnnt.html) | 连接 `127.0.0.1:50051`。默认 `multi` 自动辨语，80 ms 发包。空 `riva_model` 使用该端点默认模型，端点必须已部署目标版本。临时结果会覆盖上一条临时结果。 |
| [Canary-1B-v2](canary_1b_v2/config.json) | [canary-1b-v2.nemo](https://huggingface.co/nvidia/canary-1b-v2) | [NeMo 流式 AED](https://docs.nvidia.com/nemo-framework/user-guide/latest/nemotoolkit/asr/streaming_decoding/canary_chunked_and_streaming_decoding.html)，默认 AlignAtt，也可用 `waitk`。按 80 ms 编码帧配置 960 ms 主块和 480 ms 右上下文，28.8 秒重置解码状态。 |
| [Paraformer 中文流式版](paraformer_zh_streaming/config.json) | [paraformer-zh-streaming](https://huggingface.co/funasr/paraformer-zh-streaming/tree/main) 完整目录，含配置、模型、字表和归一化文件 | FunASR 原生缓存，`[0,10,5]`，每次 600 ms。结束时刷新缓存。 |
| [Whisper Large-v3](whisper_large_v3/config.json) | [whisper-large-v3](https://huggingface.co/openai/whisper-large-v3) 完整 HF 目录 | vLLM 编解码器，转录任务，每秒重解码，使用相邻两轮一致前缀作为稳定性提示。窗口 28 秒，语言使用 `en`、`zh` 等代码。 |

两项适配需要在服务器优先核验。[Qwen 官方插件](https://github.com/QwenLM/Qwen3-ASR/blob/main/pyproject.toml) 依赖 vLLM 0.14.0。本目录通过 [进程内注册](qwen3_asr/vllm_011.py) 组合 4.57.1 的同构音频编码器和 0.11.1 的稠密 Qwen3 解码器，加载 Qwen3-ASR 自己的权重。初始化前会设置 `VLLM_ENABLE_V1_MULTIPROCESSING=0`。[Voxtral Realtime 的参考实现](https://huggingface.co/docs/transformers/v5.13.0/model_doc/voxtral_realtime) 使用更新的模型类，本目录的 [PyTorch 推理代码](voxtral_realtime/torch_model.py) 直接读取同一格式的权重。两者目前均未用目标 GPU 和正式权重验收。

其他 SDK 仅在加载相应模型时导入。接口核对版本为 `nemo_toolkit 3.0.0`、`funasr 1.4.29` 和 `nvidia-riva-client 2.29.0`。NeMo 这版流式工具含 Python 3.11 语法。Riva 2.29.0 的生成代码在导入时还会检查 `grpcio>=1.81.0` 和 `protobuf>=6.33.5`。服务器已有依赖的兼容性仍需实测。

## 进程内调用

从本目录导入，传入一个持续产出 16 kHz 单声道 NumPy 数组的迭代器。支持浮点 PCM 和 int16。迭代结束代表音频结束，读取到最后一条更新才能拿到尾音。

```python
from runtime import load

engine = load("qwen3_asr")
for update in engine.stream(audio_chunks):
    print(update.text)
```

`audio_chunks` 由调用方提供。每次调用 `stream` 都创建新的会话状态。当前 `text` 是累计假设，不能逐条拼接。`confirmed` 是后端或策略提供的前缀信息，未提供时为 `None`。Whisper 两轮一致前缀仍可能被后续解码修订。`final` 标记本次流结束，Riva 没确认的尾部仍留在临时文本中。`warning` 提供本轮截断信息，正常时为 `None`。如果音频恰好在整步结束，警告出现在最后一次解码的更新中，随后的空块只发出结束标记。

分块器无主动休眠，真实时间回放由调用方控制。各模型保留自己的内部步长，配置的右上下文和延迟 token 数不等于端到端实测延迟。Qwen、Canary 和 Whisper 的长录音采用独立固定窗口，边界可能切断词语。目前未加入跨窗口重叠、VAD、外部纠错或翻译。

## 离线测试

在本目录运行 `python -m pytest -q tests`。基础测试依赖 NumPy、packaging 和 pytest，覆盖分块、状态重置、尾音、文本修订、版本检查、批量配置覆盖、输出顺序和 JSONL 字段。缺少 PyTorch、vLLM 或 FFmpeg 时会跳过相应测试。测试使用合成音频、小型随机权重和模拟服务，不需要正式模型权重。批量运行尚需在目标 GPU 和实际服务上验收。
