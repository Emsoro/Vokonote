# Vokonote — 离线同声传译软件实施方案 v2（纯 C++ 运行时）

## 1. 目标与约束

| 项 | 内容 |
|---|---|
| 功能 | 实时采集音频 → VAD 切句 → SenseVoice 英文识别 → opus-mt-en-zh 翻译 → 中文上屏 |
| 音频来源 | **麦克风 / 系统声音 / 两者混合**（WASAPI，运行时可切换） |
| 运行时 | **纯 C++ 原生 exe**：客户机无需安装 Python / torch / transformers |
| 离线 | 运行时零网络；模型文件随程序分发，全部从**魔搭社区（ModelScope）**获取 |
| 平台 | Windows 10/11 x64；UI 使用 Werfs（WAML + C++20 MVVM，自绘） |
| 延迟目标 | VAD 尾点 240–300 ms；短句端到端 1.5–3 s（CPU，模型预热后） |

## 2. 总体架构

```
WASAPI 采集线程
  ├─ 麦克风：默认输入端点
  ├─ 系统声音：默认渲染端点 Loopback（内录扬声器输出）
  └─ 两者混合：两路 float 混音
        │  统一重采样到 16 kHz / mono
        ▼
环形缓冲 → Silero VAD ONNX（512 样本滑窗，增量 state）
        │  检测起点/尾点，吐出完整语句（前后 padding）
        ▼
有界任务队列（积压时丢弃最旧语句，保证实时性）
        ▼
推理线程（ONNX Runtime C++）
  ├─ SenseVoice ONNX：mel 特征 + CMVN + LFR → CTC 贪心解码 → 英文文本 + 语言标签
  └─ opus-mt ONNX：SentencePiece 编码 → encoder → decoder（past KV）→ 中文
        ▼
C++ ViewModel（Werfs ObservableProperty / ICommand）
        ▼
WAML 页面：原文 / 译文双栏 + 来源选择 + 状态栏
```

**为什么纯 C++ 可行**

- 三个模型都有 ONNX 版本且都在魔搭社区可下载；ONNX Runtime 提供官方 C/C++ API 与 Windows 二进制包。
- 音频采集用 WASAPI（Windows 原生），loopback 是系统内录的标准方式，无需虚拟声卡。
- 剩余两块 glue 都用 C++ 实现：Kaldi 风格 mel fbank（DC 去除 + 0.97 预加重 + Hamming + 自实现 radix-2 FFT）+ CMVN/LFR；SentencePiece BPE 用开发机生成的 TSV 词表在 C++ 中直接做最长前缀切分与分数合并，不链接 SentencePiece 库。
- Werfs 的 ViewModel 本来就是 C++（`ObservableProperty`、`ICommand`），不再需要 Python 桥。

## 3. 模型（全部来自魔搭社区）

| 用途 | ModelScope 仓库 | 本地目录 | 备注 |
|---|---|---|---|
| 语音识别 | `iic/SenseVoiceSmall-onnx` | `models/SenseVoiceSmall-onnx/` | `model_quant.onnx`（241 MB）+ `tokens.json` + `am.mvn` + `config.yaml` |
| VAD 切句 | `manyeyes/silero-vad-onnx` | `models/silero-vad-onnx/` | `silero_vad.onnx`（1.8 MB），16 kHz，512 样本窗口 |
| 英→中翻译 | `Xenova/opus-mt-en-zh` | `models/opus-mt-en-zh-onnx/` | `encoder_model.onnx` + `decoder_model_merged.onnx` + `source.spm` / `target.spm` / `vocab.json`；可换 int8 变体减小体积 |

下载脚本：`tools/fetch_models.py`（仅开发机执行一次）。客户机只拿到 `models/` 目录，不接触脚本与 Python。

## 4. 关键实现细节

### 4.1 WASAPI 音频来源
- `IMMDeviceEnumerator` → `GetDefaultAudioEndpoint(eRender/eCapture)`。
- Loopback：`IMMDevice::Activate<IAudioClient>` 渲染设备 + `AUDCLNT_STREAMFLAGS_LOOPBACK`。
- 双源：两路 `IAudioCaptureClient` 读取，按帧对齐混音（各自乘 0.5 防削波）。
- WASAPI 共享模式必须用设备混音格式打开（`GetMixFormat`），因此 C++ 侧解码 PCM16/24/32 或 float32、多声道取平均、再用滑动平均抗混叠 + 线性插值重采样到 16 kHz mono float32；三种来源共用这条转换链。
- UI 用 `ComboBox Items="麦克风;系统声音;两者混合"` + `SelectedIndex`（TwoWay）切换；切换时重建采集流。

### 4.2 Silero VAD
- ONNX 输入：`input[1,512]`、`sr=16000`（标量）、`h[2,1,64]`、`c[2,1,64]`；输出 `output`、`hn`、`cn`。每次切句后重置 `h/c`。
- 阈值 0.5；尾点静音 `silence_ms=280`；最短语音 120 ms；最长 8 s 强制切；前补 100 ms / 后补 60 ms。
- 每次尾点后重置 state。

### 4.3 SenseVoice
- C++ 侧计算 80 维 mel fbank（25 ms 窗 / 10 ms 步长）+ `am.mvn` CMVN + LFR(7,6)。
- ONNX 输出送 CTC 贪心解码，按 `tokens.json` 映射；去 `<|...|>` 富文本标签，取语言标签与正文。
- 非英语（如中文）句子跳过翻译直接上屏。
- 模型在窗口创建前同步加载（约 3 s），状态栏显示“模型就绪”后才可开始监听。

### 4.4 翻译
- C++ BPE 编码器（开发机 `make_vocab.py` 把 `source.spm`/`target.spm` 的分数与 `vocab.json` 的 id 合并成 TSV）。
- opus-mt encoder 跑一次；decoder 以 past KV 逐步贪心解码：首步 `decoder_start_token_id=65000`、`use_cache_branch=false`，之后 `use_cache_branch=true` 并交替双缓冲传递 decoder past。`use_cache_branch=true` 时 present encoder K/V 为空，故复用首步结果。
- 终止符 `</s>=0`；长度限制 `max_length=128`；跳过空文本。

### 4.5 线程模型（C++ 原生，无 GIL 问题）
- 采集线程、VAD 线程、推理线程各自独立；结果进入 ViewModel 的线程安全队列，由宿主的 `onFrame` 钩子在 UI 线程 drain 并写入 `ObservableProperty`（不直接跨线程改属性）。
- 有界队列满时丢最旧语句并增加 dropped 计数。

## 5. UI 设计（C++ ViewModel + WAML）

```
┌───────────────────────────────────────────────┐
│ 离线同声传译        [● 就绪 / 监听中]          │
├───────────────────────────────────────────────┤
│ 音频来源 [麦克风 ▾]  [开始] [停止] [清空]      │
│ [x] 自动翻译                                  │
├──────────────────────┬────────────────────────┤
│ 原文 English         │ 译文 中文              │
│ (TextBlock Wrap +    │ (TextBlock Wrap +      │
│  ScrollViewer)       │  ScrollViewer)         │
├──────────────────────┴────────────────────────┤
│ 状态：模型加载… | 延迟 xxx ms | 丢句 n         │
└───────────────────────────────────────────────┘
```

WAML 只用框架已有控件与属性：`Page`、`Grid`、`StackPanel`、`Border`、`TextBlock(TextWrapping="Wrap")`、`ScrollViewer`、`ComboBox(Items/SelectedIndex)`、`Button`、`CheckBox`、`ProgressBar`、`TextBox`。ViewModel 由 C++ 实现，绑定为 OneWay/TwoWay。

## 6. 交付物与构建

```
Vokonote/
  PLAN.md
  README.md
  CMakeLists.txt            # 编译 Werfs 框架 + 本程序（全 C++）
  src/                      # ViewModel、WASAPI、VAD、ASR、翻译、UI 入口
  resources/                # app.rc / manifest / icon / Vokonote.waml
  models/                   # 三个模型的本地文件（随程序分发）
  tools/fetch_models.py     # 开发机下载脚本（魔搭社区）
  build/                    # 输出：Vokonote.exe + ORT DLL + models/
```

客户机部署：复制整个输出目录即可，双击 exe 运行；无 Python、无 pip、无网络。

## 7. 实施步骤

1. ✅ 方案确定：纯 C++ 运行时 + 魔搭模型 + 三种音频来源。
2. ✅ `tools/fetch_models.py` 下载模型；检查 ONNX 输入输出签名。
3. ✅ CMake 工程：Werfs 框架 + ONNX Runtime C++（无第三方 tokenizer 库）。
4. ✅ `audio_source.*`（WASAPI 三种来源）、`vad.*`、`sensevoice.*`、`translator.*`、`engine.*`、C++ fbank/BPE。
5. ✅ `VokonoteVm.*` + `Vokonote.waml`（C++ MVVM，音频来源用 ComboBox）。
6. ✅ 自检：`Vokonote.exe --selftest` 通过（WAML 零绑定错误、模型全部加载）；`PipelineTest.exe` 跑通 VAD→ASR→翻译，结果与 Python 参考一致。
7. ✅ `README.md` 写明构建、部署、排查；麦克风/系统内录需在有音频设备的实机上体验。

## 8. 风险与对策

| 风险 | 对策 |
|---|---|
| SenseVoice ONNX 需要自行算 mel 特征 | C++ 实现 Kaldi 风格 fbank（预加重/去直流/FFT/mel/CMVN/LFR）；已与 Python funasr 特征对齐，识别文本一致 |
| opus-mt tokenizer 依赖 SentencePiece | 开发机展平为 TSV，C++ 实现最长前缀 + BPE 合并；编码 id 与 HF 参考一致 |
| 系统内录需 WASAPI loopback | 用官方 IAudioClient loopback；对无渲染设备的机器禁用该选项 |
| 模型体积大 | 翻译可用 int8 ONNX（约 112 MB）；SenseVoice 已用量化版（241 MB） |
| 双源混音不同步 | 统一 16 kHz 帧计数，按帧混音；记录 dropped 帧 |
| 推理慢导致积压 | 有界队列 + 贪心解码 + 限制句子长度 |

## 9. 验收标准

- 断网、未安装 Python 的机器上启动 exe，模型从本地加载成功。
- 三种音频来源均可单独选择；选“两者混合”时麦克风与系统声音同时上屏。
- 英文短句：VAD ~300 ms 切出，2–3 s 内原文与中文译文同时上屏。
- 中文语句直接上屏，不调用翻译。
- 停止 / 清空 / 来源切换稳定，无内存泄漏或崩溃。
