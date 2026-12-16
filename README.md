# Vokonote — 离线同声传译 v1.4.1

基于 **Werfs UI 框架 + ONNX Runtime C++** 的离线英→中同声传译软件。

- 客户机**无需安装 Python / torch / transformers**，不联网
- 语音识别：**Moonshine streaming-medium ONNX**（int8 量化，仅支持英文）
- 切句：**Silero VAD ONNX**
- 翻译：**Opus-MT**（`opus-mt-en-zh` ONNX）
- 音频来源：**麦克风 / 系统声音（WASAPI Loopback）/ 两者混合**
- UI：WAML 声明式界面 + C++20 MVVM，自绘、高 DPI
- 源码：https://gitee.com/masonwu21/Vokonote.git （`models/`、`build/` 与日志不入库，模型按下方方式获取）

---

## 架构

![Vokonote 架构图](assets/architecture.svg)

> 音频采集 → VAD 切句 → Moonshine 识别 → Opus-MT 翻译 → ViewModel → WAML 界面，运行时零 Python、零网络。

---

## 1. 获取模型

### 方式 A：网盘（推荐，开箱即用）

通过网盘分享的 `models` 文件夹下载后，把整个目录放到项目根目录，覆盖现有的 `models/`：

```
通过网盘分享的文件：models
链接: https://pan.baidu.com/s/1BO5H6Tw2mvLp2qKWTK0Lug?pwd=cp26 提取码: cp26
```

把models目录放在Vokonote.exe同级即可

解压后应看到：

```
models/
  MoonshineStreamingMedium/
    encoder_model_quantized.onnx
    decoder_model_merged_quantized.onnx
  silero-vad-onnx/
    silero_vad.onnx
  opus-mt-en-zh-onnx/
    onnx/encoder_model.onnx
    onnx/decoder_model_merged.onnx
    source_vocab.tsv
    target_vocab.tsv
  test_output.wav          # 仅用于“测试音频”按钮
```

### 方式 B：从魔搭社区下载并生成词表

需要 Python 3.8+ 和 `modelscope`、`huggingface_hub`、`sentencepiece`：

```powershell
python -m pip install modelscope huggingface_hub sentencepiece
python tools/fetch_models.py      # 下载 Moonshine / VAD / Opus-MT 到 models/，并生成 Moonshine 词表
python tools/make_vocab.py        # 生成 source_vocab.tsv / target_vocab.tsv（翻译模型）
```

> `tools/fetch_models.py` 是**唯一**的模型下载脚本，默认通过 `hf-mirror.com` 获取 Moonshine，同时自动生成 `resources/moonshine_vocab.tsv`；`tools/make_vocab.py` 只在方式 B 需要，用于把翻译模型的 SentencePiece 词表展平成 C++ 直接读取的 TSV。

模型来源：

| 用途 | 仓库 |
|---|---|
| 语音识别 | `Immortalizer/moonshine-streaming-medium-onnx`（Hugging Face 镜像） |
| VAD | `manyeyes/silero-vad-onnx`（魔搭社区） |
| 翻译 | `Xenova/opus-mt-en-zh`（魔搭社区） |

---

## 2. 构建

需要 Visual Studio 2022（C++ 工作负载）、CMake 3.25+。ONNX Runtime C++ 头文件/库/DLL 已放在 `deps/onnxruntime/`，无需额外安装。

也可以直接用一键脚本（自动检查前置条件，支持 `-Clean` / `-SelfTest` / `-Run` / `-Config Debug`）：

```powershell
.\build.ps1                  # 配置 + 构建 Release
.\build.ps1 -Clean -SelfTest # 完整重建并运行自检
```

等价的手动命令：

```powershell
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release
```

### 用 vcpkg 静态链接 ONNX Runtime（可选）

需要本机 vcpkg 包含 `onnxruntime` port（旧版 vcpkg 只有 `onnxruntime-gpu`，需先更新）且能联网下载源码：

```powershell
vcpkg install onnxruntime:x64-windows-static
.\build.ps1 -Clean -UseVcpkgOrt -SelfTest
```

这会用 `x64-windows-static` 工具链设置 `-DUSE_VCPKG_ORT=ON`，从 vcpkg 取静态 ORT，产物不再带 `onnxruntime.dll`，exe 也不再依赖 VC++ 运行库。未安装该 port 时保持默认的 `deps/onnxruntime` 动态库方案，构建不受影响。

### 获取 Moonshine 识别模型

默认识别后端是 **Moonshine streaming-medium（245M int8，英文）**，模型放到
`models/MoonshineStreamingMedium/`：

- `encoder_model_quantized.onnx`（约 135 MB）
- `decoder_model_merged_quantized.onnx`（约 228 MB）
- 来源：`https://hf-mirror.com/Immortalizer/moonshine-streaming-medium-onnx`

解码词表 `resources/moonshine_vocab.tsv` 已随源码提供；如需重新生成：

```powershell
python tools/make_moonshine_vocab.py models/MoonshineStreamingMedium/tokenizer.json resources/moonshine_vocab.tsv
```

引擎固定使用 Moonshine：输入为 16 kHz mono float32，按 80 样本对齐，解码使用合并后的
`use_cache_branch` 单图 decoder。

产物在 `release/`：

```
Vokonote.exe               # WAML 已作为 WAML_DOC 资源内嵌，无需附带 .waml
VokonoteDiag.exe           # 启动失败诊断工具（静态 CRT，不依赖 VC++ 运行库）
diag.ps1                   # 零依赖兜底诊断脚本（PowerShell）
onnxruntime.dll
moonshine_vocab.tsv
models/                    # Moonshine 2 个文件 + VAD / 翻译模型 + test_output.wav
```

WAML 在 `resources/Vokonote.waml`，编译时由 `app.rc` 嵌入 exe；开发机上可用 `WUI_WAML_DIR` 指向松散文件来调试界面。本项目只用 CPU EP，不需要 `onnxruntime_providers_shared.dll`（仅在多执行provider共享代码时才会用到），因此不再分发。

所有目标均使用静态 CRT（`/MT`）；`VokonoteDiag.exe` 只依赖 `KERNEL32.DLL`。默认动态版仍带 `onnxruntime.dll`（该 DLL 依赖 VC++ 运行库），静态版（`.\build.ps1 -Clean -UseVcpkgOrt`）则把 CRT 和 ONNX Runtime 全部静态链接进 `Vokonote.exe`：产物无 `onnxruntime.dll`，也不依赖 `vcruntime140.dll` / `msvcp140.dll`（已用 `dumpbin /DEPENDENTS` 验证）。

CMake 只复制运行时需要的文件；`source.spm` / `vocab.json` / `tokenizer.json` 等构建期输入保留在开发机的 `models/` 里，不随程序分发。以前用于验证的 `test_en.wav`、`test_zh.wav`、`test_ja.wav` 已清理。

---

## 3. 运行与部署

开发机：

```powershell
cd release
.\Vokonote.exe
.\Vokonote.exe --selftest     # 无窗口自检：编译 WAML、同步加载模型、画一帧
```

**客户机部署**：复制整个 `release/` 目录，双击 `Vokonote.exe`。无需 Python、pip、网络或环境变量。

### 界面说明

- 顶部一行按钮：
  - **开始监听**（荧光绿）与**停止**（偏红）互斥：一个可用时另一个禁用
  - 清空 / 测试音频 / 导出：普通灰白控件
  - 自动翻译：勾选框颜色可通过 WAML 的 `CheckColor` 设置（本项目为深灰）
- 音频来源下拉框：麦克风 / 系统声音 / 两者混合（切换时自动重建采集流）
- 字幕区：结构化字幕列表，英文原文与中文译文分行显示；保留最近 1000 条，滚轮可查看历史，只有停在列表底部时才自动跟随最新（`AutoScroll="ToEnd"`）
- 实时预览：底部状态条右侧以深绿色显示最近 4 行英文初稿和 2 行中文译文，约 1 秒刷新一次；出现新标点断句或新增约 100 字符时刷新翻译，最终长窗口结果出来后自动清除并落入字幕列表
- 底部状态区：左侧为检测电平（电平条 + `输入电平 xx%`）及断词数 / 检测状态 / 端到端延迟，右侧为宽区域实时预览
- **导出**：把字幕与英文原文写入 exe 同目录的 `字幕导出_yyyyMMdd_HHmmss.txt`
- **测试音频**：用 `models/test_output.wav`（由 `output.aac` 转成 16 kHz WAV）走完整 VAD→ASR→翻译→UI 链路，无需麦克风即可验证

### 行为约定

- 英文句子 → 显示英文原文 + 中文译文
- 中文句子 → 只显示一行中文，不重复“翻译”
- 日文 / 韩文 / 粤语等误识别片段 → 直接丢弃，不上屏
- 实时预览会随标点断句刷新中文译文；它与最终字幕可能不同，最终以长窗口结果为准

---

## 4. 开发机自检工具

```powershell
.\release\PipelineTest.exe models models\test_output.wav                 # VAD + ASR + 翻译
.\release\PipelineTest.exe --engine-file models\test_output.wav          # 完整 Engine 回调链路（含实时预览）
.\release\PipelineTest.exe --audio-test micro / system / both            # 三种音频来源
```

`vokonote.log` 写在 exe 同目录，记录模型加载、VAD 切句和跳过的片段。

---

## 5. 常见问题

| 现象 | 处理 |
|---|---|
| 状态显示“模型加载失败” | 检查 `models/` 三个目录是否完整；查看 `vokonote.log`（exe 目录不可写时在 `%TEMP%`） |
| 启动后窗口先出现、模型稍后就绪 | 正常：模型在后台线程加载（窗口约 0.2 s 出现，模型约 3 s 就绪） |
| `--selftest` 需要几秒 | 正常：自检同步加载模型后退出 |
| “系统声音”启动失败 | 该设备不支持 WASAPI Loopback；改用麦克风或两者混合 |
| 翻译为空 | 确认 `source_vocab.tsv` / `target_vocab.tsv` 存在（方式 B 需运行 `make_vocab.py`） |
| 字幕没有滚到最新 | 先滚轮回到列表底部；若仍不跟随，检查 WAML 的 `CaptionScroll` / `CaptionScrollMax` 绑定 |
| 预览文字和最终字幕不一样 | 正常：预览是短窗口初稿，中文按标点断句刷新；最终字幕取长窗口结果并翻译，预览会在最终字幕出现时清除 |

### 启动报 0xc0000142（应用程序无法正常启动）

该错误发生在 DLL 加载/初始化阶段，早于主程序 `wWinMain`，因此 `vokonote.log` 可能根本没有内容。请让客户在 exe 同目录运行诊断工具：

```powershell
.\VokonoteDiag.exe --selftest
```

它会生成 `vokonote_diag.log`（exe 目录不可写时改写到 `%TEMP%`），记录：

- 系统版本 / 架构、exe 目录、工作目录、命令行、已加载模块
- `Vokonote.exe`、`onnxruntime.dll`、模型文件是否齐全
- `vcruntime140.dll`、`vcruntime140_1.dll`、`msvcp140.dll`、`ucrtbase.dll`、`onnxruntime.dll` 的加载结果和错误码
- `Vokonote.exe` 的退出码（0xc0000142 会附带原因提示）

把该日志发回即可定位。常见原因是目标机器缺少 **VC++ 2015–2022 x64 运行库**，或目录中混入了不兼容/残留的 DLL。

如果 `VokonoteDiag.exe` 本身也报 0xc0000142（说明系统缺少 VC++ 运行库），请改用同目录的零依赖 PowerShell 脚本：

```powershell
powershell -ExecutionPolicy Bypass -File .\diag.ps1 --selftest
```

它写出 `vokonote_diag_ps.log`，内容同样包含系统信息、文件检查、系统 VC++ 运行库是否存在以及目标进程退出码。脚本自身不需要 VC++ 运行库（只需系统自带 PowerShell）。

---

## 6. Werfs 框架改动

本项目使用了 `D:\Cplusplus\Werfs`，并在框架里做了五处通用修复/增强：

1. `Grid::Arrange`：star 行列在父容器给的空间小于测量值时也能收缩，避免多行 TextBox 顶掉底部状态栏
2. `TextBox::OnPaint`：`AutoScroll=ToEnd` 时文字与滚动条滑块使用同一 `scrollOffset_`，保持同步
3. `CheckBox`：新增 `CheckColor` 属性，可单独设置勾选框颜色（默认仍为主题 Accent）
4. `ListBox`：新增 `AutoScroll="None|ToEnd"`，默认从第一行显示；Vokonote 字幕列表显式设为 `ToEnd`，只在用户停在底部时跟随最新
5. `ProgressRing`：改为平滑绘制，部分环用 180 段短弦，满环用两个抗锯齿椭圆；Werfs 自测断言同步更新

---

## 7. 许可

- Werfs UI 框架：MIT
- ONNX Runtime：MIT
- Moonshine / Silero VAD / Opus-MT：各自模型许可，见对应模型仓库
- kaldi-native-fbank：Apache-2.0（仅作特征对齐参考，未链接）

**版本：v1.4.1**

### v1.4.1 更新

- 修复长音频字幕尾部截断：Moonshine 解码 token 上限由 128 提高到 512，44 秒单句不再在句中被砍断（1b71 样本 WER 19.1% → 1.3%）
- 应用图标更新为多分辨率版本（16–256 px）
- 翻译长句按标点与词数分块，修正重复短语导致的尾句丢失

### v1.4.0 更新

- VAD 改用迟滞阈值与更长上下文，长窗口识别准确率接近整段送模，减少句中硬切
- 增加短窗口实时预览：约 1 秒出英文初稿，最多 4 行英文 + 2 行中文；按标点断句刷新翻译，最终长窗口结果再进入字幕
- 状态条重排：左侧检测电平 / 断词数 / 检测状态 / 端到端延迟，右侧宽区域显示深绿色实时预览；底部卡片增高以容纳 4 行预览
- 标题栏简化为 `Vokonote — 离线同声传译`，界面模型展示名统一为 **Opus-MT**
- 修复单句识别失败时“开始监听”按钮被误恢复的问题，会话阶段现在由状态显式携带

### v1.3.0 更新

- 语音识别固定为 **Moonshine streaming-medium**，移除 SenseVoice 模型与后端代码
- 移除 `releaseMoon` 双目录构建，`release/` 即为 Moonshine 版本
- 字幕列表虚拟化滚动修复：满屏新增不再白屏，右侧新增滚动条，末行完整显示
- 音频来源按钮改为互斥或全不选；未选择时停止采集

### v1.2.0 更新

- 界面按 WPF / TauriCPP 设计稿重构：深蓝 Hero + 荧光绿强调色、圆角卡片、平滑进度环、分段来源选择、结构化字幕列表
- 深色/浅色面板按 1:1 比例分块；字幕列表可滚动
- 支持两种构建：默认动态 DLL 版（快速迭代）与 `-UseVcpkgOrt` 静态版（CRT + ONNX Runtime 全部静态链接，单 exe 交付）
- 新增启动诊断：`VokonoteDiag.exe` / `diag.ps1`，启动失败（如 0xc0000142）时可生成系统/DLL/退出码日志
- 绑定错误写入 `vokonote.log`，便于反馈界面问题

---

## 支持项目

如果 Vokonote 对你有帮助，欢迎 star 或打赏支持后续更新：

![赞赏码](assets/Donate.jpg)
