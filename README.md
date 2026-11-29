# Qwen3.8-27B-Flash-MTP

27B 三值模型（Bonsai 2.5 底座），MTP 草稿头在同一个 gguf 里。5.80 GB，**8 GB 显卡整模型驻留**。

引擎是 `PrismML-Eng/llama.cpp` 的 fork，官方 llama.cpp 跑不了这个模型
（`PTQ1_0` 张量类型和 MTP 草稿上下文只在这里）。

> English: `README.en.md`

## 下载

| 从哪 | 拿什么 |
|---|---|
| [Hugging Face](https://huggingface.co/SuperLogic/Qwen3.8-27B-Flash-MTP-V2-GGUF) | 权重：`Qwen3.8-27B-Flash-MTP-V2.gguf`、`mmproj-Qwen3.8-27B-Q8_0.gguf` |
| [Releases](https://github.com/zgsndzq/qwen38-27b-flash-mtp/releases) | `qwen38-27b-flash-mtp-win64-<commit>.zip`：二进制 + CUDA 运行时 |
| [源码仓](https://github.com/zgsndzq/llama.cpp-qwen38-flash) | 引擎源码，自己编才要 |

## 跑起来

1. 解压 zip
2. 两个 gguf 放进 `weights\`
3. 双击 `llmserver.bat`

看到这行就成了：

```
listening on http://127.0.0.1:18080
```

然后浏览器开 `http://127.0.0.1:18080`，或者用 `llmchat\llmchat.bat`。

前提：NVIDIA 驱动、8 GB 显存。**`config\features.ini` 别删**——24k 短名单、tiered KV、概率起草都在里面，删了就退化成上游。

## 配置

`llmserver.bat` 读 `config\llmserver.json`，常用就这几项：

```json
"model": "Qwen3.8-27B-Flash-MTP-V2.gguf",
"port": 18080,
"ctx": 131072
```

换权重改 `model`，文件名要和 `weights\` 里的一致。

**跑旧的 Bonsai 2 模型**：把 `llmserver.bat` 里的 `CONFIG` 改成 `config\server.v1.json`。

## 自己编译

```bat
code\_build_inc.bat
```

产物在 `build\src\bin`。首次全量 10–15 分钟；`GGML_CUDA_FA_SLIM` 默认开，只编本机用到的 5 种 FA 组合。编译前先 `taskkill /F /IM llama-server.exe`，否则 dll 被锁。

## 出处

Qwen3.8-27B → PrismML Ternary Bonsai 2.5 → 本仓（只重写头部元数据，未改张量）。
Apache 2.0，引擎 MIT。**署名**：Created using Bonsai by Prism ML.
