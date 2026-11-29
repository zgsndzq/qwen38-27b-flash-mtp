# 记忆实验（可选）

主线不启用记忆。这个目录是记忆层的入口和配置，不跑就不用管。

- `llmserver-mem.bat`：设 `LLAMA_MEMORY=1` 后启动记忆版
- `server.mem.json`：记忆版配置，`memory.paths` / `memory.encoder` 指向你自己的 `mem.gguf`

需要自备记忆库文件；没有就跑 `llmserver.bat`，和这里无关。
