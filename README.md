# ONNX Runtime OCR

使用 OpenCV 按文字行裁剪，并通过 ONNX Runtime 执行 OCR 模型；使用 Pixi 管理 Python 3.12 环境。

## 安装

```powershell
pixi install
```

## 使用

识别图片并逐行输出文字：

```powershell
pixi run ocr -- .\path\to\image.png
```

以 JSON 输出文字、置信度和文字框坐标：

```powershell
pixi run ocr -- .\path\to\image.png --json
```

保存二值化后的完整 bounds 区域（不是逐行模型输入）：

```powershell
pixi run ocr -- .\images\a.png --save-preprocessed .\preprocessed.png
```

将二值化并按笔画宽度归一化后的逐行裁剪图分别保存，文件名带行号：

```powershell
pixi run ocr -- .\images\a.png --save-crops .\crops
```

程序先在原图上定位文字区域，将 bounds 顶部下移、底部上移各 1/20 区域高度，再把区域最近邻放大 4 倍。保存预处理图时保留整个 bounds 区域；识别时才按水平像素投影逐行裁剪，并按笔画宽度归一化到 4 像素后单独送入模型。模型默认路径为 `pt/ct_rec.onnx`。已二值化为黑底白字的输入保持原尺寸。

预处理和 CTC 解码使用模型元数据：单通道白字黑底、内容边界外扩 18 像素、竖直居中补至 48 高、宽度补齐到 4 的倍数；小型原始截图按最近邻放大并二值化，行图批量推理。项目不使用 RapidOCR 的检测器。

查看参数说明：

```powershell
pixi run ocr -- --help
```

ONNX Runtime 默认使用 CPU 执行提供程序，不依赖 PyTorch 或 RapidOCR。

## HTTP API

启动本地服务（默认监听 `127.0.0.1:8000`）：

```powershell
pixi run serve
```

健康检查：

```powershell
curl.exe http://127.0.0.1:8000/health
```

上传图片进行识别：

```powershell
curl.exe -X POST http://127.0.0.1:8000/ocr -F "file=@.\path\to\image.png"
```

`POST /ocr` 返回与 CLI `--json` 相同结构的检测结果数组（文本、置信度和原图坐标）。交互式 API 文档位于 `http://127.0.0.1:8000/docs`。服务仅监听本机回环地址。

### Docker

发布版本记录在仓库根目录的 `VERSION` 文件中，Pixi 依赖配置保持稳定，更新版本号不会使 Docker 重建依赖层。

本地构建并运行：

```powershell
docker build -t rapid-ocr .
docker run --rm -p 8000:8000 --env-file .env rapid-ocr
```

`.env` 用于配置 llama.cpp 和 Nextcloud 的运行时环境变量，不要提交该文件。例如：

```dotenv
LLAMACPP_BASE_URL=https://your-llama-server/v1
LLAMACPP_MODEL=your-model
LLAMACPP_API_KEY=
NEXTCLOUD_URL=https://nextcloud.example.com
NC_AUTH_USER=your-username
NC_AUTH_PASS=your-app-password
NEXTCLOUD_TALK_TOKEN=your-conversation-token
```

容器监听 `0.0.0.0:8000`，主机端口映射后可通过 `http://127.0.0.1:8000` 访问。

导出 `pt/ct_rec.onnx` 后，容器构建需要将该模型加入镜像，或在运行时挂载到 `/app/pt/ct_rec.onnx`。

GitHub Actions 会在分支推送、`v*` 标签推送或手动触发时构建并推送到 GHCR。默认分支生成 `latest` 标签，其他构建也会生成分支、版本或提交 SHA 标签。镜像地址为 `ghcr.io/<owner>/<repository>`。工作流使用 GitHub 自动提供的 `GITHUB_TOKEN`，无需单独配置 GHCR 账号密码；如需拉取私有镜像，请在部署环境配置有权限的 GitHub Token。

### OCR 识别并翻译解析

`POST /ocr/analyze` 会将识别文本发送到通过环境变量配置的 OpenAI 兼容接口，返回原 OCR 检测结果及按句分析的译文、关键词、短语和语法结构：

```powershell
curl.exe -X POST http://127.0.0.1:8000/ocr/analyze `
  -F "file=@.\path\to\image.png" `
  -F "target_language=简体中文"
```

`LLAMACPP_BASE_URL` 和 `LLAMACPP_MODEL` 必须配置，没有内置服务地址或模型默认值。`LLAMACPP_API_KEY` 仅在服务需要鉴权时配置；请求超时默认为 300 秒，也可通过 `LLAMACPP_TIMEOUT_SECONDS` 调整。服务不可连接或返回无效分析时，接口返回 `502`，不会静默跳过分析。

所有 OCR 行会合并为同一段连续对话；服务会先整合跨行和识别断裂的片段，再根据完整逻辑句进行总体翻译，并从整段语义中选取关键词、短语和句式。句子分析按完整逻辑句返回，不会把“any”等跨行片段或任意 OCR 行单独作为一句。OCR 文本会完整保留，不会把行首词语解析为说话人标签。

### 发送分析结果到 Nextcloud Talk

只有显式调用 `POST /ocr/analyze/send` 才会向聊天发送消息；普通 `/ocr/analyze` 不会产生外部发送操作。先在启动服务的 PowerShell 会话中配置 Nextcloud 地址、账号、应用密码和聊天 token：

```powershell
$env:NEXTCLOUD_URL = "https://nextcloud.example.com"
$env:NC_AUTH_USER = "your-username"
$env:NC_AUTH_PASS = "your-app-password"
$env:NEXTCLOUD_TALK_TOKEN = "your-conversation-token"
pixi run serve
```

上传图片并发送识别、翻译和解析结果：

```powershell
curl.exe -X POST http://127.0.0.1:8000/ocr/analyze/send `
  -F "file=@.\path\to\image.png" `
  -F "target_language=简体中文"
```

成功响应包含 OCR 检测、分析结果以及 Talk 消息 ID。配置缺失时返回 `503`，发送失败时返回 `502`；请求不会自动重试，避免重复发送。
