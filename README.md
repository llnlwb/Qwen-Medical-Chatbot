# Medical-RAG-QA (Qwen-Medical-Chatbot)

> 基于 **Qwen3-4B** 与 **RAG** 的私有化医学问答系统：本地/离线可部署，提供 **OpenAI 兼容 API**，实现 **PDF → 向量化 → RAG 问答 → 服务发布** 的端到端流程。训练在 **AUTODL 2×4090** 上用 **LLaMA-Factory**（LoRA/QLoRA）；量化与格式转换使用 **llama.cpp**；推理部署使用 **Ollama + Langchain-Chatchat**。

---

## ✨ 核心亮点

- ✅ **OpenAI 格式兼容 API**（/v1/chat/completions），亦支持 Chatchat 的 KB 检索式接口  
- ✅ **端到端流水线**：PDF（RapidOCR/中文分段）→ Embedding（Ollama / nomic-embed-text）→ FAISS → 检索增强问答  
- ✅ **中文医学场景优化**：使用 **LLaMA-Factory** 在医学中文语料上进行 **LoRA/QLoRA** 指令微调  
- ✅ **成本可控的私有化部署**：**llama.cpp 量化 + Ollama** 单机即可运行（4B 模型）  
- ✅ **一行拉起**：后端/向量化/前端命令尽量保持一行，开箱即用  

---

## 🎬 演示 (Demo)

- 视频：`https://your-demo-link.example.com`（替换为真实地址）
- 截图：见 `docs/`（可放你当前 UI 截图）

---

## ⚡ 快速开始（Quick Start）

> 下列命令覆盖 **Windows CMD** 与 **Linux bash**，尽量一行。请根据你的实际路径替换 `<path>`。

### 0) 先决条件
- 已安装 **Ollama**（默认 `http://127.0.0.1:11434`）
- 有 **conda / Python 3.10** 环境
- 已下载 **Langchain-Chatchat** 源码（本项目与其协同）

### 1) 克隆与安装依赖
```bash
# Linux（bash，单行）
git clone https://github.com/<your_name>/<your_repo>.git && cd <your_repo> && pip install -r requirements.txt
```
```bat
:: Windows（CMD，单行）
git clone https://github.com/<your_name>/<your_repo>.git && cd <your_repo> && pip install -r requirements.txt
```

### 2) 准备 Ollama 模型
```bash
# Linux（bash，单行）
ollama pull qwen3:4b && ollama create myqwen3 -f ./deploy/Modelfile && ollama pull nomic-embed-text:latest
```
```bat
:: Windows（CMD，单行）
ollama pull qwen3:4b && ollama create myqwen3 -f .\deploy\Modelfile && ollama pull nomic-embed-text:latest
```

**验证：**
```bash
curl -s http://127.0.0.1:11434/v1/models
curl -s http://127.0.0.1:11434/v1/chat/completions -H "Content-Type: application/json" -d "{"model":"myqwen3:latest","messages":[{"role":"user","content":"用一句话自我介绍"}],"stream":false}"
```

### 3) 启动后端（Chatchat API）
```bat
:: Windows（CMD，单行；--env-file 指向本仓库 .env）
conda activate chatchat && cd /d D:\Langchain-Chatchat\libs\chatchat-server && python -m uvicorn chatchat.server.api_server.server_app:app --host 127.0.0.1 --port 8000 --log-level debug --env-file D:\path\to\<your_repo>\deploy\.env
```
```bash
# Linux（bash，单行）
source ~/miniconda3/etc/profile.d/conda.sh && conda activate chatchat && cd ~/Langchain-Chatchat/libs/chatchat-server && python -m uvicorn chatchat.server.api_server.server_app:app --host 127.0.0.1 --port 8000 --log-level debug --env-file ~/path/to/<your_repo>/deploy/.env
```

### 4) 创建知识库并上传 PDF
```bash
# 创建 KB（已存在会提示）
curl -s -X POST "http://127.0.0.1:8000/knowledge_base/create_knowledge_base" -H "Content-Type: application/json" -d "{"knowledge_base_name":"my_knowledge","kb_info":"测试知识库","vs_type":"faiss","embed_model":"nomic-embed-text:latest"}"
# 上传并向量化（替换你的 PDF 路径）
curl -s -X POST "http://127.0.0.1:8000/knowledge_base/upload_docs" -F "knowledge_base_name=my_knowledge" -F "override=true" -F "files=@"D:\\docs\\your.pdf""
```

### 5) 调用问答接口（两种方式）

**A｜OpenAI 兼容（直连 Ollama）**
```bash
curl -s http://127.0.0.1:11434/v1/chat/completions -H "Content-Type: application/json" -d "{"model":"myqwen3:latest","messages":[{"role":"user","content":"131I治疗Graves病的原则是什么？"}],"stream":false}"
```

**B｜KB 检索增强（Chatchat 本地 KB）**
```bash
# 非流式
curl -s -X POST "http://127.0.0.1:8000/knowledge_base/local_kb/my_knowledge/chat/completions" -H "Content-Type: application/json" -d "{"model":"myqwen3:latest","messages":[{"role":"user","content":"请用要点总结文档的研究结论，并在每点后给出处页码或短引"}],"stream":false,"max_tokens":512}"
# 流式（SSE）
curl -N -s -X POST "http://127.0.0.1:8000/knowledge_base/local_kb/my_knowledge/chat/completions" -H "Content-Type: application/json" -d "{"model":"myqwen3:latest","messages":[{"role":"user","content":"分点列结论，并附来源页码或短引"}],"stream":true,"max_tokens":512}"
```

**列出知识库**
```bash
curl -s -X GET "http://127.0.0.1:8000/knowledge_base/list_knowledge_bases"
```

---

## 🧠 架构概览

```
PDF/Doc → RapidOCR + 中文分段 → Embedding (nomic-embed-text via Ollama) → FAISS
             ↓                                               ↑
         数据清洗/切块 (ChineseRecursiveTextSplitter)    多路召回/重排序(可选)
             ↓
         RAG 检索器  →  Qwen3-4B (llama.cpp 量化, Ollama 服务)
             ↓
     API（Chatchat KB & OpenAI 兼容） → WebUI（Streamlit/Gradio，可选）
```

---

## 🏋️ 微调与数据处理

- **数据处理脚本**：`data/convert_shennong_sft.py`, `data/convert_tcmchat_sft.py`  
  将原始医学中文语料转换为 **LLaMA-Factory** 标准 SFT 格式。  
- **训练平台**：**AUTODL 2×4090**；参数样例：`train/training_args.yaml`  
- **训练框架**：**LLaMA-Factory**（LoRA/QLoRA，bf16/fp16，warmup+cosine，梯度累积）  
- **量化/转换**：**llama.cpp**（如 q4_K_M / q5_K_M），产物可通过 **Ollama Modelfile** 引入为 `myqwen3:latest`  

> 示例（占位，按你环境替换路径）：  
> ```
> llamafactory-cli train --config train/training_args.yaml
> python convert-to-gguf.py --src ./output/qwen3-4b-sft --dst ./output/gguf
> ollama create myqwen3 -f deploy/Modelfile
> ```

---

## 📦 目录结构

```
.
├─ README.md
├─ requirements.txt
├─ deploy/
│  ├─ .env                # 环境变量（示例见下）
│  └─ Modelfile           # 自定义 Ollama 模型（myqwen3:latest）
├─ data/
│  ├─ convert_shennong_sft.py
│  └─ convert_tcmchat_sft.py
├─ train/
│  └─ training_args.yaml  # LLaMA-Factory 训练参数模板
└─ docs/
   └─ screenshots.png
```

---

## 🔐 环境变量示例（`deploy/.env`）

```dotenv
# 嵌入引擎/模型（通过 Ollama 提供）
EMBEDDING_ENGINE=ollama
EMBEDDING_MODEL=nomic-embed-text:latest

# Ollama
OLLAMA_BASE_URL=http://127.0.0.1:11434
OLLAMA_HOST=http://127.0.0.1:11434
OLLAMA_API_BASE=http://127.0.0.1:11434

# 知识库（选 MySQL）
HISTORY_DB_TYPE=mysql
SQLALCHEMY_DATABASE_URI=mysql+pymysql://root:123456@127.0.0.1:3306/chatchat?charset=utf8mb4

# 日志
UVICORN_LOG_LEVEL=debug
```

---

## ✅ 依赖（最小可跑集）

```
# Core
fastapi
uvicorn
pydantic==2.7.4
pydantic-core==2.18.4
pydantic-settings==2.3.4
requests==2.31.0
numpy==1.24.4

# LangChain stack
langchain==0.1.17
langchain-core==0.1.53
langchain-community==0.0.36
langchain-openai==0.0.6
langchain-text-splitters==0.0.2
langsmith==0.1.147
faiss-cpu

# OCR & PDF
rapidocr-onnxruntime==1.3.25
pymupdf

# WebUI（可选）
streamlit
gradio

# DB
pymysql
```

---

## 🙏 致谢

- Qwen/Qwen3
- LLaMA-Factory
- llama.cpp
- Ollama
- Langchain-Chatchat

---

## 📜 许可证

本项目仅供学习与研究，含医学内容时请遵循合规与伦理要求；商用请自行评估与承担风险。
