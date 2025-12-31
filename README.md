# RAG (检索增强生成) 系统 Demo

这是一个完整的RAG系统演示，展示了如何构建一个检索增强生成系统，支持多种文档格式和大语言模型。

## 功能特性

- 📄 多格式文档加载（支持TXT、PDF、DOCX）
- 🔍 向量化嵌入（支持多种嵌入模型）
- 💾 向量数据库存储和检索（支持Chroma和FAISS）
- 🤖 LLM生成（支持OpenAI API、Ollama和本地模型）
- 🎯 完整的RAG流程演示
- 🛡️ 修复了ChromaDB telemetry报错和top_k警告问题

## 项目结构

```
rag_demo/
├── README.md              # 项目说明
├── requirements.txt       # 依赖包
├── rag_system.py         # RAG系统核心类
├── run_rag.py            # 演示脚本（当前主入口）
├── config.yaml           # 配置文件
├── data/                 # 示例文档目录
│   └── sample_docs.txt   # 示例文档
└── vector_db/            # 向量数据库持久化目录（运行后生成）
```

## 安装依赖

```bash
pip install -r requirements.txt
```

## 快速开始

### 1. 准备文档

将你的文档放在 `data/` 目录下，支持以下格式：
- `.txt` - 纯文本文件
- `.pdf` - PDF文档
- `.docx` - Word文档

### 2. 配置API密钥

编辑 `config.yaml` 文件，设置你的API密钥：
- OpenAI API Key（如果使用OpenAI模型）
- 或其他LLM服务的API密钥

### 3. 运行演示

```bash
python run_rag.py
```

## 使用示例

### 使用Ollama（推荐）

```python
from rag_system import RAGSystem

# 初始化RAG系统（使用Ollama）
rag = RAGSystem(
    config_path="config.yaml"  # 配置文件中已设置使用Ollama
)

# 加载文档
rag.load_documents_from_directory("data/")

# 构建向量数据库
rag.build_vector_store()

# 查询
response = rag.query("文档中提到了哪些关键技术？")
print(response['answer'])
```

### 基本使用（OpenAI）

```python
from rag_system import RAGSystem

# 初始化RAG系统
rag = RAGSystem(
    config_path="config.yaml",  # 配置文件路径
    embedding_model="sentence-transformers/all-MiniLM-L6-v2",
    llm_provider="openai",
    llm_model="gpt-3.5-turbo"
)

# 加载文档
rag.load_documents_from_directory("data/")

# 构建向量数据库
rag.build_vector_store()

# 查询
response = rag.query("文档的主要内容是什么？")
print(response['answer'])
```

### 高级使用

```python
# 自定义检索参数
response = rag.query(
    "解释深度学习",
    top_k=5,  # 检索前5个相关文档
    return_sources=True  # 返回源文档信息
)

print("答案:", response['answer'])
print("参考来源:", response['sources'])
```

## 支持的模型

### 嵌入模型
- **HuggingFace**: sentence-transformers/all-MiniLM-L6-v2 (默认)
- **Ollama**: 
  - lrs33/bce-embedding-base_v1:latest (中文优化)
  - mxbai-embed-large:latest
  - shaw/dmeta-embedding-zh:latest (中文优化)

### LLM模型
- **OpenAI**: gpt-3.5-turbo, gpt-4
- **Ollama**: 
  - qwen2:7b (配置文件中默认)
  - qwq:32b
  - qwen2.5:14b
  - llama3:latest
  - glm4:latest
  - 其他Ollama模型
- **本地模型**: 通过transformers库加载

## 配置说明

在 `config.yaml` 中可以配置：
- 嵌入模型提供商和模型（支持HuggingFace和Ollama）
- LLM提供商和模型（支持OpenAI、Ollama和本地模型）
- 分块大小和重叠
- 检索参数
- 向量数据库类型和持久化目录
- API密钥（仅OpenAI需要）
- 提示词模板

### Ollama配置示例

```yaml
embedding:
  provider: "ollama"
  model_name: "lrs33/bce-embedding-base_v1:latest"
  base_url: "http://localhost:11434"

llm:
  provider: "ollama"
  model_name: "qwen2:7b"
  base_url: "http://localhost:11434"
  temperature: 0.7
```

确保Ollama服务正在运行：
```bash
ollama serve
```

## 运行流程

1. **初始化系统**: 加载配置并初始化嵌入模型、LLM等组件
2. **加载文档**: 从`data/`目录加载所有支持格式的文档
3. **构建向量库**: 将文档分块并转换为向量存储
4. **交互问答**: 启动交互式问答循环，用户可以提问并获得基于文档的回答

## 注意事项

1. 首次运行会下载模型，需要网络连接
2. 使用OpenAI API需要有效的API密钥
3. 本地模型需要足够的GPU内存（如配置文件中设置device: "cuda"）
4. 文档会被分块处理，建议文档大小适中
5. 确保Ollama服务运行（如果使用Ollama模型）：`ollama serve`
6. `run_rag.py` 是当前主运行脚本，`demo.py` 已被替换

## 许可证

MIT License