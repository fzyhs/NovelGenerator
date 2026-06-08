# NovelGenerator

基于 [AI_NovelGenerator](https://github.com/YILING0013/AI_NovelGenerator) 核心思想构建的现代化 AI 长篇小说生成工具。

## ✨ 核心功能

- **四步生成管线**：设定 → 目录 → 章节草稿 → 定稿，采用雪花写作法 + 角色弧光模型 + 三幕式悬念
- **多 LLM 支持**：OpenAI / DeepSeek / Gemini / Ollama
- **灵活的 Embedding 配置**：可选远程 API、Ollama 本地、sentence-transformers 本地，或完全跳过
- **语义向量检索**：FAISS 保持长篇上下文一致性
- **关键词 Fallback**：无 Embedding 时自动使用关键词匹配检索历史章节
- **角色状态追踪**：树形纯文本格式，LLM 直接维护
- **项目管理**：SQLite 存储，支持多项目，数据自动持久化
- **多格式导出**：TXT / EPUB（中文标签）/ PDF（中文排版）
- **批量生成**：一键自动生成全部章节
- **一致性检查**：检测角色、情节、世界观矛盾
- **现代化 GUI**：CustomTkinter 暗色主题

## 🚀 快速开始

### 1. 创建虚拟环境（推荐）

```bash
cd NovelGenerator
python -m venv .venv

# Windows 激活
.venv\Scripts\activate

# Linux / macOS 激活
source .venv/bin/activate
```

### 2. 安装依赖

```bash
# 基础安装
pip install -e .

# 开发模式（含测试工具）
pip install -e ".[dev]"

# 如需本地 Embedding（可选）
pip install -e ".[local]"
```

### 3. 运行

```bash
python src/main.py
```

### 4. 测试

```bash
pytest tests/ -v
```

## 📖 使用流程

### 1. 新建项目

点击「新建项目」，填写：

| 配置项 | 说明 |
|--------|------|
| 项目名称 / 主题 / 类型 | 小说基本信息 |
| 章节数 / 每章字数 | 篇幅配置 |
| LLM 提供商 / API Key / 模型 | 文本生成用 LLM |
| Embedding 提供商 | 向量检索用 Embedding（可选「无」跳过） |

### 2. 四步生成

```
① 生成小说设定 → ② 生成章节目录 → ③ 生成章节草稿 → ④ 定稿
```

- **步骤 1**：生成核心种子、角色档案、世界观、情节架构
- **步骤 2**：为每章生成标题、定位、悬念、伏笔
- **步骤 3**：基于上下文（摘要 + 角色状态 + 知识库）生成章节内容
- **步骤 4**：更新全局摘要、角色状态、向量库

### 3. 其他功能

- **批量生成**：一键生成全部章节并自动定稿
- **一致性检查**：检测角色/情节/世界观矛盾
- **导出小说**：支持 TXT / EPUB / PDF

## 🔌 支持的 LLM 提供商

| 提供商 | 说明 |
|--------|------|
| OpenAI | GPT-4o 等，兼容所有 OpenAI API 格式的服务 |
| DeepSeek | DeepSeek V3 等，OpenAI 兼容接口 |
| Gemini | Google Gemini 系列 |
| Ollama | 本地模型，OpenAI 兼容接口 |

## 🧩 Embedding 配置（可选）

Embedding 用于向量语义检索，在长篇小说中保持前后一致性。可选择：

| 选项 | 说明 | 适用场景 |
|------|------|---------|
| **无** | 跳过向量检索，使用关键词匹配 fallback | 短篇小说（< 15 章）或无 API 时 |
| **openai** | OpenAI Embedding API | 已有 OpenAI API Key |
| **ollama** | Ollama 本地 Embedding（如 nomic-embed-text） | 已安装 Ollama |
| **local** | sentence-transformers 本地模型（如 all-MiniLM-L6-v2） | 零外部依赖，pip install 即用 |

> 💡 **建议**：10 章以内的小说选「无」即可，全局摘要已足够维持一致性。30+ 章的长篇建议启用 Embedding 获得更好的检索效果。

## 📁 项目结构

```
NovelGenerator/
├── src/
│   ├── main.py                     # 应用入口 + 日志配置
│   ├── core/
│   │   ├── models.py               # 数据模型（dataclass）
│   │   ├── prompts.py              # Prompt 模板（中文）
│   │   ├── pipeline.py             # 四步生成管线
│   │   └── state.py                # 状态管理 + 关键词 fallback
│   ├── adapters/
│   │   ├── llm.py                  # LLM 适配器（OpenAI/DeepSeek/Gemini/Ollama）
│   │   ├── embedding.py            # Embedding 适配器（OpenAI/Ollama/Local）
│   │   └── vectorstore.py          # FAISS 向量存储
│   ├── project/
│   │   ├── manager.py              # 项目管理器
│   │   ├── storage.py              # SQLite 持久化
│   │   ├── data_store.py           # 小说数据文件存储
│   │   └── export.py               # 导出（TXT/EPUB/PDF）
│   └── ui/
│       ├── app.py                  # 主窗口（CustomTkinter）
│       └── styles.py               # 样式配置
├── tests/                          # 123 个测试用例
├── pyproject.toml
└── requirements.txt
```

## 📋 依赖

**核心依赖**（Python 3.10+）：

| 包 | 用途 |
|----|------|
| customtkinter | GUI 框架 |
| openai | OpenAI / DeepSeek / Ollama LLM |
| google-genai | Gemini LLM |
| faiss-cpu + numpy | 向量语义检索 |
| httpx | Ollama Embedding HTTP 客户端 |
| ebooklib | EPUB 导出 |
| reportlab | PDF 导出 |
| aiosqlite | SQLite 异步存储 |

**可选依赖**：

| 包 | 安装方式 | 用途 |
|----|---------|------|
| sentence-transformers | `pip install -e ".[local]"` | 本地 Embedding 模型 |

## 📝 致谢

- [AI_NovelGenerator](https://github.com/YILING0013/AI_NovelGenerator) — 原始项目，提供了核心的生成管线思想和 Prompt 设计
