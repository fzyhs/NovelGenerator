# NovelGenerator 设计文档

## 概述

基于 AI_NovelGenerator 核心思想，构建一个现代化的 AI 长篇小说生成工具。

核心创新点：通过四步生成管线（设定→目录→章节→定稿）+ 状态追踪 + 向量语义搜索，实现多章节小说的上下文连贯性。

技术栈：Python 3.10+ / CustomTkinter / AsyncIO / SQLite / FAISS

改进方向：
- 更清晰的代码架构（MVC 解耦、类型提示）
- 异步生成支持（后台非阻塞）
- 多项目管理
- 导出功能（TXT/EPUB/PDF）

## 项目结构

`
NovelGenerator/
├── src/
│   ├── main.py                     # 应用入口
│   ├── core/                       # 核心业务逻辑
│   │   ├── pipeline.py             # 生成管线
│   │   ├── prompts.py              # Prompt 模板
│   │   ├── state.py                # 状态管理
│   │   └── consistency.py          # 一致性检查器
│   ├── adapters/                   # 外部服务适配器
│   │   ├── llm.py                  # LLM 适配器工厂
│   │   ├── embedding.py            # Embedding 适配器工厂
│   │   └── vectorstore.py          # 向量存储适配器
│   ├── project/                    # 项目管理
│   │   ├── manager.py              # 项目 CRUD
│   │   ├── storage.py              # 文件/SQLite 存储
│   │   └── export.py               # 导出
│   ├── ui/                         # GUI 层
│   │   ├── app.py                  # 主窗口
│   │   ├── frames/                 # 各功能面板
│   │   ├── widgets/                # 自定义组件
│   │   └── styles.py               # 主题/样式配置
│   └── utils/                      # 工具函数
├── tests/
├── data/                           # 默认数据目录
├── requirements.txt
└── pyproject.toml
`

## 核心生成管线

四步生成流程，状态机驱动：

- Step 1: generate_settings - 生成世界观、角色、剧情架构
- Step 2: generate_directory - 生成章节目录
- Step 3: generate_chapter_draft - 生成章节草稿（含上下文检索）
- Step 4: finalize_chapter - 定稿（更新摘要、角色状态、向量库）

## 状态管理

- global_summary: 前文摘要
- characters: 角色状态表
- plot_arcs: 剧情线/伏笔
- vectorstore: 向量语义搜索

## LLM 适配器

支持: OpenAI / DeepSeek / Gemini / Ollama / Azure OpenAI / 阿里云百炼 / 火山引擎 / 硅基流动 / Grok

## 项目管理

- 多项目支持
- 导出: TXT / EPUB / PDF

## GUI

CustomTkinter 现代化界面，异步生成不阻塞 UI

## 依赖项

customtkinter, langchain, langchain-openai, faiss-cpu, openai, tiktoken, ebooklib, reportlab, aiosqlite, pydantic

## 实现阶段

Phase 1: 基础框架
Phase 2: 核心管线
Phase 3: 高级功能
Phase 4: 完善
