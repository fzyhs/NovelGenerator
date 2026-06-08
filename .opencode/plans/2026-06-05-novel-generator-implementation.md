# NovelGenerator Implementation Plan

> **For agentic workers:** Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build an AI novel generation tool based on AI_NovelGenerator's core concepts

**Architecture:** Four-step pipeline (Settings → Directory → Chapters → Finalize) + State Tracking + Vector Search

**Tech Stack:** Python 3.10+ / CustomTkinter / AsyncIO / SQLite / FAISS / LangChain

---

## Tasks Overview

1. Project scaffolding (directories, pyproject.toml, requirements.txt)
2. Core data models (models.py)
3. LLM adapter base + factory (adapters/llm.py)
4. Embedding adapter (adapters/embedding.py)
5. Vector store adapter (adapters/vectorstore.py)
6. Prompt templates (core/prompts.py)
7. State manager (core/state.py)
8. Generation pipeline (core/pipeline.py)
9. Project manager (project/manager.py + storage.py)
10. Export functionality (project/export.py)
11. GUI main window (ui/app.py + styles.py)
12. Main entry point (main.py)

See design doc at .opencode/plans/2026-06-05-novel-generator-design.md for details.
