import asyncio
import threading
import tkinter as tk
from typing import Coroutine
from datetime import datetime
from pathlib import Path

import customtkinter as ctk

from src.adapters.llm import LLMAdapterFactory
from src.adapters.embedding import EmbeddingAdapterFactory
from src.adapters.vectorstore import FAISSVectorStore
from src.core.models import LLMConfig, EmbeddingConfig, PipelineStage, ChapterDraft
from src.core.pipeline import NovelPipeline
from src.core.state import StateManager
from src.project.manager import ProjectManager
from src.project.data_store import NovelDataStore
from src.project.export import NovelExporter
from src.ui.styles import COLORS, FONTS


class NovelGeneratorApp(ctk.CTk):
    def __init__(self) -> None:
        super().__init__()
        self.title("NovelGenerator - AI 小说生成工具")
        self.geometry("1400x900")
        self.minsize(1200, 700)

        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

        self.project_manager = ProjectManager()
        self.pipeline: NovelPipeline | None = None
        self._current_project = None
        self._data_store: NovelDataStore | None = None
        self._num_chapters: int = 10
        self._word_count: int = 3000
        self._topic: str = ""
        self._genre: str = ""
        self._current_setting = None
        self._current_directory = None
        self._chapters: dict[int, str] = {}
        self._chapters_lock = threading.Lock()
        self._is_generating = False

        self._create_ui()
        self.run_async(self._init_project_manager())

    def _run_loop(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    def run_async(self, coro: Coroutine) -> None:
        asyncio.run_coroutine_threadsafe(coro, self._loop)

    async def _init_project_manager(self) -> None:
        await self.project_manager.init()
        self.after(0, self._refresh_project_list)

    def _refresh_project_list(self) -> None:
        async def _load():
            projects = await self.project_manager.list_projects()
            names = [p.name for p in projects] if projects else ["无项目"]
            self.after(0, lambda: self.project_dropdown.configure(values=names))
            if projects and self._current_project is None:
                self.after(0, lambda: self._load_project_by_name(names[0]))
        self.run_async(_load())

    def _load_project_by_name(self, name: str) -> None:
        async def _load():
            projects = await self.project_manager.list_projects()
            for p in projects:
                if p.name == name:
                    self._current_project = p
                    self._topic = p.topic
                    self._genre = p.genre
                    self._num_chapters = p.num_chapters
                    self._word_count = p.word_count_per_chapter

                    # 初始化数据存储
                    project_dir = str(Path(self.project_manager.data_dir) / "projects" / p.id)
                    self._data_store = NovelDataStore(project_dir)

                    llm = LLMAdapterFactory.create(p.llm_config)
                    embedding = None
                    if p.embedding_config.provider and p.embedding_config.provider != "none":
                        try:
                            embedding = EmbeddingAdapterFactory.create(p.embedding_config)
                        except Exception:
                            embedding = None
                    vectorstore = FAISSVectorStore() if embedding is not None else None

                    self.pipeline = NovelPipeline(
                        llm=llm,
                        embedding=embedding,
                        vectorstore=vectorstore,
                        on_progress=self._on_progress,
                    )

                    # 加载保存的数据
                    self._load_saved_data()

                    self.after(0, lambda: self._update_ui_for_project(p))
                    self.after(0, lambda: self.log(f"已加载项目: {p.name}"))
                    break
        self.run_async(_load())

    def _load_saved_data(self):
        """加载保存的小说数据"""
        if not self._data_store:
            return

        # 先清空旧数据
        self._current_setting = None
        self._current_directory = None
        with self._chapters_lock:
            self._chapters = {}

        # 清空所有显示区域
        self.after(0, self._clear_all_displays)

        # 加载设定
        setting = self._data_store.load_setting()
        if setting:
            self._current_setting = setting
            # 恢复 pipeline 状态
            if self.pipeline:
                self.pipeline.setting = setting
                self.pipeline.stage = PipelineStage.SETTINGS_DONE
            self.after(0, self._update_setting_display)
            self.log("已加载保存的小说设定")

        # 加载目录
        directory = self._data_store.load_directory()
        if directory:
            self._current_directory = directory
            # 恢复 pipeline 状态
            if self.pipeline:
                self.pipeline.directory = directory
                self.pipeline.stage = PipelineStage.DIRECTORY_DONE
            self.after(0, self._update_directory_display)
            self.log("已加载保存的章节目录")

        # 加载章节
        chapters = self._data_store.load_all_chapters()
        if chapters:
            with self._chapters_lock:
                self._chapters = chapters
            self.log(f"已加载 {len(chapters)} 个章节")

        # 根据加载的数据启用按钮
        if setting:
            self.after(0, self._enable_step2)
        if directory:
            self.after(0, self._enable_step3)

    def _update_ui_for_project(self, project) -> None:
        self.project_var.set(project.name)
        self._enable_step1()
        self._update_project_info_display()

    def _clear_all_displays(self) -> None:
        """清空所有显示区域（切换项目时使用）"""
        self.setting_textbox.delete("1.0", "end")
        self.directory_textbox.delete("1.0", "end")
        self.state_textbox.delete("1.0", "end")
        self.editor_textbox.delete("1.0", "end")
        self.word_count_label.configure(text="字数: 0")
        self.chapter_dropdown.configure(values=["1"])
        self.chapter_var.set("1")
        self.progress_bar.set(0)
        self.progress_label.configure(text="就绪")

    def _update_project_info_display(self) -> None:
        info = f"主题: {self._topic}\n"
        info += f"类型: {self._genre}\n"
        info += f"章节数: {self._num_chapters}\n"
        info += f"每章字数: {self._word_count}"
        self.project_info_label.configure(text=info)

    async def _rebuild_vectorstore(self) -> None:
        """为已有章节重建向量库索引"""
        if not self.pipeline or not self.pipeline.embedding or not self.pipeline.vectorstore:
            return
        if not self._data_store:
            return

        chapters = self._data_store.load_all_chapters()
        if not chapters:
            return

        self.log(f"正在为 {len(chapters)} 个章节构建向量索引...")

        for ch_num in sorted(chapters):
            content = chapters[ch_num]
            if not content.strip():
                continue

            # 切片 + 向量化
            from src.core.state import StateManager
            chunks = StateManager._split_text(content)
            embeddings = await self.pipeline.embedding.embed_documents(chunks)
            metadatas = [{"chapter": ch_num, "chunk": i} for i in range(len(chunks))]
            await self.pipeline.vectorstore.add_texts(
                texts=chunks,
                embeddings=embeddings,
                metadatas=metadatas,
            )

        self.log("向量索引构建完成")

    def _create_ui(self) -> None:
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        self._create_sidebar()
        self._create_content_area()
        self._create_log_area()

    def _create_sidebar(self) -> None:
        sidebar = ctk.CTkScrollableFrame(self, width=280)
        sidebar.grid(row=0, column=0, sticky="nsew", padx=0, pady=0)
        self.grid_columnconfigure(0, minsize=280)

        # Logo
        ctk.CTkLabel(sidebar, text="NovelGenerator", font=FONTS["title"],
                     text_color=COLORS["primary"]).pack(pady=(15, 5), padx=10)
        ctk.CTkLabel(sidebar, text="AI 长篇小说生成工具", font=FONTS["small"],
                     text_color=COLORS["text_secondary"]).pack(pady=(0, 15), padx=10)

        # 项目选择区域
        ctk.CTkLabel(sidebar, text="━━━━━━ 项目管理 ━━━━━━", font=FONTS["small"],
                     text_color=COLORS["primary"]).pack(pady=(10, 5), padx=10)

        self.project_var = ctk.StringVar(value="选择项目...")
        self.project_dropdown = ctk.CTkOptionMenu(
            sidebar, variable=self.project_var, values=["无项目"],
            command=self._on_project_change, width=250,
        )
        self.project_dropdown.pack(pady=5, padx=10)

        btn_frame = ctk.CTkFrame(sidebar, fg_color="transparent")
        btn_frame.pack(pady=5, padx=10, fill="x")
        ctk.CTkButton(btn_frame, text="新建项目", command=self._show_new_project_dialog,
                      width=80, fg_color=COLORS["success"]).pack(side="left", padx=2)
        ctk.CTkButton(btn_frame, text="设置", command=self._show_settings_dialog,
                      width=60, fg_color=COLORS["primary"]).pack(side="left", padx=2)
        ctk.CTkButton(btn_frame, text="删除", command=self._delete_current_project,
                      width=60, fg_color=COLORS["danger"]).pack(side="right", padx=2)

        # 项目信息
        self.project_info_label = ctk.CTkLabel(sidebar, text="未选择项目", font=FONTS["small"],
                                                text_color=COLORS["text_secondary"], anchor="w", justify="left")
        self.project_info_label.pack(pady=5, padx=10, fill="x")

        # 生成流程区域
        ctk.CTkLabel(sidebar, text="━━━━━━ 生成流程 ━━━━━━", font=FONTS["small"],
                     text_color=COLORS["primary"]).pack(pady=(20, 5), padx=10)

        self.step1_btn = ctk.CTkButton(sidebar, text="① 生成小说设定", state="disabled",
                                       command=self._run_step1, width=250, height=35)
        self.step1_btn.pack(pady=3, padx=10)

        self.step2_btn = ctk.CTkButton(sidebar, text="② 生成章节目录", state="disabled",
                                       command=self._run_step2, width=250, height=35)
        self.step2_btn.pack(pady=3, padx=10)

        # 章节选择
        chapter_select_frame = ctk.CTkFrame(sidebar, fg_color="transparent")
        chapter_select_frame.pack(pady=3, padx=10, fill="x")
        ctk.CTkLabel(chapter_select_frame, text="章节:", font=FONTS["body"]).pack(side="left", padx=(0, 5))
        self.chapter_var = ctk.StringVar(value="1")
        self.chapter_dropdown = ctk.CTkOptionMenu(
            chapter_select_frame, variable=self.chapter_var, values=["1"],
            command=self._on_chapter_change, width=180,
        )
        self.chapter_dropdown.pack(side="right")

        self.step3_btn = ctk.CTkButton(sidebar, text="③ 生成当前章节", state="disabled",
                                       command=self._run_step3, width=250, height=35)
        self.step3_btn.pack(pady=3, padx=10)

        self.step4_btn = ctk.CTkButton(sidebar, text="④ 定稿当前章节", state="disabled",
                                       command=self._run_step4, width=250, height=35,
                                       fg_color=COLORS["success"])
        self.step4_btn.pack(pady=3, padx=10)

        # 自动生成功能
        ctk.CTkLabel(sidebar, text="━━━━━━ 批量操作 ━━━━━━", font=FONTS["small"],
                     text_color=COLORS["primary"]).pack(pady=(20, 5), padx=10)

        self.auto_generate_btn = ctk.CTkButton(
            sidebar, text="自动生成全部章节", state="disabled",
            command=self._auto_generate_all, width=250, height=35,
            fg_color="#8B5CF6", hover_color="#7C3AED",
        )
        self.auto_generate_btn.pack(pady=3, padx=10)

        self.export_btn = ctk.CTkButton(
            sidebar, text="导出小说", state="disabled",
            command=self._show_export_dialog, width=250, height=35,
            fg_color="#F59E0B", hover_color="#D97706",
        )
        self.export_btn.pack(pady=3, padx=10)

        # 工具区域
        ctk.CTkLabel(sidebar, text="━━━━━━ 工具 ━━━━━━", font=FONTS["small"],
                     text_color=COLORS["primary"]).pack(pady=(20, 5), padx=10)

        self.consistency_btn = ctk.CTkButton(
            sidebar, text="一致性检查", state="disabled",
            command=self._run_consistency_check, width=250, height=30,
            fg_color=COLORS["warning"], hover_color="#c58a2a",
        )
        self.consistency_btn.pack(pady=3, padx=10)

        # 用户指导输入
        ctk.CTkLabel(sidebar, text="━━━━━━ 生成指导 ━━━━━━", font=FONTS["small"],
                     text_color=COLORS["primary"]).pack(pady=(20, 5), padx=10)

        self.guidance_textbox = ctk.CTkTextbox(sidebar, height=80, font=FONTS["small"])
        self.guidance_textbox.pack(pady=5, padx=10, fill="x")
        self.guidance_textbox.insert("1.0", "在此输入章节生成指导（可选）...")
        self.guidance_textbox.bind("<FocusIn>", self._clear_placeholder)

        # 进度区域
        ctk.CTkLabel(sidebar, text="━━━━━━ 进度 ━━━━━━", font=FONTS["small"],
                     text_color=COLORS["primary"]).pack(pady=(20, 5), padx=10)

        self.progress_bar = ctk.CTkProgressBar(sidebar, width=250)
        self.progress_bar.pack(pady=5, padx=10)
        self.progress_bar.set(0)

        self.progress_label = ctk.CTkLabel(sidebar, text="就绪", font=FONTS["small"],
                                           text_color=COLORS["text_secondary"])
        self.progress_label.pack(pady=2, padx=10)

    def _clear_placeholder(self, event=None) -> None:
        content = self.guidance_textbox.get("1.0", "end-1c")
        if content == "在此输入章节生成指导（可选）...":
            self.guidance_textbox.delete("1.0", "end")

    def _get_user_guidance(self) -> str:
        content = self.guidance_textbox.get("1.0", "end-1c")
        if content == "在此输入章节生成指导（可选）...":
            return ""
        return content.strip()

    def _create_content_area(self) -> None:
        content_frame = ctk.CTkFrame(self)
        content_frame.grid(row=0, column=1, sticky="nsew", padx=5, pady=5)
        content_frame.grid_columnconfigure(0, weight=1)
        content_frame.grid_rowconfigure(0, weight=1)

        self.tab_view = ctk.CTkTabview(content_frame)
        self.tab_view.grid(row=0, column=0, sticky="nsew", padx=5, pady=5)

        # 编辑标签页
        self.tab_view.add("章节编辑")
        self._create_editor_tab()

        # 设定标签页
        self.tab_view.add("小说设定")
        self._create_setting_tab()

        # 目录标签页
        self.tab_view.add("章节目录")
        self._create_directory_tab()

        # 状态标签页
        self.tab_view.add("状态追踪")
        self._create_state_tab()

        # 状态栏
        self.status_bar = ctk.CTkLabel(
            content_frame, text="就绪 | 请先创建或选择项目",
            font=FONTS["small"], text_color=COLORS["text_secondary"], anchor="w",
        )
        self.status_bar.grid(row=1, column=0, sticky="ew", padx=5, pady=(0, 5))

    def _create_editor_tab(self) -> None:
        tab = self.tab_view.tab("章节编辑")
        tab.grid_columnconfigure(0, weight=1)
        tab.grid_rowconfigure(1, weight=1)

        # 工具栏
        toolbar = ctk.CTkFrame(tab, fg_color="transparent")
        toolbar.grid(row=0, column=0, sticky="ew", padx=5, pady=(5, 0))

        self.word_count_label = ctk.CTkLabel(toolbar, text="字数: 0", font=FONTS["body"],
                                              text_color=COLORS["text_secondary"])
        self.word_count_label.pack(side="left", padx=5)

        ctk.CTkButton(toolbar, text="保存", command=self._save_chapter,
                      width=80, fg_color=COLORS["success"]).pack(side="right", padx=5)
        ctk.CTkButton(toolbar, text="清空", command=self._clear_editor,
                      width=80, fg_color=COLORS["danger"]).pack(side="right", padx=5)

        # 编辑器
        self.editor_textbox = ctk.CTkTextbox(tab, font=FONTS["body"], wrap="word")
        self.editor_textbox.grid(row=1, column=0, sticky="nsew", padx=5, pady=5)
        self.editor_textbox.bind("<KeyRelease>", self._on_editor_change)

    def _create_setting_tab(self) -> None:
        tab = self.tab_view.tab("小说设定")
        tab.grid_columnconfigure(0, weight=1)
        tab.grid_rowconfigure(0, weight=1)

        self.setting_textbox = ctk.CTkTextbox(tab, font=FONTS["body"], wrap="word")
        self.setting_textbox.grid(row=0, column=0, sticky="nsew", padx=5, pady=5)

    def _create_directory_tab(self) -> None:
        tab = self.tab_view.tab("章节目录")
        tab.grid_columnconfigure(0, weight=1)
        tab.grid_rowconfigure(0, weight=1)

        self.directory_textbox = ctk.CTkTextbox(tab, font=FONTS["body"], wrap="word")
        self.directory_textbox.grid(row=0, column=0, sticky="nsew", padx=5, pady=5)

    def _create_state_tab(self) -> None:
        tab = self.tab_view.tab("状态追踪")
        tab.grid_columnconfigure(0, weight=1)
        tab.grid_rowconfigure(0, weight=1)

        self.state_textbox = ctk.CTkTextbox(tab, font=FONTS["body"], wrap="word")
        self.state_textbox.grid(row=0, column=0, sticky="nsew", padx=5, pady=5)

    def _create_log_area(self) -> None:
        log_frame = ctk.CTkFrame(self, height=150)
        log_frame.grid(row=1, column=0, columnspan=2, sticky="nsew", padx=5, pady=(0, 5))
        self.grid_rowconfigure(1, minsize=150)

        log_frame.grid_columnconfigure(0, weight=1)
        log_frame.grid_rowconfigure(0, weight=1)

        self.log_textbox = ctk.CTkTextbox(log_frame, font=FONTS["small"], wrap="word")
        self.log_textbox.grid(row=0, column=0, sticky="nsew", padx=5, pady=5)
        self.log_textbox.configure(state="disabled")

    def _on_editor_change(self, event=None) -> None:
        content = self.editor_textbox.get("1.0", "end-1c")
        self.word_count_label.configure(text=f"字数: {len(content)}")

    def _on_chapter_change(self, value: str) -> None:
        try:
            chapter_num = int(value)
            with self._chapters_lock:
                if chapter_num in self._chapters:
                    content = self._chapters[chapter_num]
                else:
                    content = None
            if content is not None:
                self.editor_textbox.delete("1.0", "end")
                self.editor_textbox.insert("1.0", content)
                self._on_editor_change()
            else:
                self.editor_textbox.delete("1.0", "end")
                self.word_count_label.configure(text="字数: 0")
        except ValueError:
            pass

    def _on_project_change(self, value: str) -> None:
        if value == "无项目":
            return
        self._load_project_by_name(value)

    def _show_new_project_dialog(self) -> None:
        dialog = ctk.CTkToplevel(self)
        dialog.title("新建项目")
        dialog.geometry("500x900")
        dialog.transient(self)
        dialog.grab_set()

        # 使用滚动框架确保所有内容可见
        scroll = ctk.CTkScrollableFrame(dialog)
        scroll.pack(fill="both", expand=True, padx=10, pady=10)

        # 项目基本信息
        ctk.CTkLabel(scroll, text="项目名称:", font=FONTS["body"]).pack(pady=(10, 2), padx=10, anchor="w")
        name_entry = ctk.CTkEntry(scroll, width=460)
        name_entry.pack(pady=(0, 10), padx=10)

        ctk.CTkLabel(scroll, text="小说主题:", font=FONTS["body"]).pack(pady=(0, 2), padx=10, anchor="w")
        topic_entry = ctk.CTkTextbox(scroll, height=80, font=FONTS["body"])
        topic_entry.pack(pady=(0, 10), padx=10, fill="x")
        topic_entry.insert("1.0", "一个普通少年意外获得神秘力量，卷入一场跨越千年的纷争...")

        ctk.CTkLabel(scroll, text="小说类型:", font=FONTS["body"]).pack(pady=(0, 2), padx=10, anchor="w")
        genre_combo = ctk.CTkComboBox(scroll, values=["奇幻", "科幻", "武侠", "都市", "悬疑", "历史", "言情"],
                                      width=460)
        genre_combo.set("奇幻")
        genre_combo.pack(pady=(0, 10), padx=10)

        # 章节配置
        config_frame = ctk.CTkFrame(scroll)
        config_frame.pack(pady=10, padx=10, fill="x")

        ctk.CTkLabel(config_frame, text="章节数:", font=FONTS["body"]).grid(row=0, column=0, padx=10, pady=5, sticky="w")
        chapters_spinbox = ctk.CTkEntry(config_frame, width=100)
        chapters_spinbox.insert(0, "10")
        chapters_spinbox.grid(row=0, column=1, padx=10, pady=5)

        ctk.CTkLabel(config_frame, text="每章字数:", font=FONTS["body"]).grid(row=0, column=2, padx=10, pady=5, sticky="w")
        word_count_spinbox = ctk.CTkEntry(config_frame, width=100)
        word_count_spinbox.insert(0, "3000")
        word_count_spinbox.grid(row=0, column=3, padx=10, pady=5)

        # LLM 配置
        ctk.CTkLabel(scroll, text="━━ LLM 配置 ━━", font=FONTS["small"],
                     text_color=COLORS["primary"]).pack(pady=(10, 5), padx=10)

        ctk.CTkLabel(scroll, text="LLM 提供商:", font=FONTS["body"]).pack(pady=(0, 2), padx=10, anchor="w")
        provider_combo = ctk.CTkComboBox(scroll, values=["openai", "deepseek", "ollama", "gemini"], width=460)
        provider_combo.set("openai")
        provider_combo.pack(pady=(0, 10), padx=10)

        ctk.CTkLabel(scroll, text="API Key:", font=FONTS["body"]).pack(pady=(0, 2), padx=10, anchor="w")
        api_key_entry = ctk.CTkEntry(scroll, width=460, show="*")
        api_key_entry.pack(pady=(0, 10), padx=10)

        ctk.CTkLabel(scroll, text="Base URL:", font=FONTS["body"]).pack(pady=(0, 2), padx=10, anchor="w")
        base_url_entry = ctk.CTkEntry(scroll, width=460)
        base_url_entry.insert(0, "https://api.openai.com/v1")
        base_url_entry.pack(pady=(0, 10), padx=10)

        ctk.CTkLabel(scroll, text="模型名称:", font=FONTS["body"]).pack(pady=(0, 2), padx=10, anchor="w")
        model_entry = ctk.CTkEntry(scroll, width=460)
        model_entry.insert(0, "gpt-4o")
        model_entry.pack(pady=(0, 10), padx=10)

        # Embedding 配置
        ctk.CTkLabel(scroll, text="━━ Embedding 配置 ━━", font=FONTS["small"],
                     text_color=COLORS["primary"]).pack(pady=(10, 5), padx=10)

        ctk.CTkLabel(scroll, text="Embedding 提供商:", font=FONTS["body"]).pack(pady=(0, 2), padx=10, anchor="w")
        emb_provider_combo = ctk.CTkComboBox(
            scroll,
            values=["none", "openai", "ollama", "local"],
            width=460,
            command=lambda v: _on_emb_provider_change(v),
        )
        emb_provider_combo.set("none")
        emb_provider_combo.pack(pady=(0, 10), padx=10)

        # Embedding 详细配置区域（选择 none/local 时部分隐藏）
        emb_config_frame = ctk.CTkFrame(scroll, fg_color="transparent")

        # API Key 区域（openai/ollama 需要）
        emb_api_frame = ctk.CTkFrame(emb_config_frame, fg_color="transparent")
        ctk.CTkLabel(emb_api_frame, text="API Key（留空则使用上方 LLM 的 Key）:", font=FONTS["body"]).pack(pady=(0, 2), anchor="w")
        emb_api_key_entry = ctk.CTkEntry(emb_api_frame, width=460, show="*")
        emb_api_key_entry.pack(pady=(0, 10))

        # Base URL 区域（openai/ollama 需要）
        emb_url_frame = ctk.CTkFrame(emb_config_frame, fg_color="transparent")
        ctk.CTkLabel(emb_url_frame, text="Base URL（留空则使用上方 LLM 的 URL）:", font=FONTS["body"]).pack(pady=(0, 2), anchor="w")
        emb_base_url_entry = ctk.CTkEntry(emb_url_frame, width=460)
        emb_base_url_entry.pack(pady=(0, 10))

        # 模型名称区域（所有非 none 选项都需要）
        ctk.CTkLabel(emb_config_frame, text="模型名称:", font=FONTS["body"]).pack(pady=(0, 2), anchor="w")
        emb_model_entry = ctk.CTkEntry(emb_config_frame, width=460)
        emb_model_entry.insert(0, "text-embedding-ada-002")
        emb_model_entry.pack(pady=(0, 10))

        # 本地模型提示
        emb_local_hint = ctk.CTkLabel(
            emb_config_frame,
            text="💡 本地模型在首次使用时自动下载（约 80MB），无需 API Key",
            font=FONTS["small"],
            text_color=COLORS["text_secondary"],
        )

        def _on_emb_provider_change(value: str):
            """Embedding 提供商切换时更新 UI"""
            if value == "none":
                emb_config_frame.pack_forget()
            else:
                emb_config_frame.pack(pady=(0, 10), padx=10, fill="x")
                # 根据提供商显示/隐藏字段并更新默认值
                emb_local_hint.pack_forget()
                emb_api_frame.pack_forget()
                emb_url_frame.pack_forget()

                if value == "local":
                    # 本地模型：只需要模型名称
                    emb_local_hint.pack(pady=(0, 5), anchor="w")
                    emb_model_entry.delete("0", "end")
                    emb_model_entry.insert(0, "all-MiniLM-L6-v2")
                elif value == "ollama":
                    # Ollama：需要 URL + 模型名
                    emb_url_frame.pack(pady=(0, 5), fill="x")
                    emb_base_url_entry.delete("0", "end")
                    emb_base_url_entry.insert(0, "http://localhost:11434")
                    emb_model_entry.delete("0", "end")
                    emb_model_entry.insert(0, "nomic-embed-text")
                elif value == "openai":
                    # OpenAI：需要 API Key + URL + 模型名
                    emb_api_frame.pack(pady=(0, 5), fill="x")
                    emb_url_frame.pack(pady=(0, 5), fill="x")
                    emb_model_entry.delete("0", "end")
                    emb_model_entry.insert(0, "text-embedding-ada-002")

        # 初始状态：选 none 时隐藏配置区
        _on_emb_provider_change("none")

        def on_create():
            name = name_entry.get().strip()
            topic = topic_entry.get("1.0", "end-1c").strip()
            genre = genre_combo.get().strip()
            provider = provider_combo.get().strip()
            api_key = api_key_entry.get().strip()
            base_url = base_url_entry.get().strip()
            model = model_entry.get().strip()

            emb_provider = emb_provider_combo.get().strip()
            if emb_provider == "none":
                emb_api_key = ""
                emb_base_url = ""
                emb_model = ""
            else:
                emb_api_key = emb_api_key_entry.get().strip() or api_key
                emb_base_url = emb_base_url_entry.get().strip() or base_url
                emb_model = emb_model_entry.get().strip()

            if not name or not topic:
                self.log("错误: 项目名称和主题不能为空")
                return

            try:
                num_chapters = int(chapters_spinbox.get())
                word_count = int(word_count_spinbox.get())
            except ValueError:
                self.log("错误: 章节数和字数必须是数字")
                return

            self._num_chapters = num_chapters
            self._word_count = word_count

            self.run_async(self._create_project(
                name, topic, genre, num_chapters, word_count,
                provider, api_key, base_url, model,
                emb_provider, emb_api_key, emb_base_url, emb_model,
            ))
            dialog.destroy()

        ctk.CTkButton(scroll, text="创建项目", command=on_create, width=200,
                      height=40, fg_color=COLORS["success"]).pack(pady=(0, 20))

    async def _create_project(
        self, name: str, topic: str, genre: str,
        num_chapters: int, word_count: int,
        provider: str, api_key: str, base_url: str, model: str,
        emb_provider: str = "openai", emb_api_key: str = "",
        emb_base_url: str = "", emb_model: str = "text-embedding-ada-002",
    ) -> None:
        try:
            llm_config = LLMConfig(
                provider=provider,
                api_key=api_key,
                base_url=base_url,
                model_name=model,
            )
            embedding_config = EmbeddingConfig(
                provider=emb_provider,
                api_key=emb_api_key or api_key,
                base_url=emb_base_url or base_url,
                model_name=emb_model,
            )

            # 创建 embedding 适配器（none 时为 None）
            if emb_provider == "none":
                embedding = None
            else:
                try:
                    embedding = EmbeddingAdapterFactory.create(embedding_config)
                except Exception:
                    embedding = None

            project = await self.project_manager.create_project(
                name=name,
                topic=topic,
                genre=genre,
                num_chapters=num_chapters,
                word_count_per_chapter=word_count,
                llm_config=llm_config,
                embedding_config=embedding_config,
            )

            self._current_project = project
            self._topic = topic
            self._genre = genre

            # 初始化数据存储
            project_dir = str(Path(self.project_manager.data_dir) / "projects" / project.id)
            self._data_store = NovelDataStore(project_dir)

            llm = LLMAdapterFactory.create(llm_config)
            vectorstore = FAISSVectorStore() if embedding is not None else None

            self.pipeline = NovelPipeline(
                llm=llm,
                embedding=embedding,
                vectorstore=vectorstore,
                on_progress=self._on_progress,
            )

            self.after(0, self._enable_step1)
            self.after(0, self._refresh_project_list)
            self.after(0, self._update_project_info_display)
            # 自动跳转到新建的项目
            self.after(0, lambda: self.project_var.set(project.name))
            self.after(0, lambda: self.log(f"项目 '{name}' 创建成功"))

        except Exception as e:
            self.after(0, lambda e=e: self.log(f"创建项目失败: {e}"))

    def _delete_current_project(self) -> None:
        if not self._current_project:
            self.log("没有选中的项目")
            return

        # 确认对话框
        dialog = ctk.CTkToplevel(self)
        dialog.title("确认删除")
        dialog.geometry("350x150")
        dialog.transient(self)
        dialog.grab_set()

        ctk.CTkLabel(dialog, text=f"确定要删除项目「{self._current_project.name}」吗？\n此操作不可恢复。",
                     font=FONTS["body"], justify="center").pack(pady=(20, 15))

        btn_frame = ctk.CTkFrame(dialog, fg_color="transparent")
        btn_frame.pack(pady=(0, 15))

        def on_confirm():
            dialog.destroy()
            async def _delete():
                await self.project_manager.delete_project(self._current_project.id)
                self._current_project = None
                self.pipeline = None
                self.after(0, self._refresh_project_list)
                self.after(0, self._disable_all_steps)
                self.after(0, lambda: self.log("项目已删除"))
            self.run_async(_delete())

        ctk.CTkButton(btn_frame, text="取消", command=dialog.destroy,
                      width=100).pack(side="left", padx=10)
        ctk.CTkButton(btn_frame, text="删除", command=on_confirm,
                      width=100, fg_color=COLORS["danger"]).pack(side="left", padx=10)

    def _show_settings_dialog(self) -> None:
        """显示项目配置对话框"""
        if not self._current_project:
            self.log("请先选择或创建项目")
            return

        dialog = ctk.CTkToplevel(self)
        dialog.title("项目配置")
        dialog.geometry("500x700")
        dialog.transient(self)
        dialog.grab_set()

        # 使用滚动框架确保所有内容可见
        scroll_frame = ctk.CTkScrollableFrame(dialog)
        scroll_frame.pack(fill="both", expand=True, padx=10, pady=10)

        # 获取当前配置
        config = self._current_project.llm_config
        emb_config = self._current_project.embedding_config

        # ---- LLM 配置 ----
        ctk.CTkLabel(scroll_frame, text="━━ LLM 配置 ━━", font=FONTS["small"],
                     text_color=COLORS["primary"]).pack(pady=(10, 5), padx=10)

        ctk.CTkLabel(scroll_frame, text="LLM 提供商:", font=FONTS["body"]).pack(pady=(0, 2), padx=10, anchor="w")
        provider_combo = ctk.CTkComboBox(scroll_frame, values=["openai", "deepseek", "ollama", "gemini"], width=440)
        provider_combo.set(config.provider)
        provider_combo.pack(pady=(0, 10), padx=10)

        ctk.CTkLabel(scroll_frame, text="API Key:", font=FONTS["body"]).pack(pady=(0, 2), padx=10, anchor="w")
        api_key_entry = ctk.CTkEntry(scroll_frame, width=440, show="*")
        api_key_entry.insert(0, config.api_key)
        api_key_entry.pack(pady=(0, 10), padx=10)

        ctk.CTkLabel(scroll_frame, text="Base URL:", font=FONTS["body"]).pack(pady=(0, 2), padx=10, anchor="w")
        base_url_entry = ctk.CTkEntry(scroll_frame, width=440)
        base_url_entry.insert(0, config.base_url)
        base_url_entry.pack(pady=(0, 10), padx=10)

        ctk.CTkLabel(scroll_frame, text="模型名称:", font=FONTS["body"]).pack(pady=(0, 2), padx=10, anchor="w")
        model_entry = ctk.CTkEntry(scroll_frame, width=440)
        model_entry.insert(0, config.model_name)
        model_entry.pack(pady=(0, 10), padx=10)

        ctk.CTkLabel(scroll_frame, text="Max Tokens:", font=FONTS["body"]).pack(pady=(0, 2), padx=10, anchor="w")
        max_tokens_entry = ctk.CTkEntry(scroll_frame, width=440)
        max_tokens_entry.insert(0, str(config.max_tokens))
        max_tokens_entry.pack(pady=(0, 10), padx=10)

        ctk.CTkLabel(scroll_frame, text="Temperature:", font=FONTS["body"]).pack(pady=(0, 2), padx=10, anchor="w")
        temp_entry = ctk.CTkEntry(scroll_frame, width=440)
        temp_entry.insert(0, str(config.temperature))
        temp_entry.pack(pady=(0, 10), padx=10)

        # ---- Embedding 配置 ----
        ctk.CTkLabel(scroll_frame, text="━━ Embedding 配置 ━━", font=FONTS["small"],
                     text_color=COLORS["primary"]).pack(pady=(10, 5), padx=10)

        ctk.CTkLabel(scroll_frame, text="Embedding 提供商:", font=FONTS["body"]).pack(pady=(0, 2), padx=10, anchor="w")
        emb_provider_combo = ctk.CTkComboBox(
            scroll_frame,
            values=["none", "openai", "ollama", "local"],
            width=440,
            command=lambda v: _on_emb_provider_change(v),
        )
        emb_provider_combo.set(emb_config.provider or "none")
        emb_provider_combo.pack(pady=(0, 10), padx=10)

        emb_detail_frame = ctk.CTkFrame(scroll_frame, fg_color="transparent")

        # API Key 区域
        emb_key_frame = ctk.CTkFrame(emb_detail_frame, fg_color="transparent")
        ctk.CTkLabel(emb_key_frame, text="API Key（留空则使用 LLM 的 Key）:", font=FONTS["body"]).pack(pady=(0, 2), anchor="w")
        emb_key_entry = ctk.CTkEntry(emb_key_frame, width=440, show="*")
        emb_key_entry.insert(0, emb_config.api_key)
        emb_key_entry.pack(pady=(0, 10))

        # Base URL 区域
        emb_url_frame = ctk.CTkFrame(emb_detail_frame, fg_color="transparent")
        ctk.CTkLabel(emb_url_frame, text="Base URL（留空则使用 LLM 的 URL）:", font=FONTS["body"]).pack(pady=(0, 2), anchor="w")
        emb_url_entry = ctk.CTkEntry(emb_url_frame, width=440)
        emb_url_entry.insert(0, emb_config.base_url)
        emb_url_entry.pack(pady=(0, 10))

        # 模型名称区域
        ctk.CTkLabel(emb_detail_frame, text="模型名称:", font=FONTS["body"]).pack(pady=(0, 2), anchor="w")
        emb_model_entry = ctk.CTkEntry(emb_detail_frame, width=440)
        emb_model_entry.insert(0, emb_config.model_name)
        emb_model_entry.pack(pady=(0, 10))

        # 本地模型提示
        emb_local_hint = ctk.CTkLabel(
            emb_detail_frame,
            text="💡 本地模型在首次使用时自动下载（约 80MB），无需 API Key",
            font=FONTS["small"],
            text_color=COLORS["text_secondary"],
        )

        def _on_emb_provider_change(value: str):
            if value == "none":
                emb_detail_frame.pack_forget()
            else:
                emb_detail_frame.pack(pady=(0, 10), padx=10, fill="x")
                emb_local_hint.pack_forget()
                emb_key_frame.pack_forget()
                emb_url_frame.pack_forget()

                if value == "local":
                    emb_local_hint.pack(pady=(0, 5), anchor="w")
                    emb_model_entry.delete("0", "end")
                    emb_model_entry.insert(0, "all-MiniLM-L6-v2")
                elif value == "ollama":
                    emb_url_frame.pack(pady=(0, 5), fill="x")
                    emb_url_entry.delete("0", "end")
                    emb_url_entry.insert(0, "http://localhost:11434")
                    emb_model_entry.delete("0", "end")
                    emb_model_entry.insert(0, "nomic-embed-text")
                elif value == "openai":
                    emb_key_frame.pack(pady=(0, 5), fill="x")
                    emb_url_frame.pack(pady=(0, 5), fill="x")
                    emb_model_entry.delete("0", "end")
                    emb_model_entry.insert(0, "text-embedding-ada-002")

        # 初始状态
        _on_emb_provider_change(emb_config.provider or "none")

        def on_save():
            try:
                new_llm_config = LLMConfig(
                    provider=provider_combo.get().strip(),
                    api_key=api_key_entry.get().strip(),
                    base_url=base_url_entry.get().strip(),
                    model_name=model_entry.get().strip(),
                    max_tokens=int(max_tokens_entry.get().strip()),
                    temperature=float(temp_entry.get().strip()),
                )

                new_emb_provider = emb_provider_combo.get().strip()
                new_emb_config = EmbeddingConfig(
                    provider=new_emb_provider,
                    api_key=emb_key_entry.get().strip(),
                    base_url=emb_url_entry.get().strip(),
                    model_name=emb_model_entry.get().strip(),
                )

                # 更新项目配置
                self._current_project.llm_config = new_llm_config
                self._current_project.embedding_config = new_emb_config

                # 重新创建管线
                llm = LLMAdapterFactory.create(new_llm_config)
                old_had_embedding = self.pipeline is not None and self.pipeline.embedding is not None

                if new_emb_provider == "none":
                    embedding = None
                else:
                    try:
                        embedding = EmbeddingAdapterFactory.create(new_emb_config)
                    except Exception:
                        embedding = self.pipeline.embedding if self.pipeline else None
                vectorstore = self.pipeline.vectorstore if (self.pipeline and embedding is not None) else (FAISSVectorStore() if embedding is not None else None)

                self.pipeline = NovelPipeline(
                    llm=llm,
                    embedding=embedding,
                    vectorstore=vectorstore,
                    on_progress=self._on_progress,
                )

                # 如果从"无 embedding"切换到"有 embedding"，补索引已有章节
                if embedding is not None and not old_had_embedding and self._data_store:
                    self.run_async(self._rebuild_vectorstore())

                self.log(f"配置已更新: {new_llm_config.provider} / {new_llm_config.model_name}")
                dialog.destroy()

            except Exception as e:
                self.log(f"更新配置失败: {e}")

        ctk.CTkButton(scroll_frame, text="保存配置", command=on_save, width=200,
                      height=40, fg_color=COLORS["success"]).pack(pady=(0, 10))

    async def _on_progress(self, message: str, progress: float) -> None:
        self.after(0, lambda: self.progress_bar.set(progress))
        self.after(0, lambda: self.progress_label.configure(text=message[:30] + "..." if len(message) > 30 else message))
        self.after(0, lambda: self.log(message))

    def _enable_step1(self) -> None:
        self.step1_btn.configure(state="normal")
        self.auto_generate_btn.configure(state="normal")
        self.export_btn.configure(state="normal")

    def _enable_step2(self) -> None:
        self.step2_btn.configure(state="normal")

    def _enable_step3(self) -> None:
        self.step3_btn.configure(state="normal")
        self.step4_btn.configure(state="normal")
        self.consistency_btn.configure(state="normal")

    def _disable_all_steps(self) -> None:
        self.step1_btn.configure(state="disabled")
        self.step2_btn.configure(state="disabled")
        self.step3_btn.configure(state="disabled")
        self.step4_btn.configure(state="disabled")
        self.consistency_btn.configure(state="disabled")
        self.auto_generate_btn.configure(state="disabled")
        self.export_btn.configure(state="disabled")

    def _set_generating_state(self, generating: bool) -> None:
        """设置生成状态，控制按钮启用/禁用"""
        self._is_generating = generating
        if generating:
            # 生成中禁用所有按钮
            self.step1_btn.configure(state="disabled")
            self.step2_btn.configure(state="disabled")
            self.step3_btn.configure(state="disabled")
            self.step4_btn.configure(state="disabled")
            self.auto_generate_btn.configure(state="disabled")
        else:
            # 恢复按钮状态根据当前阶段
            if self.pipeline:
                stage = self.pipeline.stage
                # 根据阶段启用对应按钮
                if stage in (PipelineStage.IDLE, PipelineStage.GENERATING_SETTINGS):
                    # 未完成设定，启用步骤1
                    self._enable_step1()
                elif stage in (PipelineStage.SETTINGS_DONE, PipelineStage.GENERATING_DIRECTORY):
                    # 已完成设定，启用步骤1和2
                    self._enable_step1()
                    self._enable_step2()
                elif stage in (PipelineStage.DIRECTORY_DONE, PipelineStage.CHAPTER_DONE,
                              PipelineStage.GENERATING_CHAPTER, PipelineStage.CHAPTER_DRAFT,
                              PipelineStage.FINALIZING):
                    # 已完成目录，启用所有步骤
                    self._enable_step1()
                    self._enable_step2()
                    self._enable_step3()

    def _run_step1(self) -> None:
        if not self.pipeline:
            self.log("错误: 请先创建项目")
            return
        self._set_generating_state(True)
        self.status_bar.configure(text="正在生成小说设定...")

        async def _generate():
            try:
                setting = await self.pipeline.generate_settings(
                    topic=self._topic,
                    genre=self._genre,
                    num_chapters=self._num_chapters,
                    word_count=self._word_count,
                    user_guidance=self._get_user_guidance(),
                )
                self._current_setting = setting

                # 保存设定到文件
                if self._data_store:
                    self._data_store.save_setting(setting)
                    self.log("设定已保存到文件")

                self.after(0, self._update_setting_display)
                self.after(0, self._enable_step2)
                self.after(0, lambda: self.status_bar.configure(text="设定生成完成"))
            except Exception as e:
                self.after(0, lambda e=e: self.log(f"生成设定失败: {e}"))
            finally:
                self.after(0, lambda: self._set_generating_state(False))

        self.run_async(_generate())

    def _update_setting_display(self) -> None:
        if not self._current_setting:
            return
        self.setting_textbox.delete("1.0", "end")

        self.setting_textbox.insert("end", "【核心种子】\n", "header")
        self.setting_textbox.insert("end", f"{self._current_setting.core_seed}\n\n")

        if self._current_setting.characters:
            self.setting_textbox.insert("end", "【角色设定】\n", "header")
            for char in self._current_setting.characters:
                self.setting_textbox.insert("end", f"\n● {char.name}\n")
                self.setting_textbox.insert("end", f"  背景: {char.background}\n")
                self.setting_textbox.insert("end", f"  性别: {char.gender}  年龄: {char.age}\n")
                if char.secret:
                    self.setting_textbox.insert("end", f"  秘密: {char.secret}\n")
                if char.arc:
                    self.setting_textbox.insert("end", f"  弧线: {char.arc}\n")

        if self._current_setting.world_building:
            wb = self._current_setting.world_building
            self.setting_textbox.insert("end", "\n【世界观】\n", "header")
            if wb.physical_dimension:
                self.setting_textbox.insert("end", f"\n物理维度:\n{wb.physical_dimension}\n")
            if wb.social_dimension:
                self.setting_textbox.insert("end", f"\n社会维度:\n{wb.social_dimension}\n")
            if wb.metaphor_dimension:
                self.setting_textbox.insert("end", f"\n隐喻维度:\n{wb.metaphor_dimension}\n")

        if self._current_setting.plot_architecture:
            pa = self._current_setting.plot_architecture
            self.setting_textbox.insert("end", "\n【情节架构】\n", "header")
            if pa.act_one:
                self.setting_textbox.insert("end", f"\n第一幕:\n{pa.act_one}\n")
            if pa.act_two:
                self.setting_textbox.insert("end", f"\n第二幕:\n{pa.act_two}\n")
            if pa.act_three:
                self.setting_textbox.insert("end", f"\n第三幕:\n{pa.act_three}\n")

    def _run_step2(self) -> None:
        if not self.pipeline:
            self.log("错误: 请先创建项目")
            return
        self._set_generating_state(True)
        self.status_bar.configure(text="正在生成章节目录...")

        async def _generate():
            try:
                directory = await self.pipeline.generate_directory(
                    num_chapters=self._num_chapters,
                    user_guidance=self._get_user_guidance(),
                )
                self._current_directory = directory

                # 保存目录到文件
                if self._data_store:
                    self._data_store.save_directory(directory)
                    self.log("目录已保存到文件")

                self.after(0, self._update_directory_display)
                self.after(0, self._enable_step3)
                self.after(0, lambda: self.status_bar.configure(text="目录生成完成"))
            except Exception as e:
                self.after(0, lambda e=e: self.log(f"生成目录失败: {e}"))
            finally:
                self.after(0, lambda: self._set_generating_state(False))

        self.run_async(_generate())

    def _update_directory_display(self) -> None:
        if not self._current_directory:
            return
        self.directory_textbox.delete("1.0", "end")
        chapter_names = []

        for entry in self._current_directory.entries:
            self.directory_textbox.insert("end", f"第{entry.number}章 - {entry.title}\n", "header")
            self.directory_textbox.insert("end", f"  定位: {entry.role}\n")
            self.directory_textbox.insert("end", f"  作用: {entry.purpose}\n")
            self.directory_textbox.insert("end", f"  悬念: {entry.suspense_level}  转折: {'★' * entry.twist_level}{'☆' * (5 - entry.twist_level)}\n")
            if entry.foreshadowing:
                self.directory_textbox.insert("end", f"  伏笔: {entry.foreshadowing}\n")
            self.directory_textbox.insert("end", f"  摘要: {entry.summary}\n\n")
            chapter_names.append(str(entry.number))

        self.chapter_dropdown.configure(values=chapter_names)
        if chapter_names:
            self.chapter_var.set(chapter_names[0])

    def _run_step3(self) -> None:
        if not self.pipeline:
            self.log("错误: 请先创建项目")
            return

        try:
            chapter_num = int(self.chapter_var.get())
        except ValueError:
            self.log("错误: 请选择有效的章节")
            return

        self._set_generating_state(True)
        self.status_bar.configure(text=f"正在生成第{chapter_num}章...")

        async def _generate():
            try:
                draft = await self.pipeline.generate_chapter_draft(
                    chapter_num=chapter_num,
                    user_guidance=self._get_user_guidance(),
                )
                with self._chapters_lock:
                    self._chapters[chapter_num] = draft.content

                # 保存章节到文件
                if self._data_store:
                    self._data_store.save_chapter(chapter_num, draft.content)
                    self.log(f"第{chapter_num}章已保存到文件")

                self.after(0, lambda: self._update_editor_display(draft.content))
                self.after(0, lambda: self.status_bar.configure(text=f"第{chapter_num}章草稿完成"))
            except Exception as e:
                self.after(0, lambda e=e: self.log(f"生成章节失败: {e}"))
            finally:
                self.after(0, lambda: self._set_generating_state(False))

        self.run_async(_generate())

    def _update_editor_display(self, content: str) -> None:
        self.editor_textbox.delete("1.0", "end")
        self.editor_textbox.insert("1.0", content)
        self._on_editor_change()
        self.tab_view.set("章节编辑")

    def _run_step4(self) -> None:
        if not self.pipeline:
            self.log("错误: 请先创建项目")
            return

        try:
            chapter_num = int(self.chapter_var.get())
        except ValueError:
            self.log("错误: 请选择有效的章节")
            return

        content = self.editor_textbox.get("1.0", "end-1c")
        if not content.strip():
            self.log("错误: 章节内容为空")
            return

        draft = ChapterDraft(
            number=chapter_num,
            title=f"第{chapter_num}章",
            content=content,
            word_count=len(content),
        )

        self._set_generating_state(True)
        self.status_bar.configure(text=f"正在定稿第{chapter_num}章...")

        async def _finalize():
            try:
                await self.pipeline.finalize_chapter(chapter_num, draft)
                self.after(0, lambda: self.status_bar.configure(text=f"第{chapter_num}章定稿完成"))
                self.after(0, lambda: self.log(f"第{chapter_num}章已定稿，状态已更新"))
                self.after(0, self._update_state_display)
            except Exception as e:
                self.after(0, lambda e=e: self.log(f"定稿失败: {e}"))
            finally:
                self.after(0, lambda: self._set_generating_state(False))

        self.run_async(_finalize())

    def _update_state_display(self) -> None:
        if not self.pipeline or not self.pipeline.state_manager:
            return
        state = self.pipeline.state_manager.state
        self.state_textbox.delete("1.0", "end")

        self.state_textbox.insert("end", "【全局摘要】\n", "header")
        self.state_textbox.insert("end", f"{state.global_summary or '暂无'}\n\n")

        if state.characters:
            self.state_textbox.insert("end", "【角色状态】\n", "header")
            for name, char in state.characters.items():
                self.state_textbox.insert("end", f"\n● {name}\n")
                if char.raw_text:
                    self.state_textbox.insert("end", f"{char.raw_text}\n")
                else:
                    self.state_textbox.insert("end", "  （暂无状态信息）\n")

    def _auto_generate_all(self) -> None:
        if not self.pipeline or not self._current_directory:
            self.log("错误: 请先生成设定和目录")
            return

        self._set_generating_state(True)
        self.status_bar.configure(text="正在自动生成全部章节...")

        async def _generate_all():
            try:
                for entry in self._current_directory.entries:
                    chapter_num = entry.number

                    # 跳过已生成并保存的章节
                    if self._data_store and self._data_store.has_chapter(chapter_num):
                        self.after(0, lambda n=chapter_num: self.log(f"第{n}章已存在，跳过"))
                        continue

                    self.after(0, lambda n=chapter_num: self.chapter_var.set(str(n)))
                    self.after(0, lambda n=chapter_num: self.log(f"开始生成第{n}章..."))

                    draft = await self.pipeline.generate_chapter_draft(
                        chapter_num=chapter_num,
                        user_guidance=self._get_user_guidance(),
                    )

                    with self._chapters_lock:
                        self._chapters[chapter_num] = draft.content

                    self.after(0, lambda c=draft.content: self._update_editor_display(c))

                    # 自动定稿
                    await self.pipeline.finalize_chapter(chapter_num, draft)
                    self.after(0, lambda n=chapter_num: self.log(f"第{n}章已定稿"))

                self.after(0, lambda: self.log("全部章节生成完成！"))
                self.after(0, lambda: self.status_bar.configure(text="全部章节生成完成"))
                self.after(0, self._update_state_display)
            except Exception as e:
                self.after(0, lambda e=e: self.log(f"自动生成失败: {e}"))
            finally:
                self.after(0, lambda: self._set_generating_state(False))

        self.run_async(_generate_all())

    def _show_export_dialog(self) -> None:
        if not self._chapters:
            self.log("错误: 没有可导出的章节")
            return

        dialog = ctk.CTkToplevel(self)
        dialog.title("导出小说")
        dialog.geometry("400x350")
        dialog.transient(self)
        dialog.grab_set()

        ctk.CTkLabel(dialog, text="导出格式:", font=FONTS["body"]).pack(pady=(20, 5), padx=20, anchor="w")
        format_var = ctk.StringVar(value="txt")
        ctk.CTkRadioButton(dialog, text="TXT 文本文件", variable=format_var, value="txt").pack(pady=2, padx=40, anchor="w")
        ctk.CTkRadioButton(dialog, text="EPUB 电子书", variable=format_var, value="epub").pack(pady=2, padx=40, anchor="w")
        ctk.CTkRadioButton(dialog, text="PDF 文档", variable=format_var, value="pdf").pack(pady=2, padx=40, anchor="w")

        ctk.CTkLabel(dialog, text="保存路径:", font=FONTS["body"]).pack(pady=(20, 5), padx=20, anchor="w")
        path_entry = ctk.CTkEntry(dialog, width=360)
        path_entry.insert(0, "output/novel")
        path_entry.pack(pady=(0, 20), padx=20)

        def do_export():
            fmt = format_var.get()
            path = path_entry.get().strip()
            exporter = NovelExporter()
            chapters = {}
            with self._chapters_lock:
                for num, content in self._chapters.items():
                    title = ""
                    if self._current_directory:
                        for e in self._current_directory.entries:
                            if e.number == num:
                                title = e.title
                                break
                    chapters[num] = (title, content)

            try:
                if fmt == "txt":
                    exporter.export_txt(chapters, self._topic, f"{path}.txt")
                elif fmt == "epub":
                    exporter.export_epub(chapters, self._topic, "作者", f"{path}.epub")
                elif fmt == "pdf":
                    exporter.export_pdf(chapters, self._topic, f"{path}.pdf")
                self.log(f"导出成功: {path}.{fmt}")
                dialog.destroy()
            except Exception as e:
                self.log(f"导出失败: {e}")

        ctk.CTkButton(dialog, text="导出", command=do_export, width=200,
                      fg_color=COLORS["success"]).pack(pady=(0, 20))

    def _run_consistency_check(self) -> None:
        if not self.pipeline:
            self.log("错误: 请先创建项目")
            return

        try:
            chapter_num = int(self.chapter_var.get())
        except ValueError:
            self.log("错误: 请选择有效的章节")
            return

        self.consistency_btn.configure(state="disabled")

        async def _check():
            try:
                report = await self.pipeline.check_consistency(chapter_num)
                if report.passed:
                    self.after(0, lambda: self.log("一致性检查通过，未发现问题"))
                else:
                    for issue in report.issues:
                        self.after(0, lambda i=issue: self.log(f"[{i.severity}] {i.category}: {i.description}"))
                self.after(0, lambda: self.consistency_btn.configure(state="normal"))
            except Exception as e:
                self.after(0, lambda e=e: self.log(f"一致性检查失败: {e}"))
                self.after(0, lambda: self.consistency_btn.configure(state="normal"))

        self.run_async(_check())

    def _save_chapter(self) -> None:
        try:
            chapter_num = int(self.chapter_var.get())
        except ValueError:
            return
        content = self.editor_textbox.get("1.0", "end-1c")
        with self._chapters_lock:
            self._chapters[chapter_num] = content

        # 保存到文件
        if self._data_store:
            self._data_store.save_chapter(chapter_num, content)

        self.log(f"第{chapter_num}章已保存，字数: {len(content)}")

    def _clear_editor(self) -> None:
        content = self.editor_textbox.get("1.0", "end-1c")
        if not content.strip():
            return  # 已经为空，无需确认

        dialog = ctk.CTkToplevel(self)
        dialog.title("确认清空")
        dialog.geometry("300x130")
        dialog.transient(self)
        dialog.grab_set()

        ctk.CTkLabel(dialog, text="确定要清空编辑器内容吗？\n未保存的内容将丢失。",
                     font=FONTS["body"], justify="center").pack(pady=(20, 15))

        btn_frame = ctk.CTkFrame(dialog, fg_color="transparent")
        btn_frame.pack(pady=(0, 15))

        def on_confirm():
            dialog.destroy()
            self.editor_textbox.delete("1.0", "end")
            self.word_count_label.configure(text="字数: 0")

        ctk.CTkButton(btn_frame, text="取消", command=dialog.destroy,
                      width=80).pack(side="left", padx=10)
        ctk.CTkButton(btn_frame, text="清空", command=on_confirm,
                      width=80, fg_color=COLORS["danger"]).pack(side="left", padx=10)

    def log(self, message: str) -> None:
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.log_textbox.configure(state="normal")
        self.log_textbox.insert("end", f"[{timestamp}] {message}\n")
        self.log_textbox.see("end")
        self.log_textbox.configure(state="disabled")

    def destroy(self) -> None:
        # 关闭数据库连接
        if hasattr(self, 'project_manager') and self.project_manager._storage:
            try:
                self.run_async(self.project_manager.close())
            except Exception:
                pass
        # 停止事件循环
        self._loop.call_soon_threadsafe(self._loop.stop)
        super().destroy()
