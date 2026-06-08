import pytest
from unittest.mock import MagicMock, patch, PropertyMock
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class MockCTkButton:
    def __init__(self, *args, **kwargs):
        self.text = kwargs.get("text", "")
        self.command = kwargs.get("command")
        self.state = kwargs.get("state", "normal")
        self.width = kwargs.get("width", 140)
        self.height = kwargs.get("height", 28)
        self.fg_color = kwargs.get("fg_color")
        self._pack_kwargs = {}

    def pack(self, **kwargs):
        self._pack_kwargs = kwargs
        return self

    def configure(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)
        return self

    def cget(self, key):
        return getattr(self, key, None)


class MockCTkEntry:
    def __init__(self, *args, **kwargs):
        self._value = ""
        self.width = kwargs.get("width", 140)
        self.show = kwargs.get("show")

    def get(self):
        return self._value

    def insert(self, index, value):
        self._value = value

    def pack(self, **kwargs):
        return self

    def grid(self, **kwargs):
        return self


class MockCTkTextbox:
    def __init__(self, *args, **kwargs):
        self._content = ""
        self.height = kwargs.get("height")

    def get(self, start, end):
        return self._content

    def insert(self, index, content):
        self._content += content

    def delete(self, start, end):
        self._content = ""

    def see(self, position):
        pass

    def configure(self, **kwargs):
        pass

    def pack(self, **kwargs):
        return self

    def grid(self, **kwargs):
        return self

    def bind(self, event, callback):
        pass


class MockCTkComboBox:
    def __init__(self, *args, **kwargs):
        self._value = kwargs.get("values", [""])[0] if kwargs.get("values") else ""
        self.values = kwargs.get("values", [])
        self.width = kwargs.get("width", 140)

    def get(self):
        return self._value

    def set(self, value):
        self._value = value

    def pack(self, **kwargs):
        return self


class MockCTkOptionMenu:
    def __init__(self, *args, **kwargs):
        self._value = ""
        self.values = kwargs.get("values", [])
        self.width = kwargs.get("width", 140)
        self.command = kwargs.get("command")
        self.variable = kwargs.get("variable")

    def get(self):
        return self._value

    def set(self, value):
        self._value = value

    def configure(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)

    def pack(self, **kwargs):
        return self


class MockCTkLabel:
    def __init__(self, *args, **kwargs):
        self.text = kwargs.get("text", "")
        self.text_color = kwargs.get("text_color")
        self.font = kwargs.get("font")
        self.anchor = kwargs.get("anchor")

    def configure(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)

    def pack(self, **kwargs):
        return self

    def grid(self, **kwargs):
        return self


class MockCTkFrame:
    def __init__(self, *args, **kwargs):
        self.fg_color = kwargs.get("fg_color")
        self.width = kwargs.get("width")
        self.height = kwargs.get("height")

    def pack(self, **kwargs):
        return self

    def pack_forget(self):
        return self

    def grid(self, **kwargs):
        return self

    def grid_columnconfigure(self, *args, **kwargs):
        pass

    def grid_rowconfigure(self, *args, **kwargs):
        pass


class MockCTkToplevel:
    def __init__(self, *args, **kwargs):
        self.title_text = ""
        self.geometry_str = ""
        self.transient_parent = None
        self.grab_set_called = False

    def title(self, text):
        self.title_text = text

    def geometry(self, geo):
        self.geometry_str = geo

    def transient(self, parent):
        self.transient_parent = parent

    def grab_set(self):
        self.grab_set_called = True

    def destroy(self):
        pass


class MockCTkTabview:
    def __init__(self, *args, **kwargs):
        self._tabs = {}

    def add(self, name):
        self._tabs[name] = MockCTkFrame()

    def tab(self, name):
        return self._tabs.get(name, MockCTkFrame())

    def set(self, name):
        pass

    def grid(self, **kwargs):
        return self


class MockCTkProgressBar:
    def __init__(self, *args, **kwargs):
        self._value = 0

    def set(self, value):
        self._value = value

    def pack(self, **kwargs):
        return self


class MockCTkRadioButton:
    def __init__(self, *args, **kwargs):
        self.text = kwargs.get("text", "")
        self.variable = kwargs.get("variable")
        self.value = kwargs.get("value")

    def pack(self, **kwargs):
        return self


class MockStringVar:
    def __init__(self, value=""):
        self._value = value

    def get(self):
        return self._value

    def set(self, value):
        self._value = value


@pytest.fixture
def mock_ctk(monkeypatch):
    import customtkinter as ctk

    monkeypatch.setattr(ctk, "CTkButton", MockCTkButton)
    monkeypatch.setattr(ctk, "CTkEntry", MockCTkEntry)
    monkeypatch.setattr(ctk, "CTkTextbox", MockCTkTextbox)
    monkeypatch.setattr(ctk, "CTkComboBox", MockCTkComboBox)
    monkeypatch.setattr(ctk, "CTkOptionMenu", MockCTkOptionMenu)
    monkeypatch.setattr(ctk, "CTkLabel", MockCTkLabel)
    monkeypatch.setattr(ctk, "CTkFrame", MockCTkFrame)
    monkeypatch.setattr(ctk, "CTkToplevel", MockCTkToplevel)
    monkeypatch.setattr(ctk, "CTkTabview", MockCTkTabview)
    monkeypatch.setattr(ctk, "CTkProgressBar", MockCTkProgressBar)
    monkeypatch.setattr(ctk, "CTkRadioButton", MockCTkRadioButton)
    monkeypatch.setattr(ctk, "StringVar", MockStringVar)
    monkeypatch.setattr(ctk, "CTkScrollableFrame", MockCTkFrame)
    return ctk


def make_app():
    """Create a NovelGeneratorApp with mocked tkinter root."""
    from src.ui.app import NovelGeneratorApp

    with patch.object(NovelGeneratorApp, "__init__", lambda self: None):
        app = NovelGeneratorApp.__new__(NovelGeneratorApp)
        app._loop = MagicMock()
        app.project_manager = MagicMock()
        app._current_project = None
        app.pipeline = None
        app._chapters = {}
        app._chapters_lock = MagicMock()
        app._is_generating = False
        app._current_setting = None
        app._current_directory = None
        app._topic = ""
        app._genre = ""
        app._num_chapters = 10
        app._word_count = 3000
        app.run_async = MagicMock()
        app.log = MagicMock()
        app.grid_columnconfigure = MagicMock()
        app.grid_rowconfigure = MagicMock()
        return app


def setup_sidebar_widgets(app, mock_ctk):
    """Set up sidebar widget mocks on the app."""
    app.project_var = MockStringVar()
    app.project_dropdown = MockCTkOptionMenu()
    app.project_info_label = MockCTkLabel()
    app.chapter_var = MockStringVar()
    app.chapter_dropdown = MockCTkOptionMenu()
    app.guidance_textbox = MockCTkTextbox()
    app.progress_bar = MockCTkProgressBar()
    app.progress_label = MockCTkLabel()


class TestNewProjectDialog:
    def test_dialog_has_sufficient_height(self, mock_ctk):
        app = make_app()
        captured_dialog = None

        def mock_toplevel(*args, **kwargs):
            nonlocal captured_dialog
            captured_dialog = MockCTkToplevel(*args, **kwargs)
            return captured_dialog

        mock_ctk.CTkToplevel = mock_toplevel
        app._show_new_project_dialog()

        assert captured_dialog is not None
        assert "900" in captured_dialog.geometry_str

    def test_dialog_has_confirm_button(self, mock_ctk):
        app = make_app()

        buttons = []
        original_button = MockCTkButton

        def tracking_button(*args, **kwargs):
            btn = original_button(*args, **kwargs)
            buttons.append(btn)
            return btn

        mock_ctk.CTkButton = tracking_button
        app._show_new_project_dialog()

        create_buttons = [b for b in buttons if b.text == "创建项目"]
        assert len(create_buttons) == 1
        assert create_buttons[0].command is not None
        assert create_buttons[0].width == 200
        assert create_buttons[0].height == 40

    def test_dialog_is_modal(self, mock_ctk):
        app = make_app()
        captured_dialog = None

        def mock_toplevel(*args, **kwargs):
            nonlocal captured_dialog
            captured_dialog = MockCTkToplevel(*args, **kwargs)
            return captured_dialog

        mock_ctk.CTkToplevel = mock_toplevel
        app._show_new_project_dialog()

        assert captured_dialog.transient_parent is not None
        assert captured_dialog.grab_set_called is True


class TestCreateProjectValidation:
    def test_empty_name_shows_error(self, mock_ctk):
        app = make_app()

        on_create_func = None
        original_button = MockCTkButton

        def capture_button(*args, **kwargs):
            btn = original_button(*args, **kwargs)
            nonlocal on_create_func
            if kwargs.get("text") == "创建项目":
                on_create_func = kwargs.get("command")
            return btn

        mock_ctk.CTkButton = capture_button
        app._show_new_project_dialog()

        assert on_create_func is not None
        app.log.reset_mock()
        on_create_func()

        app.log.assert_called()
        error_calls = [c for c in app.log.call_args_list if "不能为空" in str(c)]
        assert len(error_calls) > 0

    def test_valid_input_calls_create(self, mock_ctk):
        app = make_app()
        app._create_project = MagicMock()

        on_create_func = None
        original_button = MockCTkButton

        def capture_button(*args, **kwargs):
            btn = original_button(*args, **kwargs)
            nonlocal on_create_func
            if kwargs.get("text") == "创建项目":
                on_create_func = kwargs.get("command")
            return btn

        original_entry = MockCTkEntry
        entries_captured = []

        def capture_entry(*args, **kwargs):
            e = original_entry(*args, **kwargs)
            entries_captured.append(e)
            return e

        original_textbox = MockCTkTextbox
        textboxes_captured = []

        def capture_textbox(*args, **kwargs):
            tb = original_textbox(*args, **kwargs)
            textboxes_captured.append(tb)
            return tb

        mock_ctk.CTkButton = capture_button
        mock_ctk.CTkEntry = capture_entry
        mock_ctk.CTkTextbox = capture_textbox

        app._show_new_project_dialog()

        if entries_captured:
            entries_captured[0]._value = "test_project"
        if textboxes_captured:
            textboxes_captured[0]._content = "test topic content"

        app.log.reset_mock()
        app.run_async.reset_mock()
        on_create_func()

        app.run_async.assert_called_once()


class TestStepButtons:
    def test_step_buttons_created_in_sidebar(self, mock_ctk):
        app = make_app()
        setup_sidebar_widgets(app, mock_ctk)

        buttons = []
        original_button = MockCTkButton

        def tracking_button(*args, **kwargs):
            btn = original_button(*args, **kwargs)
            buttons.append(btn)
            return btn

        mock_ctk.CTkButton = tracking_button

        app._create_ui = MagicMock()
        app._create_sidebar()

        step1 = [b for b in buttons if "生成小说设定" in b.text]
        step2 = [b for b in buttons if "生成章节目录" in b.text]
        step3 = [b for b in buttons if "生成当前章节" in b.text]
        step4 = [b for b in buttons if "定稿当前章节" in b.text]

        assert len(step1) == 1
        assert len(step2) == 1
        assert len(step3) == 1
        assert len(step4) == 1

        assert step1[0].state == "disabled"
        assert step2[0].state == "disabled"
        assert step3[0].state == "disabled"
        assert step4[0].state == "disabled"

    def test_auto_generate_button_created(self, mock_ctk):
        app = make_app()
        setup_sidebar_widgets(app, mock_ctk)

        buttons = []
        original_button = MockCTkButton

        def tracking_button(*args, **kwargs):
            btn = original_button(*args, **kwargs)
            buttons.append(btn)
            return btn

        mock_ctk.CTkButton = tracking_button

        app._create_ui = MagicMock()
        app._create_sidebar()

        auto_btns = [b for b in buttons if "自动生成全部" in b.text]
        assert len(auto_btns) == 1
        assert auto_btns[0].state == "disabled"

    def test_export_button_created(self, mock_ctk):
        app = make_app()
        setup_sidebar_widgets(app, mock_ctk)

        buttons = []
        original_button = MockCTkButton

        def tracking_button(*args, **kwargs):
            btn = original_button(*args, **kwargs)
            buttons.append(btn)
            return btn

        mock_ctk.CTkButton = tracking_button

        app._create_ui = MagicMock()
        app._create_sidebar()

        export_btns = [b for b in buttons if "导出小说" in b.text]
        assert len(export_btns) == 1
        assert export_btns[0].state == "disabled"

    def test_consistency_button_created(self, mock_ctk):
        app = make_app()
        setup_sidebar_widgets(app, mock_ctk)

        buttons = []
        original_button = MockCTkButton

        def tracking_button(*args, **kwargs):
            btn = original_button(*args, **kwargs)
            buttons.append(btn)
            return btn

        mock_ctk.CTkButton = tracking_button

        app._create_ui = MagicMock()
        app._create_sidebar()

        consistency_btns = [b for b in buttons if "一致性检查" in b.text]
        assert len(consistency_btns) == 1
        assert consistency_btns[0].state == "disabled"


class TestStepButtonEnabling:
    def test_enable_step1_enables_correct_buttons(self, mock_ctk):
        app = make_app()

        app.step1_btn = MockCTkButton(state="disabled")
        app.step2_btn = MockCTkButton(state="disabled")
        app.step3_btn = MockCTkButton(state="disabled")
        app.step4_btn = MockCTkButton(state="disabled")
        app.auto_generate_btn = MockCTkButton(state="disabled")
        app.export_btn = MockCTkButton(state="disabled")
        app.consistency_btn = MockCTkButton(state="disabled")

        app._enable_step1()

        assert app.step1_btn.state == "normal"
        assert app.auto_generate_btn.state == "normal"
        assert app.export_btn.state == "normal"

    def test_enable_step2_enables_step2(self, mock_ctk):
        app = make_app()

        app.step1_btn = MockCTkButton(state="normal")
        app.step2_btn = MockCTkButton(state="disabled")
        app.step3_btn = MockCTkButton(state="disabled")
        app.step4_btn = MockCTkButton(state="disabled")
        app.auto_generate_btn = MockCTkButton(state="normal")
        app.export_btn = MockCTkButton(state="normal")
        app.consistency_btn = MockCTkButton(state="disabled")

        app._enable_step2()

        assert app.step2_btn.state == "normal"

    def test_enable_step3_enables_correct_buttons(self, mock_ctk):
        app = make_app()

        app.step1_btn = MockCTkButton(state="normal")
        app.step2_btn = MockCTkButton(state="normal")
        app.step3_btn = MockCTkButton(state="disabled")
        app.step4_btn = MockCTkButton(state="disabled")
        app.auto_generate_btn = MockCTkButton(state="normal")
        app.export_btn = MockCTkButton(state="normal")
        app.consistency_btn = MockCTkButton(state="disabled")

        app._enable_step3()

        assert app.step3_btn.state == "normal"
        assert app.step4_btn.state == "normal"
        assert app.consistency_btn.state == "normal"

    def test_disable_all_steps(self, mock_ctk):
        app = make_app()

        app.step1_btn = MockCTkButton(state="normal")
        app.step2_btn = MockCTkButton(state="normal")
        app.step3_btn = MockCTkButton(state="normal")
        app.step4_btn = MockCTkButton(state="normal")
        app.auto_generate_btn = MockCTkButton(state="normal")
        app.export_btn = MockCTkButton(state="normal")
        app.consistency_btn = MockCTkButton(state="normal")

        app._disable_all_steps()

        assert app.step1_btn.state == "disabled"
        assert app.step2_btn.state == "disabled"
        assert app.step3_btn.state == "disabled"
        assert app.step4_btn.state == "disabled"
        assert app.auto_generate_btn.state == "disabled"
        assert app.export_btn.state == "disabled"
        assert app.consistency_btn.state == "disabled"


class TestExportDialog:
    def test_export_dialog_has_sufficient_height(self, mock_ctk):
        app = make_app()
        app._chapters = {1: "content"}

        captured_dialog = None

        def mock_toplevel(*args, **kwargs):
            nonlocal captured_dialog
            captured_dialog = MockCTkToplevel(*args, **kwargs)
            return captured_dialog

        mock_ctk.CTkToplevel = mock_toplevel
        app._show_export_dialog()

        assert captured_dialog is not None
        assert "350" in captured_dialog.geometry_str

    def test_export_dialog_has_export_button(self, mock_ctk):
        app = make_app()
        app._chapters = {1: "content"}

        buttons = []
        original_button = MockCTkButton

        def tracking_button(*args, **kwargs):
            btn = original_button(*args, **kwargs)
            buttons.append(btn)
            return btn

        mock_ctk.CTkButton = tracking_button
        app._show_export_dialog()

        export_buttons = [b for b in buttons if b.text == "导出"]
        assert len(export_buttons) == 1

    def test_export_without_chapters_shows_error(self, mock_ctk):
        app = make_app()
        app._chapters = {}

        app._show_export_dialog()

        app.log.assert_called()
        error_calls = [c for c in app.log.call_args_list if "没有可导出" in str(c)]
        assert len(error_calls) > 0


class TestRunStepWithoutPipeline:
    def test_step1_without_pipeline_shows_error(self, mock_ctk):
        app = make_app()
        app.pipeline = None

        app._run_step1()

        app.log.assert_called()
        error_calls = [c for c in app.log.call_args_list if "请先创建项目" in str(c)]
        assert len(error_calls) > 0

    def test_step2_without_pipeline_shows_error(self, mock_ctk):
        app = make_app()
        app.pipeline = None

        app._run_step2()

        app.log.assert_called()
        error_calls = [c for c in app.log.call_args_list if "请先创建项目" in str(c)]
        assert len(error_calls) > 0

    def test_step3_without_pipeline_shows_error(self, mock_ctk):
        app = make_app()
        app.pipeline = None

        app._run_step3()

        app.log.assert_called()
        error_calls = [c for c in app.log.call_args_list if "请先创建项目" in str(c)]
        assert len(error_calls) > 0

    def test_step4_without_pipeline_shows_error(self, mock_ctk):
        app = make_app()
        app.pipeline = None

        app._run_step4()

        app.log.assert_called()
        error_calls = [c for c in app.log.call_args_list if "请先创建项目" in str(c)]
        assert len(error_calls) > 0


class TestAutoGenerateWithoutRequirements:
    def test_auto_generate_without_pipeline_shows_error(self, mock_ctk):
        app = make_app()
        app.pipeline = None
        app._current_directory = None

        app._auto_generate_all()

        app.log.assert_called()
        error_calls = [c for c in app.log.call_args_list if "请先生成设定和目录" in str(c)]
        assert len(error_calls) > 0


class TestConsistencyCheck:
    def test_consistency_without_pipeline_shows_error(self, mock_ctk):
        app = make_app()
        app.pipeline = None

        app._run_consistency_check()

        app.log.assert_called()
        error_calls = [c for c in app.log.call_args_list if "请先创建项目" in str(c)]
        assert len(error_calls) > 0


class TestDeleteProject:
    def test_delete_without_project_shows_error(self, mock_ctk):
        app = make_app()
        app._current_project = None

        app._delete_current_project()

        app.log.assert_called()
        error_calls = [c for c in app.log.call_args_list if "没有选中的项目" in str(c)]
        assert len(error_calls) > 0


class TestLogFunction:
    def test_log_adds_timestamp(self, mock_ctk):
        app = make_app()

        app.log_textbox = MockCTkTextbox()
        # Remove the mock on log so we test the real method
        del app.log

        app.log("测试消息")

        assert "[" in app.log_textbox._content
        assert "]" in app.log_textbox._content
        assert "测试消息" in app.log_textbox._content


class TestSaveChapter:
    def test_save_chapter_stores_content(self, mock_ctk):
        app = make_app()

        app.chapter_var = MockStringVar("1")
        app.editor_textbox = MockCTkTextbox()
        app.editor_textbox._content = "test content"
        app._chapters = {}
        app._data_store = None  # 没有数据存储时跳过文件保存

        app._save_chapter()

        assert 1 in app._chapters
        assert app._chapters[1] == "test content"


class TestClearEditor:
    def test_clear_editor_shows_confirmation(self, mock_ctk):
        """清空编辑器时，有内容会弹确认框"""
        app = make_app()

        app.editor_textbox = MockCTkTextbox()
        app.editor_textbox._content = "some content"
        app.word_count_label = MockCTkLabel()

        # _clear_editor 现在会尝试创建 CTkToplevel 确认对话框
        # 在 mock 环境下会创建 mock dialog，不会真正清空
        app._clear_editor()

        # 内容应该还在（需要用户确认后才清空）
        assert app.editor_textbox._content == "some content"

    def test_clear_editor_skips_when_empty(self, mock_ctk):
        """编辑器为空时不会弹确认框，直接返回"""
        app = make_app()

        app.editor_textbox = MockCTkTextbox()
        app.editor_textbox._content = ""
        app.word_count_label = MockCTkLabel()

        app._clear_editor()

        assert app.editor_textbox._content == ""


class TestProjectInfoDisplay:
    def test_update_project_info_display(self, mock_ctk):
        app = make_app()

        app._topic = "测试主题"
        app._genre = "奇幻"
        app._num_chapters = 10
        app._word_count = 3000
        app.project_info_label = MockCTkLabel()

        app._update_project_info_display()

        assert "测试主题" in app.project_info_label.text
        assert "奇幻" in app.project_info_label.text
        assert "10" in app.project_info_label.text
        assert "3000" in app.project_info_label.text


class TestNewProjectDialogContent:
    def test_dialog_contains_all_required_fields(self, mock_ctk):
        app = make_app()

        labels = []
        original_label = MockCTkLabel

        def tracking_label(*args, **kwargs):
            lbl = original_label(*args, **kwargs)
            labels.append(kwargs.get("text", ""))
            return lbl

        mock_ctk.CTkLabel = tracking_label

        app._show_new_project_dialog()

        assert "项目名称:" in labels
        assert "小说主题:" in labels
        assert "小说类型:" in labels
        assert "章节数:" in labels
        assert "每章字数:" in labels
        assert "LLM 提供商:" in labels
        assert "API Key:" in labels
        assert "Base URL:" in labels
        assert "模型名称:" in labels


class TestLambdaClosureFix:
    def test_lambda_captures_exception_variable(self):
        lambdas = []
        for i in range(3):
            try:
                if i == 0:
                    raise ValueError("test error 0")
                elif i == 1:
                    raise TypeError("test error 1")
                else:
                    raise RuntimeError("test error 2")
            except Exception as e:
                lambdas.append(lambda e=e: str(e))

        assert lambdas[0]() == "test error 0"
        assert lambdas[1]() == "test error 1"
        assert lambdas[2]() == "test error 2"

    def test_app_source_uses_default_params_for_exceptions(self):
        import inspect
        import re
        from src.ui.app import NovelGeneratorApp

        source = inspect.getsource(NovelGeneratorApp)
        lines = source.split('\n')

        for i, line in enumerate(lines):
            stripped = line.strip()
            if 'except Exception as e:' in stripped:
                for j in range(i + 1, min(i + 5, len(lines))):
                    next_line = lines[j].strip()
                    if ('lambda:' in next_line and
                        ('{e}' in next_line or 'f"' in next_line) and
                        'self.after' in next_line and
                        'e=e' not in next_line):
                        pytest.fail(
                            f"Line {j+1}: lambda captures exception 'e' without default param: {next_line}"
                        )
