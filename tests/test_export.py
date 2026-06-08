import tempfile
from pathlib import Path

from src.project.export import NovelExporter


def test_export_txt():
    exporter = NovelExporter()
    chapters = {
        1: ("The Beginning", "It was a dark and stormy night."),
        2: ("The Middle", "The hero ventured forth."),
        3: ("The End", "And they lived happily ever after."),
    }

    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = str(Path(tmpdir, "novel.txt"))
        exporter.export_txt(chapters, "My Novel", output_path)

        assert Path(output_path).exists()
        content = Path(output_path).read_text(encoding="utf-8")

        assert "My Novel" in content
        assert "Chapter 1: The Beginning" in content
        assert "It was a dark and stormy night." in content
        assert "Chapter 2: The Middle" in content
        assert "The hero ventured forth." in content
        assert "Chapter 3: The End" in content
        assert "And they lived happily ever after." in content


def test_export_epub():
    exporter = NovelExporter()
    chapters = {
        1: ("Chapter One", "First chapter content."),
        2: ("Chapter Two", "Second chapter content."),
    }

    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = str(Path(tmpdir, "novel.epub"))
        exporter.export_epub(chapters, "Test Book", "Author Name", output_path)

        assert Path(output_path).exists()
        assert Path(output_path).stat().st_size > 0


def test_export_pdf():
    exporter = NovelExporter()
    chapters = {
        1: ("Intro", "This is the introduction."),
        2: ("Body", "This is the body text."),
    }

    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = str(Path(tmpdir, "novel.pdf"))
        exporter.export_pdf(chapters, "PDF Novel", output_path)

        assert Path(output_path).exists()
        assert Path(output_path).stat().st_size > 0
