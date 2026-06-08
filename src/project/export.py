# -*- coding: utf-8 -*-
"""
小说导出
========
支持 TXT、EPUB、PDF 格式导出
"""

import html
import os
from pathlib import Path

from ebooklib import epub
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer


def _register_cjk_font() -> str:
    """注册 CJK 字体，返回字体名。
    优先尝试系统字体（Windows 微软雅黑），回退到 reportlab 内置 CID 字体。
    """
    font_name = "STSong-Light"  # reportlab 内置 CID 字体，始终可用
    try:
        # reportlab 内置的宋体 CID 字体
        pdfmetrics.registerFont(UnicodeCIDFont(font_name))
    except Exception:
        # 如果 CID 字体也不可用，使用默认（可能无法渲染中文）
        font_name = "Helvetica"
    return font_name


class NovelExporter:
    def export_txt(
        self,
        chapters: dict[int, tuple[str, str]],
        title: str,
        output_path: str,
    ) -> None:
        """导出为 TXT 文本文件"""
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        lines = [title, "=" * len(title), ""]
        for ch_num in sorted(chapters):
            ch_title, content = chapters[ch_num]
            lines.append(f"Chapter {ch_num}: {ch_title}")
            lines.append("-" * 40)
            lines.append(content)
            lines.append("")
        Path(output_path).write_text("\n".join(lines), encoding="utf-8")

    def export_epub(
        self,
        chapters: dict[int, tuple[str, str]],
        title: str,
        author: str,
        output_path: str,
    ) -> None:
        """导出为 EPUB 电子书"""
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        book = epub.EpubBook()
        book.set_identifier(f"novel-{title.lower().replace(' ', '-')}")
        book.set_title(title)
        book.set_language("zh")
        book.add_author(author)

        epub_chapters = []
        for ch_num in sorted(chapters):
            ch_title, content = chapters[ch_num]
            ch = epub.EpubHtml(
                title=ch_title,
                file_name=f"chap_{ch_num}.xhtml",
                lang="zh",
            )
            escaped_content = html.escape(content)
            escaped_title = html.escape(ch_title)
            ch.content = (
                f"<h1>Chapter {ch_num}: {escaped_title}</h1>"
                f"<p>{escaped_content.replace(chr(10), '</p><p>')}</p>"
            )
            book.add_item(ch)
            epub_chapters.append(ch)

        book.toc = epub_chapters
        book.add_item(epub.EpubNcx())
        book.add_item(epub.EpubNav())
        book.spine = ["nav"] + epub_chapters
        epub.write_epub(output_path, book)

    def export_pdf(
        self,
        chapters: dict[int, tuple[str, str]],
        title: str,
        output_path: str,
    ) -> None:
        """导出为 PDF 文档（支持中文）"""
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        font_name = _register_cjk_font()

        doc = SimpleDocTemplate(
            output_path,
            pagesize=A4,
            leftMargin=2 * cm,
            rightMargin=2 * cm,
            topMargin=2 * cm,
            bottomMargin=2 * cm,
        )

        title_style = ParagraphStyle(
            "CNTitle",
            fontName=font_name,
            fontSize=22,
            leading=30,
            alignment=1,  # center
            spaceAfter=20,
        )
        heading_style = ParagraphStyle(
            "CNHeading",
            fontName=font_name,
            fontSize=16,
            leading=22,
            spaceBefore=16,
            spaceAfter=8,
        )
        body_style = ParagraphStyle(
            "CNBody",
            fontName=font_name,
            fontSize=11,
            leading=18,
            firstLineIndent=22,  # 中文首行缩进 2 字符
            spaceBefore=2,
            spaceAfter=4,
        )

        story = []
        story.append(Paragraph(html.escape(title), title_style))
        story.append(Spacer(1, 24))

        for ch_num in sorted(chapters):
            ch_title, content = chapters[ch_num]
            story.append(
                Paragraph(html.escape(f"Chapter {ch_num}: {ch_title}"), heading_style)
            )
            story.append(Spacer(1, 12))
            for paragraph in content.split("\n"):
                stripped = paragraph.strip()
                if stripped:
                    story.append(Paragraph(html.escape(stripped), body_style))

        doc.build(story)
