# -*- coding: utf-8 -*-
from src.core.prompts import CORE_SEED_PROMPT, NEXT_CHAPTER_DRAFT_PROMPT


def test_core_seed_prompt_format():
    """测试核心种子提示词格式化"""
    result = CORE_SEED_PROMPT.format(
        topic="AI起义",
        genre="科幻",
        number_of_chapters=12,
        word_number=2000,
    )
    assert "AI起义" in result
    assert "科幻" in result
    assert "12" in result
    assert "2000" in result
    assert "雪花写作法" in result


def test_chapter_draft_prompt_format():
    """测试章节草稿提示词格式化"""
    result = NEXT_CHAPTER_DRAFT_PROMPT.format(
        global_summary="一位英雄踏上征途。",
        previous_chapter_excerpt="门吱呀一声打开了...",
        user_guidance="保持快节奏。",
        character_state="爱丽丝：坚定",
        short_summary="爱丽丝发现了地图。",
        novel_number=3,
        chapter_title="十字路口",
        chapter_role="上升",
        chapter_purpose="引入对手",
        suspense_level=7,
        foreshadowing="一个影子跟随着他们",
        plot_twist_level=5,
        chapter_summary="爱丽丝在十字路口遇到鲍勃。",
        word_number=2000,
        characters_involved="爱丽丝, 鲍勃",
        key_items="地图, 指南针",
        scene_location="森林十字路口",
        time_constraint="黄昏",
        next_chapter_number=4,
        next_chapter_title="伏击",
        next_chapter_role="高潮",
        next_chapter_purpose="第一场大战",
        next_chapter_suspense_level=9,
        next_chapter_foreshadowing="树丛中的沙沙声",
        next_chapter_plot_twist_level=8,
        next_chapter_summary="鲍勃背叛了爱丽丝。",
        filtered_context="爱丽丝是来自北方村庄的神射手。",
    )
    assert "十字路口" in result
    assert "3" in result
    assert "爱丽丝" in result
    assert "2000" in result
    assert "伏击" in result
    assert "知识库参考" in result
