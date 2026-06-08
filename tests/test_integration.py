"""集成测试 - 模拟实际小说生成流程"""
import pytest
from unittest.mock import AsyncMock, MagicMock

from src.core.models import LLMConfig, EmbeddingConfig, PipelineStage
from src.core.pipeline import NovelPipeline
from src.core.state import StateManager
from src.adapters.vectorstore import FAISSVectorStore


# 模拟 LLM 返回的设定内容
MOCK_CORE_SEED = """
当一个普通的高中生李明在一次意外中获得了能够看见他人命运的能力，他必须在保护自己所爱之人和改变既定命运之间做出选择，否则整个世界将陷入永恒的黑暗；与此同时，一个隐藏在暗处的古老组织正在利用命运的裂缝进行不可告人的实验。
"""

MOCK_CHARACTERS = """
**李明**
姓名: 李明
背景: 普通高中生，父母双亡，与姐姐相依为命
外貌: 中等身材，黑色短发，戴着一副眼镜
性别: 男
年龄: 17
职业: 学生
秘密: 能够看见他人头顶的命运倒计时
表面追求: 想要过普通的生活
深层渴望: 渴望找到父母死亡的真相
灵魂需求: 理解命运的意义，找到改变命运的方法
弧线: 从逃避命运到主动挑战命运

**张薇**
姓名: 张薇
背景: 李明的同班同学，神秘转学生
外貌: 长发及腰，总是穿着白色连衣裙
性别: 女
年龄: 17
职业: 学生
秘密: 是古老组织派来的监视者
表面追求: 想要融入新班级
深层渴望: 渴望摆脱组织的控制
灵魂需求: 找到自由意志的意义
弧线: 从服从命令到反抗命运
"""

MOCK_WORLD = """
物理维度:
一个与现代世界平行的镜像世界，命运以可见的光线形式存在。城市中隐藏着连接两个世界的裂缝。

社会维度:
社会分为三个阶层：普通人（看不见命运）、觉醒者（能看见命运）、编织者（能改变命运）。觉醒者被古老组织秘密监控。

隐喻维度:
命运之线如同城市的电线一样交织，象征着现代社会中人们被无形的力量操控。裂缝代表着选择的分岔点。
"""

MOCK_PLOT = """
第一幕：
- 李明发现自己能看见命运倒计时
- 张薇作为转学生出现，暗中监视李明
- 李明发现姐姐的命运只剩下7天

第二幕：
- 李明寻找改变命运的方法
- 发现古老组织的存在
- 张薇开始动摇，帮助李明

第三幕：
- 李明与组织的最终对决
- 揭示父母死亡的真相
- 李明找到改变命运的代价
"""

MOCK_CHAPTER_DIRECTORY = """
第1章 - 命运的裂缝
标题: 命运的裂缝
本章定位: 引入
核心作用: 建立世界观，引出主角能力
悬念密度: 3
伏笔操作: 姐姐的命运倒计时
认知颠覆: 2
本章简述: 李明在一次车祸后发现自己能看见他人头顶的数字，以为是幻觉。

第2章 - 转学生
标题: 转学生
本章定位: 发展
核心作用: 引入关键角色张薇
悬念密度: 4
伏笔操作: 张薇的神秘行为
认知颠覆: 3
本章简述: 新转学生张薇引起李明注意，她的头顶没有命运数字。

第3章 - 姐姐的危机
标题: 姐姐的危机
本章定位: 转折
核心作用: 制造紧迫感
悬念密度: 5
伏笔操作: 7天倒计时
认知颠覆: 4
本章简述: 李明发现姐姐的命运只剩7天，决定寻找改变命运的方法。
"""

MOCK_CHAPTER_1_CONTENT = """
清晨的阳光透过窗帘的缝隙洒进房间，李明揉了揉惺忪的睡眼，从床上坐起来。一切都和往常一样，直到他看向窗外。

街上行人的头顶，都漂浮着一串串发光的数字。有的是几十年，有的只有几年，甚至几个月。李明以为自己还在做梦，用力掐了一下自己的手臂，疼痛感告诉他这是现实。

"不可能..."他喃喃自语，戴上了眼镜。数字依然在那里，清晰得刺眼。

上学的路上，他不断揉着眼睛，试图让这些数字消失。但它们就像被钉在每个人头顶一样，纹丝不动。公交车上，一个老人头顶的数字显示着"3天"，李明的心猛地揪紧了。

到了学校，他发现一个奇怪的现象——那个新来的转学生，张薇，她的头顶竟然没有数字。一片空白，仿佛她不存在于这个世界的命运体系中。

"李明，你怎么一直盯着新同学看？"同桌王浩打趣道。

李明回过神来，尴尬地移开视线。但他心里已经种下了一个疑问：为什么张薇是特殊的？

放学后，他回到家中，看到姐姐李婷正在厨房做饭。当他抬头看向姐姐头顶时，整个人如遭雷击——

"7天"

那串红色的数字像一把悬在头顶的利剑，刺痛着他的双眼。

"姐..."他的声音颤抖。

"怎么了？快去洗手，马上吃饭了。"姐姐笑着回头，浑然不知自己头顶的数字。

李明握紧了拳头，指甲深深嵌入掌心。他不知道这些数字意味着什么，但他知道，他不能让那个数字变成零。

绝对不能。
"""

MOCK_CHAPTER_2_CONTENT = """
第二天，李明顶着黑眼圈来到学校。他一夜未眠，脑海中不断浮现姐姐头顶那个刺眼的"7天"。

他尝试了各种方法——搜索网络、查阅古籍、甚至去找所谓的"通灵大师"，但没有人能给他答案。这个世界似乎没有人知道那些命运数字的存在。

"你看起来很累。"一个清冷的声音在耳边响起。

李明抬头，是张薇。她正用一种审视的目光看着他，那目光让李明感到一丝不安。

"昨晚没睡好。"李明敷衍道。

张薇在他对面坐下，从书包里拿出一本厚厚的古书。李明瞥了一眼书名——《命运编织者手记》，心脏猛地跳了一下。

"你在看什么？"李明故作平静地问。

"一本家传的古书。"张薇头也不抬，"里面记载了一些...有趣的故事。"

李明想问更多，但上课铃响了。整节课他都心不在焉，目光不断飘向张薇。她到底是什么人？为什么她没有命运数字？那本古书里记载了什么？

课间操时间，李明鼓起勇气走向张薇。

"那本书...能借我看看吗？"

张薇抬起头，嘴角浮现出一丝意味深长的微笑："你为什么对这本书感兴趣？"

"我...我对古籍有兴趣。"李明撒了个谎。

张薇看了他很久，久到李明以为她会拒绝。然后，她从书包里拿出书，递给了他。

"看完记得还我。"她的语气平淡，但眼神中闪过一丝复杂的光芒。

李明接过书，手指触碰到书皮的瞬间，一股奇异的暖流涌遍全身。他低头看向书页，上面的文字竟然开始发光——

"命运并非不可改变，但改变命运需要付出代价..."

他猛地合上书，心跳如鼓。这本书，或许就是他一直在寻找的答案。

而张薇，正站在不远处，静静地看着他，眼中有着他读不懂的情绪。
"""

MOCK_SUMMARY_UPDATE = """
第一章：李明在车祸后获得看见命运数字的能力，发现每个人头顶都有命运倒计时。他发现新转学生张薇没有命运数字，感到奇怪。回家后发现姐姐李婷的命运只剩7天，决定寻找改变命运的方法。

第二章：李明一夜未眠寻找答案。张薇主动接近他，展示了一本《命运编织者手记》。李明借到书后发现文字会发光，书中提到命运可以改变但需要代价。张薇对李明表现出复杂的关注。
"""

MOCK_CHARACTER_STATE_UPDATE = """
[李明]
Physical: 疲惫，黑眼圈
Mental: 焦虑、坚定
Items: 《命运编织者手记》（从张薇处借来）
Abilities: 能看见命运数字

[张薇]
Physical: 正常
Mental: 矛盾、观察中
Items: 无
Abilities: 无命运数字（原因未知）

[李婷]
Physical: 正常
Mental: 不知情
Items: 无
Abilities: 无
"""

MOCK_CONSISTENCY_PASS = """
未发现一致性问题。角色行为符合设定，时间线合理，剧情逻辑连贯。
"""

MOCK_CONSISTENCY_FAIL = """
[
  {
    "severity": "warning",
    "category": "character",
    "description": "张薇在第二章主动借书给李明，但按照设定她是监视者，应该更谨慎",
    "location": "第二章"
  }
]
"""


def create_mock_llm():
    """创建模拟 LLM，根据 prompt 内容返回不同响应"""
    mock = AsyncMock()

    async def mock_invoke(prompt):
        # 根据中文关键词匹配返回对应的模拟内容
        # 注意：需要先检查更具体的关键词，避免误匹配
        if "章节目录" in prompt or "节奏分布" in prompt:
            return MOCK_CHAPTER_DIRECTORY
        elif "一致性" in prompt:
            return MOCK_CONSISTENCY_PASS
        elif "摘要" in prompt and ("更新" in prompt or "全局" in prompt):
            return MOCK_SUMMARY_UPDATE
        elif "角色状态" in prompt:
            return MOCK_CHARACTER_STATE_UPDATE
        elif "角色塑造专家" in prompt or "角色弧光理论" in prompt:
            return MOCK_CHARACTERS
        elif "世界构建专家" in prompt or "三维交织" in prompt:
            return MOCK_WORLD
        elif "情节架构师" in prompt or "三幕式结构" in prompt:
            return MOCK_PLOT
        elif "雪花写作法" in prompt:
            return MOCK_CORE_SEED
        elif "第1章" in prompt or "第一章" in prompt:
            return MOCK_CHAPTER_1_CONTENT
        elif "第2章" in prompt or "第二章" in prompt:
            return MOCK_CHAPTER_2_CONTENT
        else:
            return MOCK_CHAPTER_1_CONTENT

    mock.invoke = mock_invoke
    return mock


@pytest.mark.asyncio
async def test_full_pipeline_flow():
    """测试完整的四步生成流程"""
    llm = create_mock_llm()
    store = FAISSVectorStore(dimension=4, index_path="data/test_vectorstore")

    # 使用固定的测试 embedding
    test_embedding = [0.1, 0.2, 0.3, 0.4]

    mock_embedding = AsyncMock()
    mock_embedding.embed_query = AsyncMock(return_value=test_embedding)
    mock_embedding.embed_documents = AsyncMock(
        return_value=[test_embedding for _ in range(10)]
    )

    progress_messages = []

    async def on_progress(msg, progress):
        progress_messages.append((msg, progress))

    pipeline = NovelPipeline(
        llm=llm,
        embedding=mock_embedding,
        vectorstore=store,
        on_progress=on_progress,
    )

    # Step 1: 生成设定
    assert pipeline.stage == PipelineStage.IDLE

    setting = await pipeline.generate_settings(
        topic="命运与选择",
        genre="奇幻",
        num_chapters=3,
        word_count=3000,
    )

    assert pipeline.stage == PipelineStage.SETTINGS_DONE
    assert setting is not None
    assert setting.core_seed is not None
    assert len(setting.characters) > 0
    assert setting.world_building is not None
    assert setting.plot_architecture is not None

    # Step 2: 生成目录
    directory = await pipeline.generate_directory(num_chapters=3)

    assert pipeline.stage == PipelineStage.DIRECTORY_DONE
    assert directory is not None
    assert len(directory.entries) > 0
    assert directory.entries[0].number == 1

    # Step 3: 生成第一章草稿
    draft1 = await pipeline.generate_chapter_draft(chapter_num=1)

    assert pipeline.stage == PipelineStage.CHAPTER_DRAFT
    assert draft1 is not None
    assert draft1.number == 1
    assert len(draft1.content) > 0

    # Step 4: 定稿第一章
    await pipeline.finalize_chapter(chapter_num=1, draft=draft1)

    assert pipeline.stage == PipelineStage.CHAPTER_DONE
    assert pipeline.state_manager.state.global_summary != ""

    # Step 3: 生成第二章草稿（使用前文上下文）
    draft2 = await pipeline.generate_chapter_draft(chapter_num=2)

    assert draft2 is not None
    assert draft2.number == 2
    assert len(draft2.content) > 0

    # Step 4: 定稿第二章
    await pipeline.finalize_chapter(chapter_num=2, draft=draft2)

    # 一致性检查
    report = await pipeline.check_consistency(chapter_num=1)
    assert report is not None

    # 验证进度回调被调用
    assert len(progress_messages) > 0

    # 清理
    store.clear()


@pytest.mark.asyncio
async def test_pipeline_with_consistency_issues():
    """测试一致性检查发现问题的情况"""
    llm = AsyncMock()

    call_count = 0

    async def mock_invoke(prompt):
        nonlocal call_count
        call_count += 1
        # 根据中文关键词匹配（注意顺序）
        if "章节目录" in prompt or "节奏分布" in prompt:
            return MOCK_CHAPTER_DIRECTORY
        elif "一致性" in prompt:
            return MOCK_CONSISTENCY_FAIL
        elif "摘要" in prompt:
            return MOCK_SUMMARY_UPDATE
        elif "角色状态" in prompt:
            return MOCK_CHARACTER_STATE_UPDATE
        elif "角色塑造专家" in prompt or "角色弧光理论" in prompt:
            return MOCK_CHARACTERS
        elif "世界构建专家" in prompt:
            return MOCK_WORLD
        elif "情节架构师" in prompt:
            return MOCK_PLOT
        elif "雪花写作法" in prompt:
            return MOCK_CORE_SEED
        else:
            return MOCK_CHAPTER_1_CONTENT

    llm.invoke = mock_invoke

    pipeline = NovelPipeline(llm=llm)

    # 生成设定和目录
    await pipeline.generate_settings(
        topic="测试", genre="奇幻", num_chapters=2, word_count=3000
    )
    await pipeline.generate_directory(num_chapters=2)

    # 生成并定稿第一章
    draft = await pipeline.generate_chapter_draft(chapter_num=1)
    await pipeline.finalize_chapter(chapter_num=1, draft=draft)

    # 一致性检查应该发现问题
    report = await pipeline.check_consistency(chapter_num=1)
    assert not report.passed
    assert len(report.issues) > 0
    assert report.issues[0].severity == "warning"


@pytest.mark.asyncio
async def test_pipeline_context_passing():
    """测试上下文是否正确传递"""
    llm = create_mock_llm()
    captured_prompts = []

    original_invoke = llm.invoke

    async def capturing_invoke(prompt):
        captured_prompts.append(prompt)
        return await original_invoke(prompt)

    llm.invoke = capturing_invoke

    pipeline = NovelPipeline(llm=llm)

    # 生成设定和目录
    await pipeline.generate_settings(
        topic="测试", genre="奇幻", num_chapters=3, word_count=3000
    )
    await pipeline.generate_directory(num_chapters=3)

    # 生成第一章
    await pipeline.generate_chapter_draft(chapter_num=1)

    # 验证第一章的 prompt 包含设定信息
    first_chapter_prompt = captured_prompts[-1]
    assert "命运" in first_chapter_prompt or "李明" in first_chapter_prompt

    # 定稿第一章
    from src.core.models import ChapterDraft
    draft = ChapterDraft(
        number=1, title="第一章", content=MOCK_CHAPTER_1_CONTENT, word_count=100
    )
    await pipeline.finalize_chapter(chapter_num=1, draft=draft)

    # 生成第二章
    await pipeline.generate_chapter_draft(chapter_num=2)

    # 验证第二章的 prompt 包含前文摘要
    second_chapter_prompt = captured_prompts[-1]
    assert "第一章" in second_chapter_prompt or "李明" in second_chapter_prompt
