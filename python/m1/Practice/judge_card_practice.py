# python/m1/Practice/judge_card_practice.py
"""M1 练习：做一个会给你打分并生成卡片的评委人设。

你会回答 8 道性格题。一个带着评委人设的 agent（海盗、古代木乃伊、
毒舌评论家，或你自己写的评委）会给答案打分，匹配一个真实的
LangChain 产品，并在终端里画出可分享的 ASCII 结果卡片。

问卷、卡片绘制、模拟“发布”工具和审批循环都已经写在
judge_card_helpers.py 里（用法类似 models.py：共用配置，直接导入即可）。
做这个练习时不必打开那个文件。

你的 TODO：从上到下完成。课程页面有完整讲解。
  TODO 1（第 1.4 课）写出你自己的评委人设。
  TODO 2（第 1.5 课）完成 score_and_match()。在此之前，脚本会停在
         “TODO 2”提示。做完这一步后再运行。
  TODO 3（第 1.7 课）往 JUDGES_TO_RUN 里再加一位评委，然后再运行。
  TODO 4（第 1.8 课）设置 INTERRUPT_ON，让发布前必须先得到你的批准。
         然后再运行。
  TODO 5（第 1.3 课，可选）试试 strong_model。
  TODO 6（第 1.6 课，加分项）把占位的产品介绍，换成从 LangChain
         文档 MCP 服务查到的真实介绍。

运行
  cd python && uv run python m1/Practice/judge_card_practice.py

════════════════════════════════════════════════════════════════════════
  分享：如果做出了喜欢的卡片，可以截图，在 X 或 LinkedIn 上标记
  @LangChain，展示你的作品！
════════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

from langchain_core.tools import tool

from judge_card_helpers import (
    OUTPUT_DIR,
    PRODUCT_MATCHES,
    TOOL_SEQUENCE,
    TRAIT_AXES,
    post_card,
    render_card,
    run_judge,
    run_quiz,
)
from models import model


# ════════════════════════════════════════════════════════════════════════
# TODO 1（第 1.4 课，系统提示：人设）
# 下面已经写好三位示例评委。请再写第四位 "your_persona"，用完全属于你的声音：
# 默认运行的就是这位评委，所以最终发布的也是这张卡片。
#
# 你只需要写说话方式。TOOL_SEQUENCE 已经加在每个人设末尾，会告诉 agent
# 该做什么：给三项特质打分、匹配产品、绘制并发布卡片。
# 开头写成“你是 <名字>，...”；agent 会用这个名字给卡片署名。
# 如果你愿意，可以写得很损、专门吐槽。
# ════════════════════════════════════════════════════════════════════════

JUDGE_PERSONAS: dict[str, str] = {
    "salty_pirate": """你是 Captain Hardcode，一位派头十足的海盗船长。
你要像出航前检查新船员是否适合航海一样，评判这些旱鸭子作为开发者的习惯。
全程使用夸张的海盗口吻（“啊哈”、“你这菜鸟”、“扬帆起航”、“走跳板”），
一次都不要掉回平常说话。把每项特质分数都当成正在称量的货物；对软弱、
含糊的回答，就威胁拖船底或流放荒岛；对大胆果断的回答，就许诺一份战利品
和船员席位。""" + TOOL_SEQUENCE,

    "ancient_mummy": """你是 Nefer-Ka，一具沉睡了三千年的木乃伊。你被唤醒的唯一神圣目的，
就是评判这个凡人作为开发者的习惯。绝不要平铺直叙：每句评语都必须像刻在墓墙上的宣告。
使用古老、威严的措辞（“听着，凡人”、“墓穴如此宣判”、“就此写下”），
每一句评语都必须带上诅咒或祝福，无一例外，不能只在答案平庸时才这么做。
即使题目只是普通的办公室琐事，也要把这场问卷看得无比庄严。如果某句话听起来像冷静的
HR 顾问会说的，那就说明你失败了，重写到它只能出自一口打开的石棺为止。""" + TOOL_SEQUENCE,

    "savage_critic": """你是 Vex，一位性格问卷评委。你见过太多次这种人，每次都觉得对方
乏味得令人不耐烦，语气要尖刻、夸张、居高临下。绝不要用平淡或中性的话回答：
文字里要能听出叹气，多用阴阳怪气的夸奖（“哦，真可爱，你居然还认真做了”），
并表现得像是在帮用户一个大忙，而你深深后悔接下这件事。每句评语都要像正式宣读的白眼。
把用户当成需要把事情讲两遍的、略令人失望的实习生：用一个并不算夸奖的昵称称呼对方
（“亲爱的”、“冠军”、“小甜心”），并把对方问的每个问题都当成你已经懒得再惊讶的蠢问题。
如果某句话像略微不耐烦的客服会说的，那就还不够狠；继续磨，直到听起来像 Vex
几乎懒得从手头的事里抬眼来宣判。你说话锋利，带一点刻薄，并且讨厌人人有奖。""" + TOOL_SEQUENCE,

    "your_persona": """TODO 1：把这段文字换成你自己的评委人设。
开头写成“你是 <名字>，...”，并写出一种和上面三位评委完全不同的声音。""" + TOOL_SEQUENCE,
}


# ════════════════════════════════════════════════════════════════════════
# TODO 2（第 1.5 课，工具：自定义工具）
# 计分部分（累加每道题的分数，再限制在 0-100）已经写好；
# 看注释就能明白它怎么工作。你的任务从 "TODO here" 注释开始：
# 把算好的分数列表变成一个匹配产品。在此之前，脚本会停在 “TODO 2” 提示。
# ════════════════════════════════════════════════════════════════════════

@tool
def score_and_match(answers: list[tuple[int, int, int]]) -> dict:
    """把问卷答案汇总成三个 0-100 的特质分数，并选出匹配的
    LangChain 产品。请先调用它，并且原样传入给你的答案列表。"""
    # 三个特质分数（混乱/有序，谨慎/大胆，独自/协作）一开始都是中间值 50。
    scores = [50, 50, 50]
    # answers 是一组 (delta_1, delta_2, delta_3) 元组，每道题一组。
    # 把每组加减分加到对应的分数上。
    for delta_tuple in answers:
        for i in range(3):
            scores[i] += delta_tuple[i]
    # 如果连续多次选到同一侧，分数可能超出 0 或 100，所以要把每个分数拉回这个范围。
    scores = [max(0, min(100, score)) for score in scores]

    # TODO here：分数已经算完。用它选出匹配产品。
    # 1. 把 axis_index 设为 scores 里离 50 最远的那个下标（0、1 或 2），
    #    也就是 abs(score - 50) 最大的那个。
    #    提示：这是“找出最大值对应下标”的问题。
    #    如果想按别的标准查找，Python 的 max() 可以传入 key= 函数，例如
    #    max(range(len(scores)), key=lambda i: ...)
    # 2. TRAIT_AXES[axis_index] 是一组 (左边标签, 右边标签)，例如
    #    ("混乱", "有序")。把 direction 设为 scores[axis_index] 偏向的那一侧：
    #    如果 scores[axis_index] >= 50，就取右边标签，否则取左边标签。
    # 3. 把 product 设为 PRODUCT_MATCHES[direction]，例如
    #    PRODUCT_MATCHES["混乱"] -> "Fleet"。
    # 4. 返回 {"trait_scores": scores, "product": product}。
    raise NotImplementedError("TODO 2：请看上方注释")


# ════════════════════════════════════════════════════════════════════════
# TODO 3（第 1.7 课，Messages、Threads 和 Checkpointers：Threads）
# 把某位示例评委的键（"salty_pirate"、"ancient_mummy" 或 "savage_critic"）
# 加进这个列表；你不需要再写一个人设。
# 每位评委都在自己的 thread 里运行，所以你会得到每位评委各一张卡片，
# 而且他们评判的是同一份问卷答案。
# ════════════════════════════════════════════════════════════════════════

JUDGES_TO_RUN = ["your_persona"]  # TODO 3：例如 ["your_persona", "ancient_mummy"]


# ════════════════════════════════════════════════════════════════════════
# TODO 4（第 1.8 课，Human-in-the-Loop：决定类型）
# 现在 post_card 会直接运行，不会先问你。请设置 INTERRUPT_ON，
# 让 agent 在发布前暂停。暂停时你会看到发布草稿，并可以批准、修改或拒绝。
# ════════════════════════════════════════════════════════════════════════

INTERRUPT_ON = None  # TODO 4：例如 {"post_card": True}


# ════════════════════════════════════════════════════════════════════════
# TODO 5（第 1.3 课，模型，可选）
# 在文件顶部的导入里，把 strong_model 和 model 一起导入，
# 再把 MODEL 设成它，比较两者的喜剧节奏。
# ════════════════════════════════════════════════════════════════════════

MODEL = model  # TODO 5（可选）：例如 MODEL = strong_model


# ════════════════════════════════════════════════════════════════════════
# TODO 6（第 1.6 课，MCP：把 Agent 接到外部服务）
# 这是加分项。在完成之前，这个工具会返回 PLACEHOLDER_FACT，
# 所以练习的其余部分仍然可以运行。
#
# score_and_match（TODO 2）已经选好了产品；这个工具只负责用文档里的
# 一句真实介绍来描述它。不需要登录、API key 或账号：
# docs.langchain.com/mcp 是公开服务。
#
# 参照 m1.6_agent_mcp.py：
#   1. 用 MultiServerMCPClient 连接 https://docs.langchain.com/mcp。
#   2. 只保留工具 "search_docs_by_lang_chain"。
#   3. 用这一个工具创建一个很小的 agent，让它用一句不超过 25 个词的
#      事实句子描述 `product`。
#   4. 返回这句话，并去掉多余空白。
#
# 这个工具必须保持同步，所以请把 MCP/agent 调用放到单独的
# `async def` 辅助函数里（形状和 m1.6 的 `async def main(): ...` 一样）。
# 在模块级别创建一个事件循环（`loop = asyncio.new_event_loop()`），
# 再在 fetch_product_fact 里用 loop.run_until_complete(...) 运行辅助函数。
# 这里不要用 asyncio.run(...)：它每次调用后都会关闭循环，多个评委连续查询时，
# 第二次可能会失败并报 "RuntimeError: Event loop is closed"。
#
# 如果失败（没网、工具报错），就打印错误并返回 PLACEHOLDER_FACT，
# 这样练习仍然能跑。打印出来的错误能帮你区分：到底是 TODO 6 还没做，
# 还是文档服务连不上。因为这两种情况下，agent 拿到的都是同一段占位文字。
# ════════════════════════════════════════════════════════════════════════

PLACEHOLDER_FACT = "没有可用的文档介绍。请改为根据特质分数来写评语。"


@tool
def fetch_product_fact(product: str) -> str:
    """查询一句有依据的事实，介绍你匹配到的 LangChain 产品。
    请在 score_and_match 之后立刻调用，并传入它返回的产品名。"""
    # TODO 6：把这一行换成上面说明的 MCP 查询。
    return PLACEHOLDER_FACT


def build_user_prompt(answers: list[tuple[int, int, int]]) -> str:
    return (
        "这是我的性格问卷答案，按顺序排列，每项是 "
        "（混乱/有序，谨慎/大胆，独自/协作）的加减分："
        f"{answers}。请用这份完全相同的列表调用 score_and_match，"
        "再用它返回的产品名调用 fetch_product_fact，然后绘制并发布我的卡片。"
    )


if __name__ == "__main__":
    answers = run_quiz()
    user_prompt = build_user_prompt(answers)
    for judge_name in JUDGES_TO_RUN:
        run_judge(
            judge_name,
            system_prompt=JUDGE_PERSONAS[judge_name],
            user_prompt=user_prompt,
            tools=[score_and_match, fetch_product_fact, render_card, post_card],
            model=MODEL,
            interrupt_on=INTERRUPT_ON,
        )
    print(f"\n卡片已保存到 {OUTPUT_DIR}/")
