# python/m1/Practice/judge_card_helpers.py
"""给 judge_card_practice.py 提供的现成零件：问卷、ASCII 卡片绘制、
评委样式、模拟“发布”工具，以及调用和中断后续跑循环。

这里没有 TODO。如果想改卡片样式，可以看 render_card() 的说明；
否则做这个练习时通常不用打开这个文件。
"""

from __future__ import annotations

import re
import sys
import textwrap
from pathlib import Path

import questionary
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from deepagents import create_deep_agent

OUTPUT_DIR = Path(__file__).parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

# 追加到 JUDGE_PERSONAS 里每个人设后面的共用工具步骤。
# 这样每个人设只需要写自己的说话方式，不用重复操作流程。
TOOL_SEQUENCE = """
这是一次性评判：如果你提问，不会得到回复；拒绝回答或要求补充信息也不允许。
必须使用 score_and_match 返回的准确产品名（例如 "Fleet"）；不要使用旧名或别名
（例如 "Agent Builder"），即使你自己记得那个名字。评语和发布文案里不要使用
破折号（—），也不要使用单独出现的连接符（" - "）。连接分句时只用逗号、句号、
冒号或分号。
这些步骤是严格的依赖链，不能并行：每一步都需要上一步的真实结果
（事实、trait_scores、render_card 是否成功）才能继续。每轮只调用其中一个工具，
等它返回后再调用下一个；即使你觉得自己已经知道下一步参数，也不要在同一次回复里
同时调用两个工具。
1. 用给你的问卷答案列表原样调用 score_and_match。
2. 用 score_and_match 返回的产品名调用 fetch_product_fact。
3. 根据 trait_scores 和刚拿到的事实，用你的口吻决定一个“开发者类型”标题，
   以及一句评语。评语开头直接点出匹配到的产品（例如“Fleet 就是你的匹配结果”，
   或海盗口吻的“你赢得了 Fleet，伙计”），再用一个分句结合刚查到的事实解释原因；
   不要把产品名藏到句尾的从句里。
4. 用你的 builder_type、judge_name、verdict、trait_scores 和 product 调用 render_card。
5. 成功后再用一句发布文案调用 post_card。和评语不同，这句要用平常、自然、干净的
   现代中文，不要用人设口吻，就像你自己真的会发出去那样。它应该读起来像一条真实的
   完成公告：你刚完成 LangChain Deep Agents 课程的 Module 1，做了这个练习，并得到了
   你的 builder_type。明确写出 score_and_match 匹配到的产品（例如“分配结果：Fleet”），
   再给一个具体理由说明为什么合适，不要编一句空泛口号。例如：“刚完成 LangChain
   Deep Agents 课程 Module 1，做了一个评判开发习惯的问卷。我被评为务实的编排者，
   并匹配到 Fleet，也就是带审批的无代码智能体。感觉挺准。”
"""

RESET = "\033[0m"
BOLD = "\033[1m"
DEFAULT_COLOR = "\033[92m"  # 亮绿色（没有单独样式的人设，比如你自己的）

DEFAULT_MASCOT = "\n".join([
    " ___",
    "[o_o]",
    "/|_|\\",
    " | |",
])

# 问卷打分用的 3 条固定性格轴。每个分数（0-100，来自
# judge_card_practice.py 里的 score_and_match）表示结果有多靠近右边的标签。
TRAIT_AXES = [("混乱", "有序"), ("谨慎", "大胆"), ("独自", "协作")]

# 8 道固定问卷题。每个选项带一组
# （混乱/有序，谨慎/大胆，独自/协作）的加减分，三项初始分都是 50。
QUIZ_QUESTIONS = [
    {
        "question": "现在是早上 9 点，你有 3 条未读消息，还有一件今天要交的大事。",
        "choices": [
            ("立刻回复这三条，大事可以先放一放", (-2, 0, 2)),
            ("关掉通知，先专心做那件大事", (2, 0, -2)),
            ("先扫一眼，只回紧急的那条，然后开始做事", (0, 1, 0)),
        ],
    },
    {
        "question": "你在别人写的代码里发现一个 bug，但它并不挡你当前的工作。",
        "choices": [
            ("做到一半也立刻修掉", (-1, 2, 0)),
            ("先提个工单，然后回到自己手头的事", (1, -1, 1)),
            ("留一句评论，让原作者自己决定", (0, -2, 1)),
        ],
    },
    {
        "question": "项目计划突然变了，事先完全没有通知。",
        "choices": [
            ("太刺激了，随机应变吧。", (-2, 1, 0)),
            ("先默默慌一下，再把计划从头重做。", (2, -1, 0)),
            ("先问团队改了什么、为什么改，再决定怎么做。", (0, 0, 2)),
        ],
    },
    {
        "question": "你怎么看待发布还没充分测试的代码？",
        "choices": [
            ("先发，出了问题再修。", (-1, 2, 0)),
            ("绝对不行，我必须先确认没问题。", (1, -2, 0)),
            ("看这次发布有谁在盯着。", (0, 0, 1)),
        ],
    },
    {
        "question": "选出你最理想的工作时段：",
        "choices": [
            ("独自工作，戴上耳机，不开会。", (0, 0, -2)),
            ("结对编程，边做边和别人讨论。", (0, 0, 2)),
            ("和整个团队一起白板讨论。", (-1, 1, 2)),
        ],
    },
    {
        "question": "有人现在就请你审查他们的 PR。",
        "choices": [
            ("好，我先放下手头的事去看。", (0, -1, 2)),
            ("我先做完当前任务，再去审查。", (1, 0, 0)),
            ("快速扫一眼，留几条评论，然后继续。", (-1, 0, 1)),
        ],
    },
    {
        "question": "CI 构建刚刚失败了。你的第一步是什么？",
        "choices": [
            ("重新跑一次，多半是偶发失败。", (-1, 1, 0)),
            ("先把完整日志看完，再动手。", (1, -1, 0)),
            ("去问最后改过那个文件的人。", (0, 0, 2)),
        ],
    },
    {
        "question": "你怎么看待写文档？",
        "choices": [
            ("边做边写，以后的我会感谢现在的我。", (1, -1, 0)),
            ("以后总会写的。大概吧。", (-2, 1, -1)),
            ("只有很快会有别人来读时才写。", (0, 0, 1)),
        ],
    },
]

# 每个性格倾向对应一个真实的 LangChain 产品。
# （完整产品列表见 https://docs.langchain.com。）
# 这张表决定你会匹配到哪个产品；TODO 6 的 MCP 调用只负责描述
# 这张表已经选中的产品，并不负责挑选产品。
PRODUCT_MATCHES = {
    "混乱": "Fleet",
    "有序": "Evaluation",
    "谨慎": "Observability",
    "大胆": "Engine",
    "独自": "Sandboxes",
    "协作": "Deployment",
}


def run_quiz() -> list[tuple[int, int, int]]:
    """用方向键询问 8 道固定问卷题，并按顺序返回每道题选中的
    （混乱/有序，谨慎/大胆，独自/协作）加减分。"""
    answers = []
    for q in QUIZ_QUESTIONS:
        labels = [label for label, _ in q["choices"]]
        picked = questionary.select(q["question"], choices=labels).ask()
        deltas = next(deltas for label, deltas in q["choices"] if label == picked)
        answers.append(deltas)
    return answers


def render_result_card(
    builder_type: str,
    meters: list[tuple[str, str, int]],
    verdict: str,
    judge_name: str,
    mascot: str = DEFAULT_MASCOT,
    color: str = DEFAULT_COLOR,
) -> str:
    """把彩色 ASCII 结果卡片打印到终端，并返回不含颜色控制符的纯文本，
    方便调用方同时保存到文件。

    meters: 最多 3 组 (左边标签, 右边标签, 0 到 100 的分数)。
    分数表示结果有多靠近右边的标签。

    mascot/color: 可选的人设样式（见 PERSONA_STYLES）。
    """
    margin = "  "
    width = max(len(builder_type) + 4, 24)
    title_top = margin + "┌" + "─" * width + "┐"
    title_mid = margin + "│" + builder_type.upper().center(width) + "│"
    title_bot = margin + "└" + "─" * width + "┘"
    box_width = width + 2

    mascot_lines = mascot.split("\n")
    art_width = max(len(line) for line in mascot_lines)
    left_pad = margin + " " * max((box_width - art_width) // 2, 0)
    mascot_block = "\n".join(left_pad + line for line in mascot_lines)

    bar_width = 14
    label_width = max((len(left) for left, _, _ in meters[:3]), default=0)
    bar_lines = []
    for left, right, score in meters[:3]:
        score = max(0, min(100, score))
        filled = round(bar_width * score / 100)
        bar = "█" * filled + "░" * (bar_width - filled)
        bar_lines.append(f"  {left:<{label_width}} [{bar}] {right}")

    sep_width = max((len(line) for line in bar_lines), default=2) - 2
    separator = "  " + "─" * sep_width
    bar_block = []
    for i, line in enumerate(bar_lines):
        bar_block.append(line)
        if i < len(bar_lines) - 1:
            bar_block.append(separator)

    verdict = re.sub(r"\s*—\s*", "，", verdict)
    wrapped = textwrap.wrap(verdict, width=28) or [""]
    wrapped[0] = f'"{wrapped[0]}'
    wrapped[-1] = f'{wrapped[-1]}"'
    verdict_lines = [f"  {line}" for line in wrapped]

    plain_lines = [
        "",
        mascot_block,
        "",
        title_top, title_mid, title_bot,
        "",
        *bar_block,
        "",
        *verdict_lines,
        "",
        f"  评判人：{judge_name}",
    ]

    highlighted = {title_top, title_mid, title_bot, *bar_lines}
    for line in plain_lines:
        if line == mascot_block or line in highlighted:
            print(f"{color}{BOLD}{line}{RESET}")
        else:
            print(line)

    return "\n".join(plain_lines)


# 可选的人设样式，会传给 render_result_card。这里按 judge_name 查找
# （也就是人设自称的名字，例如 "Nefer-Ka"），因为 render_card 收到的是这个名字，
# 不是 JUDGE_PERSONAS 的字典键。没列在这里的人设会使用默认外观
# （默认吉祥物、默认颜色）。如果想给自己的人设单独配主题，可以加上：
# PERSONA_STYLES["你的评委名字"] = {...}。
PERSONA_STYLES: dict[str, dict] = {
    "Captain Hardcode": {
        "mascot": "\n".join([
            "                  ______",
            '               .-"      "-.',
            "              /            \\",
            "  _          |              |          _",
            " ( \\         |,  .-.  .-.  ,|         / )",
            '  > "=._     | )(__/  \\__)( |     _.=" <',
            ' (_/"=._"=._ |/     /\\     \\| _.="_.="\\_)',
            '        "=._"(_     ^^     _)"_.="',
            '            "=\\__|IIIIII|__/="',
            '           _.="| \\IIIIII/ |"=._',
            ' _     _.="_.="\\          /"=._"=._     _',
            '( \\_.="_.="     `--------`     "=._"=._/ )',
            ' > _.="                            "=._ <',
            "(_/                                    \\_)",
        ]),
        "color": "\033[95m",  # 亮洋红/紫色
    },
    "Nefer-Ka": {
        "mascot": "\n".join([
            "     .--.",
            "    | = o\\",
            "    \\= =_/",
            "     )= \\____",
            "    ; = _|__-\\",
            "    |= ----.\\",
            "    ('.==|",
            "   / \\=\\=\\",
            "_.'  /=/\\=\\_",
            "    /__) \\__)",
        ]),
        "color": "\033[93m",  # 亮黄/金色
    },
    "Vex": {
        "mascot": "\n".join([
            "  ///-\\\\\\",
            "  |-   ^|",
            "  |-   -|",
            "  |  ~ *嗤*",
            "   \\ O /",
            "    | |",
        ]),
        "color": "\033[91m",  # 亮红色
    },
}


PLATFORM = "X"
HANDLE = "@you"


POSTED_BANNER = [
    "                                    ░██                      ░██",
    "                                    ░██                      ░██",
    "░████████   ░███████   ░███████  ░████████  ░███████   ░████████",
    "░██    ░██ ░██    ░██ ░██           ░██    ░██    ░██ ░██    ░██",
    "░██    ░██ ░██    ░██  ░███████     ░██    ░█████████ ░██    ░██",
    "░███   ░██ ░██    ░██        ░██    ░██    ░██        ░██   ░███",
    "░██░█████   ░███████   ░███████      ░████  ░███████   ░█████░██",
    "░██",
    "░██",
]


def render_mock_post(caption: str, *, posted: bool) -> str:
    """打印一张仿 X 风格的模拟帖子卡片：审批前显示“草稿”预览
    （里面是发布文案），或者在 post_card 真正执行后显示“已发布”
    确认（用大号 posted 横幅代替重复文案）。同时返回纯文本。"""
    caption = re.sub(r"\s*—\s*", "，", caption)
    if posted:
        banner_width = max(len(line) for line in POSTED_BANNER)
        width = banner_width + 4
        left_pad = " " * ((width - banner_width) // 2)
        body = ["│" + left_pad + line.ljust(banner_width) + left_pad + "│" for line in POSTED_BANNER]
    else:
        width = 46
        wrapped = textwrap.wrap(caption, width=width - 2) or [""]
        body = [
            *(f"│ {line}".ljust(width + 1) + "│" for line in wrapped),
            "│" + "".ljust(width) + "│",
            "│" + "  ♡ 0    ↻ 0    ⤴ 分享".ljust(width) + "│",
        ]
    lines = [
        "┌" + "─" * width + "┐",
        "│" + f" {HANDLE} 发布于 {PLATFORM}".ljust(width) + "│",
        "│" + "".ljust(width) + "│",
        *body,
        "└" + "─" * width + "┘",
        "  ● 已发布" if posted else "  ○ 草稿，等待你的批准",
    ]
    text = "\n".join(lines)
    print(text)
    return text


@tool
def render_card(
    builder_type: str,
    judge_name: str,
    verdict: str,
    trait_scores: list[int],
    product: str,
) -> str:
    """绘制并保存完成的结果卡片。只有在 score_and_match 已经给出
    trait_scores 和匹配产品，并且你已经决定好 builder_type 标题和一句评语之后，
    才能调用它。"""
    meters = [(left, right, score) for (left, right), score in zip(TRAIT_AXES, trait_scores)]
    style = PERSONA_STYLES.get(judge_name, {})
    card_text = render_result_card(builder_type, meters, verdict, judge_name, **style)
    safe_type = re.sub(r"[^\w]+", "_", builder_type, flags=re.UNICODE).strip("_") or "card"
    safe_judge = re.sub(r"[^\w]+", "_", judge_name, flags=re.UNICODE).strip("_") or "judge"
    out_path = OUTPUT_DIR / f"{safe_judge}_{safe_type}.txt"
    out_path.write_text(f"{card_text}\n\n  匹配产品：{product}\n", encoding="utf-8")
    return f"卡片已打印在上方，并保存到 {out_path}。匹配到的 LangChain 产品：{product}。"


@tool
def post_card(caption: str) -> str:
    """把完成的结果卡片模拟发布到 X。任何内容都不会离开这个终端。
    只有在 render_card 已经生成卡片之后才能调用。"""
    render_mock_post(caption, posted=True)
    print(
        "\n  * 提醒：这只是模拟发布，没有任何内容离开这个终端。"
        "如果想真正分享，请截图你的卡片，发到 X 或 LinkedIn，并标记 "
        "@LangChain。"
    )
    return f"已用这句文案发布：{caption!r}"


def _invoke_checked(agent, agent_input, config):
    """执行一次 agent.invoke()。如果某个 TODO 还没完成并抛出
    NotImplementedError，就打印简短可读的提示，而不是完整的
    LangGraph/工具调用报错栈。"""
    try:
        return agent.invoke(agent_input, config=config, version="v2")
    except NotImplementedError as e:
        print(f"\n已停止：{e}")
        print(
            "上面是某次工具调用抛出的错误（不是别处崩溃）："
            "先完成对应的 TODO，再重新运行。"
        )
        sys.exit(1)


def run_judge(
    judge_name: str,
    *,
    system_prompt: str,
    user_prompt: str,
    tools: list,
    model,
    interrupt_on: dict | None = None,
    thread_prefix: str = "m1-practice",
) -> None:
    """为一位评委人设创建 agent，并根据需要走完人工审批，直到结束。"""
    agent = create_deep_agent(
        model=model,
        tools=tools,
        system_prompt=system_prompt,
        interrupt_on=interrupt_on,
        checkpointer=InMemorySaver(),
    )
    config = {"configurable": {"thread_id": f"{thread_prefix}-{judge_name}"}}

    result = _invoke_checked(
        agent, {"messages": [{"role": "user", "content": user_prompt}]}, config
    )

    while result.interrupts:
        pending = result.interrupts[0].value
        decisions = []
        for req in pending["action_requests"]:
            print(f"\n[{judge_name}] 需要审批：{req['name']}")
            if req["name"] == "post_card":
                render_mock_post(req["args"].get("caption", ""), posted=False)
            else:
                for key, value in req["args"].items():
                    if isinstance(value, str):
                        wrapped = textwrap.wrap(value, width=28) or [""]
                        indent = " " * (len(key) + 4)
                        print(f"  {key}: {wrapped[0]}")
                        for line in wrapped[1:]:
                            print(f"{indent}{line}")
                    else:
                        print(f"  {key}: {value}")
            while True:
                choice = input("批准、修改，还是拒绝？(approve/edit/reject，或 批准/修改/拒绝): ").strip().lower()
                if choice in ("approve", "accept", "yes", "y", "批准", "同意"):
                    decisions.append({"type": "approve"})
                    break
                elif choice in ("edit", "e", "修改"):
                    edited_args = dict(req["args"])
                    edited_args["caption"] = input("新的发布文案：")
                    decisions.append({"type": "edit", "edited_action": {"name": req["name"], "args": edited_args}})
                    break
                elif choice in ("reject", "r", "no", "n", "拒绝"):
                    decisions.append({"type": "reject", "message": "用户在发布前拒绝了这张卡片。"})
                    break
                else:
                    print("  请输入 approve、edit 或 reject，也可以输入 批准、修改、拒绝。")
        result = _invoke_checked(agent, Command(resume={"decisions": decisions}), config)
