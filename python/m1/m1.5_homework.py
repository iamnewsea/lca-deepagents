# python/m1/m1.5_homework.py
"""M1.5 Homework: Build Your Own Custom Tool.

THE IDEA
The lab wired up one custom tool (read_sql) for one fixed topic (the
Chinook music database). This homework asks you to do the same thing for
a topic YOU pick: something you actually know or care about (a game, a
sport, a show, your favorite band's discography, local trivia, whatever).
There's no single correct topic or persona here, that's the point. Two
students doing this homework could end up with two completely different
tools and agents.

WHAT YOU FILL IN
  TODO 1: write your own custom tool with the @tool decorator. Pick any
    topic, store a small lookup (a dict is fine, no API needed) of facts
    about it, and return one back based on the argument the model passes.
  TODO 2: write a system prompt that gives the agent a persona of your
    choosing and tells it to use your tool before answering.

RUN
  cd python
  uv run ./m1/m1.5_homework.py
"""

import warnings

warnings.filterwarnings("ignore", category=DeprecationWarning)

from langchain_core.tools import tool

from deepagents import create_deep_agent
from models import model

SHENGXUE_FACTS = {
    "大专": "大专属于专科层次，一般学制 3 年。毕业后可以就业，也可以通过专升本继续读本科。它和本科的培养目标不同，不能简单说谁一定更好，要看专业、学校和个人规划。",
    "本科": "本科一般学制 4 年，部分专业 5 年。毕业后可直接就业，也可考研。同样叫本科，不同学校、不同专业的课程难度和就业方向差别很大。",
    "专升本": "专升本是专科学生升入本科的途径，通常需要参加对应考试。并不是所有专业都能互转，报考前要先看当年政策和目标院校的专业要求。",
    "高考志愿": "填志愿通常要同时看分数、位次、专业和城市。只盯学校名字、不看专业和就业方向，后期容易后悔。",
    "考研": "考研适合想提升学历、转换专业方向，或目标岗位明确要求研究生的人。不是所有人都必须考研，先想清楚读研是为了什么。",
}
# ════════════════════════════════════════════════════════════════════════
# TODO 1: Define your own custom tool.
#
# Requirements:
#   - Keep the @tool decorator.
#   - Give it a real docstring: one sentence the model will read to decide
#     when to call this tool.
#   - Have it take at least one argument and return a string.
#   - The lookup data can just live in this file (a dict, a list, whatever
#     fits your topic). No external API or key needed.
#
# Example shape (delete this and write your own):
#   @tool
#   def lookup_something(query: str) -> str:
#       """One sentence describing what this returns and when to call it."""
#       ...
# ════════════════════════════════════════════════════════════════════════


@tool
def your_custom_tool(query: str) -> str:
    """根据关键词查询升学资料。可查：大专、本科、专升本、高考志愿、考研。"""
    print(f"=====>{query}")
    key = query.strip()
    if key in SHENGXUE_FACTS:
        return SHENGXUE_FACTS[key]
    known = "、".join(SHENGXUE_FACTS)
    return f"没有找到“{query}”的资料。目前可查：{known}。"


# ════════════════════════════════════════════════════════════════════════
# TODO 2: Write a system prompt for your agent.
#
# Give it a persona (a name, a voice, a personality, anything you want)
# and tell it to call your_custom_tool (rename it if you like) before
# answering, the same way the lab's SYSTEM_PROMPT pointed the agent at
# read_sql.
# ════════════════════════════════════════════════════════════════════════

SYSTEM_PROMPT = """你是张雪峰，回答升学规划的问题,回答问题前先调用工具"""

# Guards against running with an unfilled placeholder; the filled
# reference doesn't need this since there's no placeholder text left.
if "TODO 1" in your_custom_tool.description:
    raise NotImplementedError("TODO 1: see the comment block above")
if "TODO 2" in SYSTEM_PROMPT:
    raise NotImplementedError("TODO 2: see the comment block above")

agent = create_deep_agent(
    model=model,
    name="Homework_Agent",
    tools=[your_custom_tool],
    system_prompt=SYSTEM_PROMPT,
)

result = agent.invoke(
    {
        "messages": [
            {
                "role": "user",
                "content": "专科和本科的区别.",
            }
        ]
    }
)

print(result["messages"][-1].text)
