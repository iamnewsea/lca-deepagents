# python/m1/m1.6_homework.py
"""M1.6 Homework: Connect to a Different MCP Server.
M1.6 作业：连接另一个 MCP 服务。

THE IDEA / 题目意思
Lab 1 connected to the LangChain docs MCP server and filtered its tools
down to just search_docs_by_lang_chain. This homework asks you to connect
to a different public MCP server entirely, one that requires no auth
beyond what your labs already use, and put one of its tools to work.
实验 1 连接的是 LangChain 文档 MCP 服务，并且只留下了
search_docs_by_lang_chain 这一个工具。这次作业要求你换一个完全不同的
公开 MCP 服务。它不需要额外登录，只要用你实验里已经用过的方式即可。
然后真正用上它的某一个工具。

Don't know where to look? A few free, no-auth public servers to try:
不知道选哪个？可以试试这些免费、不用登录的公开服务：
  - DeepWiki (https://mcp.deepwiki.com/mcp): ask questions about any
    public GitHub repo's code and docs.
    DeepWiki：可以询问任意公开 GitHub 仓库的代码和文档。
  - X Docs (https://docs.x.com/mcp): search and retrieve X's public API
    documentation.
    X Docs：搜索并获取 X 的公开 API 文档。
Or find your own!
也可以自己找一个！

WHAT YOU FILL IN / 你需要填写
  TODO 1: build and return the filtered list of MCP tools to use from a
    server and filter of your own choosing.
    TODO 1：自己选一个 MCP 服务，取出工具并筛选，返回筛选后的工具列表。
  TODO 2: write a question suited to your chosen server's own domain,
    not Lab 1's "what is MCP..." question, which won't make sense to
    ask a server about GitHub repos, API docs, or whatever you picked.
    TODO 2：写一个适合你所选服务领域的问题。不要再用实验 1 里
    “MCP 是什么”那种问题。如果你选的是 GitHub 仓库、API 文档或其他服务，
    再问 MCP 是什么就不合适了。

RUN / 运行
  cd python
  uv run ./m1/m1.6_homework.py
"""

import asyncio
import warnings

warnings.filterwarnings("ignore", category=DeprecationWarning)

from deepagents import create_deep_agent
from langchain_mcp_adapters.client import MultiServerMCPClient

from models import model

# ════════════════════════════════════════════════════════════════════════
# TODO 1: Build your MCP client and return its filtered tool list.
# TODO 1：创建你的 MCP 客户端，并返回筛选后的工具列表。
#
# Requirements / 要求:
#   - Point "url" at a different public MCP server than Lab 1's
#     docs-langchain server (no auth/API key required beyond what your
#     labs already use). See the module docstring for two ready-to-use
#     options.
#     把 "url" 指向一个不同于实验 1 的公开 MCP 服务，不要再用
#     LangChain 文档那个服务。不需要额外登录或 API key。
#     文件开头的说明里有两个现成选项。
#   - Fetch tools with client.get_tools() and filter them the same way
#     Lab 1 did, with an ALLOWED set.
#     用 client.get_tools() 取出工具，再像实验 1 那样用 ALLOWED 集合筛选。
#
# Example shape (delete this and write your own):
# 示例结构（删掉这段，改成你自己的代码）:
#   async def build_tools():
#       client = MultiServerMCPClient({
#           "my-server": {"transport": "streamable_http", "url": "https://..."}
#       })
#       tools = await client.get_tools()
#       ALLOWED = {"some_tool_name"}
#       return [t for t in tools if t.name in ALLOWED]
# ════════════════════════════════════════════════════════════════════════


async def build_tools():
    """TODO 1: build a MultiServerMCPClient, fetch its tools, filter them,
    and return the filtered list.
    TODO 1：创建 MultiServerMCPClient，取出工具，筛选后返回列表。"""
    client = MultiServerMCPClient(
        {
            "DeepWiki": {
                "transport": "streamable_http",
                "url": "https://mcp.deepwiki.com/mcp",
            }
        }
    )
    tools = await client.get_tools()
    print(f"\nDeepWiki:{len(tools)} 个tool")
    for t in tools:
        print(f"  {t.name}")
        print(f"  {t.description[:90]}")

    ALLOWED = {"ask_wiki_question"}
    tools = [t for t in tools if t.name in ALLOWED]
    print(f"\nfiltered to: {len(tools)} tool(s)")
    for t in tools:
        print(f"  {t.name}")
    return tools


# ════════════════════════════════════════════════════════════════════════
# TODO 2: Write a question suited to your chosen server's own domain,
# not Lab 1's "what is MCP..." question.
# TODO 2：写一个适合你所选服务领域的问题，不要再用实验 1 的
# “MCP 是什么”那种问题。
# ════════════════════════════════════════════════════════════════════════

QUESTION = "langchain-ai/deepagents 这个仓库是做什么的？"


async def main():
    tools = await build_tools()
    agent = create_deep_agent(model=model, tools=tools)
    result = await agent.ainvoke({"messages": [{"role": "user", "content": QUESTION}]})
    print(result["messages"][-1].text)


asyncio.run(main())
