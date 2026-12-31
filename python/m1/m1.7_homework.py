# python/m1/m1.7_homework.py
"""M1.7 Homework: Design Your Own Multi-Thread Scenario.

THE IDEA
The lab used one topic (favorite colour) across two threads to show that
thread_a remembers it and thread_b doesn't. This homework asks you to
design your own multi-turn scenario and prove three things:
  1. that state persists within a thread across separate invoke() calls,
  2. that a different thread_id starts with no memory of it, and
  3. that this persistence lives in the InMemorySaver instance rather than
     the thread_id string itself, by asking a brand-new agent with its
     own fresh InMemorySaver the same question on thread_a's thread_id.

WHAT YOU FILL IN
  TODO 1: pick your own topic/fact for the agent to remember, and set up
    two or more of your own thread configs (different thread_ids).
  TODO 2: run the turns that demonstrate persistence (same thread
    remembers), isolation (a different thread doesn't), and checkpointer
    scope (a fresh InMemorySaver on the same thread_id doesn't either).

RUN
  cd python
  uv run ./m1/m1.7_homework.py
"""

import warnings

warnings.filterwarnings("ignore", category=DeprecationWarning)
from langchain_core.runnables import RunnableConfig

from deepagents import create_deep_agent
from langgraph.checkpoint.memory import InMemorySaver

from models import model

agent = create_deep_agent(
    model=model,
    checkpointer=InMemorySaver(),
)


thread_a: RunnableConfig = {"configurable": {"thread_id": "wzy_thread_a"}}
thread_b: RunnableConfig = {"configurable": {"thread_id": "wzy_thread_b"}}


def run_scenario():
    result = agent.invoke(
        {"messages": [{"role": "user", "content": "记住我喜欢吃涮羊肉"}]},
        config=thread_a,
    )
    print("Thread A, turn 1:")
    print(result["messages"][-1].text)

    result = agent.invoke(
        {"messages": [{"role": "user", "content": "我喜欢吃什么？"}]},
        config=thread_a,
    )
    print("\nThread A, turn 2:")
    print(result["messages"][-1].text)

    result = agent.invoke(
        {"messages": [{"role": "user", "content": "我喜欢吃什么？"}]},
        config=thread_b,
    )
    print("\nThread B, turn 1:")
    print(result["messages"][-1].text)
    # 新建智能体即便是 对话id 对上了也不会有记忆
    fresh_agent = create_deep_agent(model=model, checkpointer=InMemorySaver())
    result = fresh_agent.invoke(
        {"messages": [{"role": "user", "content": "我喜欢吃什么"}]},
        config=thread_a,
    )
    print("\nFresh agent, same thread_a id:")
    print(result["messages"][-1].text)
    print(
        "thread_id 还是 wzy_thread_a，但 checkpointer 是新的，所以里面没有涮羊肉的记录。"
    )


run_scenario()
