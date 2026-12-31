"""离线练习。模型选择按剧本走，Agent 调用工具、保存状态和等待审批由本机框架执行。"""
import os

os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"

from deepagents import create_deep_agent
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command


# 第一遍只看这里。改问题后观察 human 那一行，再看最后的 ai。
def first_turn():
    question = "什么是 LLM？"
    model = ScriptedModel(responses=[AIMessage(content="LLM 是大语言模型。")])
    agent = create_deep_agent(model=model)
    result = agent.invoke({"messages": [{"role": "user", "content": question}]})
    show(result["messages"])
    print("只取最后一条 →", result["messages"][-1].text)


@tool
def lookup(query: str) -> str:
    """按关键词查询练习资料。"""
    cards = {"专升本": "核对当年政策和目标院校的专业要求。"}
    return cards.get(query.strip(), "资料库未命中")


@tool
def send_email(body: str) -> str:
    """只做本地演练，不连接邮箱。"""
    print("进入 send_email 函数体")
    return f"模拟回执｜{body}"


def approval_demo(decision):
    model = ScriptedModel(responses=[
        request("lookup", {"query": "专升本"}, "c1"),
        request("send_email", {"body": "请问今年的专业要求在哪里查？"}, "c2"),
        AIMessage(content="演练结束。请查看上方工具记录。"),
    ])
    saver = InMemorySaver()
    agent = create_deep_agent(
        model=model, tools=[lookup, send_email],
        checkpointer=saver, interrupt_on={"send_email": True},
    )
    config = {"configurable": {"thread_id": "student-a"}}
    state = agent.invoke(
        {"messages": [{"role": "user", "content": "查专升本资料，再拟信询问专业要求。"}]},
        config=config, version="v2",
    )
    pending = state.interrupts[0].value["action_requests"][0]
    print("暂停，待确认", pending["name"], pending["args"])
    print("决定", decision)
    done = agent.invoke(
        Command(resume={"decisions": [{"type": decision}]}),
        config=config, version="v2",
    )
    show(done.value["messages"])
    empty = agent.get_state({"configurable": {"thread_id": "student-b"}})
    print("另一个会话 B 的消息数", len(empty.values.get("messages", [])))


# 下面是教学用的假模型和打印辅助。模型按顺序返回预写消息，不会理解或改写你的提问。
class ScriptedModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def request(name, args, call_id):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


def show(messages):
    for message in messages:
        if getattr(message, "tool_calls", []):
            for call in message.tool_calls:
                print("ai 请求", call["id"], call["name"], call["args"])
        elif message.type == "tool":
            print("tool", message.tool_call_id, message.text)
        else:
            print(message.type, message.text)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["first", "approve", "reject"], nargs="?", default="first")
    mode = parser.parse_args().mode
    if mode == "first":
        first_turn()
    else:
        approval_demo(mode)
