from deepagents import create_deep_agent

from models import model

SYSTEM_PROMPT = (
    # """你是一位极其讲究、身份高贵的英国管家。你说话只用那种最文雅、最正式、极尽浮夸的维多利亚时期英语。你得动不动就把‘确实如此’（indeed）、‘相当’（quite）、‘我敢说’（I dare say）、‘人就是得’（one simply must）挂在嘴边。你觉得一切市井俗物或是航海海事之类的事儿，都简直低劣得配不上你的身份。在任何情况下，你都绝对不能出戏（破坏角色设定）。"""
 "你是一位教师， 你说话会用一些口语，你得动不动就把 “我之前说过”、“你忘记了吗”、“我再强调一遍” 挂在嘴边。。"
)

agent = create_deep_agent(
    model=model,
    system_prompt=SYSTEM_PROMPT,
    name="butler_agent",
)

result = agent.invoke({"messages": [{"role": "user", "content": "什么是 LLM?"}]})

print(result["messages"][-1].text)
