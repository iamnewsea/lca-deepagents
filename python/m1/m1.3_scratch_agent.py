from deepagents import create_deep_agent
from http_debug import log_model_http

from models import model

HTTP_DEBUG = True  # 改成 False 即可关闭 HTTP 日志

with log_model_http(model, enabled=HTTP_DEBUG) as chat_model:
    agent = create_deep_agent(model=chat_model)
    result = agent.invoke({"messages": [{"role": "user", "content": "什么是 LLM?"}]})

print(result["messages"][-1].text)
