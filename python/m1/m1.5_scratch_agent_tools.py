import warnings

warnings.filterwarnings("ignore", category=DeprecationWarning)
from pathlib import Path

from deepagents import create_deep_agent
from http_debug import log_model_http
from langchain_community.utilities import SQLDatabase
from langchain_core.tools import tool

from models import model

HTTP_DEBUG = True  # 改成 False 即可关闭 HTTP 日志

DB_PATH = Path(__file__).parent / "chinook.db"
db = SQLDatabase.from_uri(f"sqlite:///{DB_PATH}")

SYSTEM_PROMPT = """You are a SQL analyst with access to the Chinook music store database.

Rules:
- Use read_sql for SELECT queries.
- Do not modify the database.
- If a tool returns an error, revise the SQL and try again.
- Show your SQL in your final answer.
"""


@tool
def read_sql(query: str) -> str:
    """Run a read-only SELECT query against the Chinook music store database."""
    try:
        return str(db.run(query))
    except Exception as e:
        return f"Error: {e}"


with log_model_http(model, enabled=HTTP_DEBUG) as chat_model:
    agent = create_deep_agent(
        model=chat_model,
        name="SQL_Agent",
        tools=[read_sql],
        system_prompt=SYSTEM_PROMPT,
    )

    result = agent.invoke(
        {
            "messages": [
                {"role": "user", "content": "Which five genres have the most tracks?"}
            ]
        }
    )

print(f"\n\n\n")

for i, message in enumerate(result["messages"]):
    print(f"\n========== 第 {i + 1} 条消息 ==========")
    message.pretty_print()
