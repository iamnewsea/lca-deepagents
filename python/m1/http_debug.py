"""为同步调用的 OpenAI 兼容模型打印 HTTP 日志。正文可能包含隐私信息。"""

import json
import sys
from collections import defaultdict
from contextlib import contextmanager

import httpx

_SENSITIVE = (
    "authorization",
    "cookie",
    "key",
    "token",
    "secret",
    "signature",
    "password",
)


def _log_fields(fields):
    for name, value in fields.multi_items():
        if any(word in name.lower() for word in _SENSITIVE):
            value = "***"
        print(f"{name}: {value}", file=sys.stderr)


def _log_request(request: httpx.Request):
    print("\n========== HTTP 请求 ==========", file=sys.stderr)
    print(
        request.method, request.url.copy_with(userinfo=b"", query=None), file=sys.stderr
    )
    print("查询参数" if request.url.params else "查询参数（无）", file=sys.stderr)
    _log_fields(request.url.params)
    # print("请求头", file=sys.stderr)
    # _log_fields(request.headers)
    print("\n请求体：", file=sys.stderr)
    print(request.content.decode("utf-8", errors="replace"), file=sys.stderr)


def _format_tool_call(name: str, arguments: str) -> str:
    """工具参数也是分片传输的 JSON，拼完整后再还原 SQL 中的换行等字符。"""
    try:
        args = json.loads(arguments)
    except json.JSONDecodeError:
        args = arguments
    if isinstance(args, dict):
        if name == "read_sql" and isinstance(args.get("query"), str):
            args = args["query"]
        else:
            args = json.dumps(args, ensure_ascii=False, indent=2)
    return f"调用工具 {name}\n{args}".rstrip()


def _payloads(body: str):
    """普通响应只有一份 JSON，流式响应的每个 data 行是一份 JSON。"""
    if not body.startswith(("data:", "event:", ":", "id:", "retry:")):
        yield body
        return
    for line in body.splitlines():
        if line.startswith("data:"):
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            if payload:
                yield payload


def _format_response_body(body: str) -> str:
    """合并每个候选回答的正文和工具调用，忽略计费信息等元数据。"""
    text = defaultdict(list)
    calls = {}
    for payload in _payloads(body.strip()):
        data = json.loads(payload)
        if "error" in data:
            error = data["error"]
            return str(
                error.get("message", error) if isinstance(error, dict) else error
            )
        if "choices" not in data and "usage" not in data:
            return payload
        for choice in data.get("choices") or []:
            index = choice.get("index", 0)
            message = choice.get("delta") or choice.get("message") or {}
            content = message.get("content") or message.get("refusal")
            if isinstance(content, str):
                text[index].append(content)
            # 同一轮可能并行调用多个工具，按索引分别拼接，避免串在一起。
            for i, call in enumerate(message.get("tool_calls") or []):
                key = (index, call.get("index", i))
                function = call.get("function") or {}
                parts = calls.setdefault(key, {"name": [], "arguments": []})
                parts["name"].append(function.get("name") or "")
                parts["arguments"].append(function.get("arguments") or "")

    lines = ["".join(parts) for parts in text.values()]
    for parts in calls.values():
        lines.append(
            _format_tool_call("".join(parts["name"]), "".join(parts["arguments"]))
        )
    return "\n".join(lines)


def _print_response_body(body: str):
    try:
        output = _format_response_body(body)
    except (ValueError, TypeError, AttributeError):
        # 非 JSON 错误页或意外的响应格式也要可见，不能中断 SDK 读取。
        output = body
    print(output, file=sys.stderr)


class _LoggingStream(httpx.SyncByteStream):
    """原样转交每个数据块，只在本轮响应结束后合并打印。"""

    def __init__(self, stream):
        self.stream = stream
        self.body = bytearray()

    def __iter__(self):
        for chunk in self.stream:
            self.body.extend(chunk)
            yield chunk

    def close(self):
        # SDK 收到 [DONE] 就可能停止迭代，统一在关闭时输出。
        self.stream.close()
        if self.body:
            _print_response_body(self.body.decode("utf-8", errors="replace"))
            self.body.clear()


def _log_response(response: httpx.Response):
    # print("\n========== HTTP 响应 ==========", file=sys.stderr)
    # print(
    #     response.http_version,
    #     response.status_code,
    #     response.reason_phrase,
    #     file=sys.stderr,
    # )
    # print("响应头", file=sys.stderr)
    # _log_fields(response.headers)
    #
    # print("响应体不打印日志！", file=sys.stderr)
    # print("", file=sys.stderr)
    print("\n响应体：", file=sys.stderr)
    if (
        response.is_stream_consumed
        or response.headers.get("content-encoding", "identity") != "identity"
    ):
        # 如果服务器仍然压缩了响应，让 HTTPX 解压并缓存，供 SDK 继续读取。
        response.read()
        _print_response_body(response.text)
    else:
        response.stream = _LoggingStream(response.stream)


@contextmanager
def log_model_http(model, *, enabled=True):
    if not enabled:
        yield model
        return

    hooks = {"request": [_log_request], "response": [_log_response]}
    with httpx.Client(
        event_hooks=hooks,
        headers={"Accept-Encoding": "identity"},
        follow_redirects=True,
    ) as client:
        # 只替换当前脚本使用的客户端，不修改 models.py 中的共享模型。
        sdk = model.root_client.with_options(http_client=client)
        yield model.model_copy(
            update={
                "http_client": client,
                "root_client": sdk,
                "client": sdk.chat.completions,
            }
        )
