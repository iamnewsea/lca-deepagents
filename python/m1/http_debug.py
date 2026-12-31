"""为同步调用的 OpenAI 兼容模型打印 HTTP 日志。正文可能包含隐私信息。"""

import codecs
import sys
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
    print("\n请求体", file=sys.stderr)
    print(request.content.decode("utf-8", errors="replace"), file=sys.stderr)


class _LoggingStream(httpx.SyncByteStream):
    """边打印边转交原始字节，避免提前读完整个 SSE 响应。"""

    def __init__(self, stream):
        self.stream = stream

    def __iter__(self):
        # 一个中文字符的 UTF-8 字节可能分布在两个数据块中。
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        for chunk in self.stream:
            print(decoder.decode(chunk), end="", file=sys.stderr, flush=True)
            yield chunk
        print(decoder.decode(b"", final=True), file=sys.stderr)

    def close(self):
        self.stream.close()


def _log_response(response: httpx.Response):
    print("\n========== HTTP 响应 ==========", file=sys.stderr)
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
    print("\n响应体", file=sys.stderr)
    if (
        response.is_stream_consumed
        or response.headers.get("content-encoding", "identity") != "identity"
    ):
        # 如果服务器仍然压缩了响应，让 HTTPX 解压并缓存，供 SDK 继续读取。
        response.read()
        print(response.text, file=sys.stderr)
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
