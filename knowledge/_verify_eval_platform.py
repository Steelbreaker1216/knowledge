"""评测中台（AQP / Langfuse）接入自检脚本。

用途：一次性确认本项目能否连上评测中台并真实上报 trace。
不需要启动 Web 服务，跑完打印结果即可。

用法（在 knowledge 目录下）::

    .\\.venv\\Scripts\\python.exe _verify_eval_platform.py

预期输出::

    enabled      : True
    auth_check   : True
    trace_id     : 一串 hex
    上报完成
"""

from __future__ import annotations

import os
import sys

# 允许直接以脚本方式运行（不依赖 PYTHONPATH）
_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from knowledge.utils.observability import tracing  # noqa: E402


def main() -> int:
    print("=" * 60)
    print("评测中台接入自检")
    print("=" * 60)
    print(f"LANGFUSE_HOST        : {os.getenv('LANGFUSE_HOST') or '(未设置，用默认值)'}")
    print(f"LANGFUSE_PUBLIC_KEY  : {'已设置' if os.getenv('LANGFUSE_PUBLIC_KEY') else '(未设置)'}")
    print(f"LANGFUSE_SECRET_KEY  : {'已设置' if os.getenv('LANGFUSE_SECRET_KEY') else '(未设置)'}")
    print("-" * 60)

    enabled = tracing.is_enabled()
    print(f"enabled      : {enabled}")

    if not enabled:
        print()
        print("埋点未启用。请先设置 LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY，例如：")
        print("  [Environment]::SetEnvironmentVariable('LANGFUSE_PUBLIC_KEY','pk-lf-...','Machine')")
        print("  [Environment]::SetEnvironmentVariable('LANGFUSE_SECRET_KEY','sk-lf-...','Machine')")
        print("  [Environment]::SetEnvironmentVariable('LANGFUSE_HOST','http://127.0.0.1:3000','Machine')")
        print()
        print("注意：这是预期行为——未配置密钥时业务功能完全不受影响。")
        return 0

    auth = tracing.auth_check()
    print(f"auth_check   : {auth}")
    if auth is False:
        print("鉴权失败：检查 public / secret 是否来自同一个项目。")
        return 1

    # 造一条带父子层级的假 trace，验证整条上报链路
    trace_id = None
    with tracing.request_trace(
            name="kb-verify",
            session_id="verify-session",
            user_id="verify-user",
            input={"query": "自检"},
            metadata={"source": "_verify_eval_platform.py"},
            tags=["shopkeeper-brain", "verify"],
    ) as root:
        trace_id = root.trace_id
        with tracing.span(name="verify-child", as_type="span", input={"step": 1}) as child:
            child.update(output={"ok": True})

    print(f"trace_id     : {trace_id}")
    tracing.flush()
    print("上报完成")
    print("-" * 60)
    print("去平台 Traces 页面按 Session = verify-session 过滤即可看到这条记录。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
