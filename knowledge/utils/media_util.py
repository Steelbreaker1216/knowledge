"""本地图片路径 → 浏览器可访问 URL 的转换工具。

背景
----
导入流程里，图片上传 MinIO 失败时会降级为"保留本地绝对路径"，
于是切片内容中会出现形如：

    ![](D:\\...\\knowledge\\temp_data\\20261203\\05c7c92c\\xxx\\auto\\images\\a.jpg)

这类路径浏览器无法加载。本模块把它们统一转换成查询服务可提供的
静态资源地址 ``/media/<相对 temp_data 的路径>``。

约定
----
- 已经是 http(s) 地址：原样返回。
- 本地绝对路径且位于 ``temp_data`` 之下：转成 ``/media/...``。
- 其他情况（相对路径、越界路径）：返回 None，由调用方丢弃。
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Optional
from urllib.parse import quote

from knowledge.core.paths import get_local_base_dir

# 对外暴露的静态资源前缀，需与 query_router 里的挂载点保持一致
MEDIA_URL_PREFIX = "/media"

# 常见图片扩展名（用于判断是否为图片链接）
IMAGE_EXT_RE = re.compile(r"\.(png|jpe?g|gif|webp|bmp|svg)(\?|#|$)", re.I)


def is_http_url(value: str) -> bool:
    """是否为 http(s) 绝对地址。"""
    return bool(re.match(r"^https?://", (value or "").strip(), re.I))


def is_image_path(value: str) -> bool:
    """是否看起来是一个图片地址/路径。"""
    return bool(IMAGE_EXT_RE.search((value or "").strip()))


def _quote_path(rel_posix: str) -> str:
    """对路径逐段做 URL 编码，保留 '/' 分隔符。"""
    parts = [quote(p, safe="") for p in rel_posix.split("/") if p]
    return "/".join(parts)


def to_public_url(raw: Optional[str], base_dir: Optional[str] = None) -> Optional[str]:
    """把本地图片路径转换为浏览器可访问的 URL。

    Args:
        raw: 原始地址，可能是 http(s) URL、Windows 绝对路径、POSIX 绝对路径。
        base_dir: 本地静态根目录，默认取 ``get_local_base_dir()``（即 temp_data）。

    Returns:
        可访问的 URL 字符串；无法转换时返回 None。
    """
    if not raw:
        return None

    value = str(raw).strip().strip('"').strip("'")
    if not value:
        return None

    # 1. 已是网络地址，直接返回
    if is_http_url(value):
        return value

    # 2. 归一化分隔符，便于跨平台比较
    normalized = value.replace("\\", "/")

    root = Path(base_dir or get_local_base_dir()).resolve()
    try:
        candidate = Path(value).resolve()
    except (OSError, ValueError):
        # 路径非法（例如包含空字节），放弃
        return None

    # 3. 必须位于静态根目录内部，避免把任意本地文件暴露出去
    try:
        rel = candidate.relative_to(root)
    except ValueError:
        return None

    rel_posix = str(rel).replace(os.sep, "/")
    if not rel_posix or rel_posix.startswith(".."):
        return None

    return f"{MEDIA_URL_PREFIX}/{_quote_path(rel_posix)}"


def rewrite_markdown_images(text: str, base_dir: Optional[str] = None) -> str:
    """把 Markdown 文本里的本地图片路径替换为可访问 URL。

    只处理 ``![alt](path)`` 形式，且 path 能成功转换时才替换；
    其他内容原样保留，保证不改动答案语义。
    """
    if not text:
        return text

    pattern = re.compile(r"(!\[[^\]]*\]\()([^)]+)(\))")

    def _repl(match: "re.Match[str]") -> str:
        head, raw_url, tail = match.group(1), match.group(2), match.group(3)
        converted = to_public_url(raw_url, base_dir=base_dir)
        if converted and converted != raw_url:
            return f"{head}{converted}{tail}"
        return match.group(0)

    return pattern.sub(_repl, text)


def collect_image_urls(text: str, base_dir: Optional[str] = None) -> list[str]:
    """从一段文本中收集可访问的图片 URL（去重保序）。

    覆盖两种写法：Markdown 图片语法、裸 http(s) 链接。
    """
    if not text:
        return []

    urls: list[str] = []
    seen: set[str] = set()

    def _add(candidate: Optional[str]) -> None:
        if not candidate:
            return
        if not is_image_path(candidate):
            return
        if candidate in seen:
            return
        seen.add(candidate)
        urls.append(candidate)

    for raw_url in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", text):
        _add(to_public_url(raw_url, base_dir=base_dir))

    for raw_url in re.findall(r"https?://[^\s<>\"'()]+", text):
        cleaned = raw_url.rstrip(".,;:!?)\"'>")
        _add(cleaned)

    return urls
