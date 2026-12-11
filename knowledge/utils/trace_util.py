"""查询链路 Trace 落盘工具

用于单节点消融实验：把每个阶段（召回 / HyDE / 融合 / 重排）的候选列表
落到 jsonl 文件，从而能回答"某条切片在召回后、融合后、重排后还在不在"。

开关：
    TRACE_ENABLE=true    开启（默认关闭，避免污染生产）
    TRACE_DIR=路径       落盘目录（默认 ./temp_data/trace）

每个 task_id 一个文件：{TRACE_DIR}/{task_id}.jsonl
每行一个阶段的快照，按写入顺序即执行顺序。

用法（在节点内）：
    from knowledge.utils.trace_util import dump_stage, dump_final
    dump_stage("embedding", state.get("task_id"), state.get("embedding_chunks"))
"""

import json
import os
import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

_DEFAULT_DIR = "./temp_data/trace"


def trace_enabled() -> bool:
    """是否开启 trace。每次调用都读环境变量，便于运行期切换。"""
    return os.getenv("TRACE_ENABLE", "false").strip().lower() in ("1", "true", "yes", "on")


def _trace_dir() -> Path:
    """解析落盘目录。

    相对路径统一解析到项目根目录（knowledge/ 的上一级）下的位置，
    避免因进程工作目录不同而漂移到意外位置。
    也支持通过 TRACE_DIR 传绝对路径。
    """
    raw = os.getenv("TRACE_DIR", _DEFAULT_DIR)
    p = Path(raw)
    if p.is_absolute():
        return p
    # knowledge/utils/trace_util.py -> knowledge/utils -> knowledge
    project_root = Path(__file__).resolve().parent.parent
    return (project_root / p).resolve()


def _extract_row(rank: int, doc: Any) -> Optional[Dict[str, Any]]:
    """把不同节点的异构文档结构统一成一行快照。

    兼容三种结构：
        - Milvus 原始 hit:      {"chunk_id":..., "distance":..., "entity": {...}}
        - RRF/after entities:   {"chunk_id":..., "content":..., "title":...}
        - Rerank 后:            {"chunk_id":..., "content":..., "score":..., "source":...}
    """
    if not isinstance(doc, dict):
        return None

    # Milvus hit 结构：内容在 entity 里，分数在 distance
    entity = doc.get("entity")
    if isinstance(entity, dict) and entity:
        base = entity
        score = doc.get("distance", doc.get("score"))
    else:
        base = doc
        score = doc.get("score", doc.get("distance"))

    chunk_id = base.get("chunk_id")
    title = base.get("title") or doc.get("title") or doc.get("title_rrf") or ""

    # 统一分数字段为 float 或 None
    if isinstance(score, bool):
        score = None
    if score is not None:
        try:
            score = float(score)
        except (TypeError, ValueError):
            score = None

    return {
        "rank": rank,
        "chunk_id": str(chunk_id) if chunk_id not in (None, "") else None,
        "title": title,
        "score": score,
        "source": doc.get("source") or ("web" if doc.get("url") else "local"),
    }


def dump_stage(stage: str, task_id: Optional[str], docs: Any, note: str = "") -> None:
    """记录一个阶段的候选快照。

    :param stage: 阶段名，建议固定为 embedding / hyde / rrf / rerank
    :param task_id: 任务 id，用作文件名
    :param docs: 该阶段的候选列表
    :param note: 备注，可用于标记消融条件（如 "rerank=off"）
    """
    if not trace_enabled() or not task_id:
        return
    if not docs or not isinstance(docs, (list, tuple)):
        return

    try:
        rows: List[Dict[str, Any]] = []
        for i, doc in enumerate(docs, 1):
            row = _extract_row(i, doc)
            if row is not None:
                rows.append(row)

        payload = {
            "ts": datetime.datetime.now().isoformat(timespec="seconds"),
            "task_id": task_id,
            "stage": stage,
            "note": note,
            "count": len(rows),
            "chunk_ids": [r["chunk_id"] for r in rows if r["chunk_id"]],
            "docs": rows,
        }

        trace_dir = _trace_dir()
        trace_dir.mkdir(parents=True, exist_ok=True)
        with open(trace_dir / f"{task_id}.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
    except Exception as e:  # trace 失败绝不影响主流程
        import logging
        logging.getLogger(__name__).warning(f"trace 落盘失败 stage={stage}: {e}")


def dump_final(task_id: Optional[str], state: Dict[str, Any], note: str = "") -> None:
    """记录一次查询的最终结果摘要，便于与各阶段快照关联。

    只记录轻量信息，不落完整答案正文。
    """
    if not trace_enabled() or not task_id:
        return

    try:
        answer = state.get("answer") or ""
        payload = {
            "ts": datetime.datetime.now().isoformat(timespec="seconds"),
            "task_id": task_id,
            "stage": "final",
            "note": note,
            "query": state.get("original_query", ""),
            "rewritten_query": state.get("rewritten_query", ""),
            "item_names": state.get("item_names") or [],
            "is_stream": bool(state.get("is_stream")),
            "answer_len": len(answer),
            "answer_head": answer[:200],
        }

        trace_dir = _trace_dir()
        trace_dir.mkdir(parents=True, exist_ok=True)
        with open(trace_dir / f"{task_id}.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
    except Exception as e:
        import logging
        logging.getLogger(__name__).warning(f"trace 最终快照落盘失败: {e}")


if __name__ == "__main__":
    # 自检：解析三种文档结构
    samples = [
        {"chunk_id": 123, "distance": 0.738, "entity": {"chunk_id": 123, "title": "## 电阻测量", "content": "x"}},
        {"chunk_id": 456, "title": "## 直流电压测量", "content": "y"},
        {"content": "z", "title_rrf": "## 电池测试", "chunk_id": "789", "source": "local", "score": 0.92},
        {"url": "https://example.com", "title_rrf": "网页", "chunk_id": "", "source": "web"},
    ]
    print("=" * 60)
    for s in samples:
        print(_extract_row(1, s))
    print("=" * 60)
    os.environ["TRACE_ENABLE"] = "true"
    os.environ["TRACE_DIR"] = "./temp_data/trace_selftest"
    dump_stage("embedding", "selftest_001", samples, note="selftest")
    dump_final("selftest_001", {"original_query": "怎么测电阻", "answer": "步骤..."})
    print("自检写入完成，检查 temp_data/trace_selftest/selftest_001.jsonl")
