"""单节点消融对比脚本

用途：基于 trace 落盘文件，对比 baseline 与 ablation 两轮实验的
      检索链路差异，回答"某条切片是在哪一步被淘汰的"。

前提：
    TRACE_ENABLE=true 且两次实验产出的 jsonl 文件分别在两个目录。

用法：
    # 1) baseline（全开）
    $env:TRACE_ENABLE="true"; $env:TRACE_DIR="./temp_data/trace/baseline"
    python test/ablation/run_ablation.py --run

    # 2) ablation（关掉 rerank）
    $env:ENABLE_RERANK="false"; $env:TRACE_DIR="./temp_data/trace/rerank_off"
    python test/ablation/run_ablation.py --run

    # 3) 对比
    python test/ablation/run_ablation.py --compare

注意：本脚本只读 trace 文件，不改动项目代码。
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

STAGES = ["embedding", "hyde", "rrf", "rerank_sorted", "rerank"]


# ==================================================================
#                         读取 trace
# ==================================================================
def load_trace(trace_dir: Path) -> Dict[str, Dict[str, Any]]:
    """加载一个目录下的所有 trace 文件。

    :return: {task_id: {stage: payload, "final": payload}}
    """
    result: Dict[str, Dict[str, Any]] = {}
    if not trace_dir.exists():
        return result

    for fp in sorted(trace_dir.glob("*.jsonl")):
        task_id = fp.stem
        stages: Dict[str, Any] = {}
        for line in fp.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            stages[payload.get("stage", "?")] = payload
        if stages:
            result[task_id] = stages
    return result


# ==================================================================
#                      指标计算
# ==================================================================
def hit_rank(docs: List[Dict[str, Any]], golds: List[str]) -> Optional[int]:
    """返回任一 gold 命中的最早名次（1-based），未命中返回 None。

    支持两种匹配方式：
        1. chunk_id 精确匹配（gold 里给的是 chunk_id）
        2. title 精确匹配（gold 里给的是切片标题，测试集默认用这个）
    因为 chunk_id 是 Milvus auto_id 生成的运行时值，测试集无法预先知道，
    所以按 title 匹配是默认路径。
    """
    if not golds:
        return None
    gold_set = {str(g).strip() for g in golds if str(g).strip()}
    if not gold_set:
        return None

    best: Optional[int] = None
    for i, doc in enumerate(docs, 1):
        cid = doc.get("chunk_id")
        title = (doc.get("title") or "").strip()
        if (cid is not None and str(cid) in gold_set) or (title and title in gold_set):
            if best is None:
                best = i
    return best


def recall_at_k(docs: List[Dict[str, Any]], golds: List[str], k: int) -> int:
    r = hit_rank(docs, golds)
    return 1 if r is not None and r <= k else 0


def mrr(docs: List[Dict[str, Any]], golds: List[str]) -> float:
    r = hit_rank(docs, golds)
    return 1.0 / r if r else 0.0


# ==================================================================
#                      对比分析
# ==================================================================
def compare(base: Dict[str, Dict[str, Any]],
            ablation: Dict[str, Dict[str, Any]],
            gold_map: Dict[str, List[str]]) -> None:
    """对比两轮实验。

    :param gold_map: {original_query: [gold 标识, ...]}（title 或 chunk_id 均可）
    """
    common = sorted(set(base) & set(ablation))
    if not common:
        print("⚠️  两轮实验没有共同 task_id，无法对比。")
        print(f"   baseline 有 {len(base)} 条，ablation 有 {len(ablation)} 条")
        return

    print("=" * 78)
    print(f"对比 {len(common)} 条样本（baseline vs ablation）")
    print("=" * 78)

    # 各阶段的命中情况
    print(f"\n{'阶段':<16}{'baseline 命中':<18}{'ablation 命中':<18}{'变化'}")
    print("-" * 78)
    for stage in STAGES:
        b_hits = a_hits = b_total = a_total = 0
        for tid in common:
            query = base[tid].get("final", {}).get("query", "")
            golds = gold_map.get(query) or []
            if not golds:
                continue
            b_payload = base[tid].get(stage)
            a_payload = ablation[tid].get(stage)
            if b_payload:
                b_total += 1
                if hit_rank(b_payload.get("docs", []), golds):
                    b_hits += 1
            if a_payload:
                a_total += 1
                if hit_rank(a_payload.get("docs", []), golds):
                    a_hits += 1
        if b_total or a_total:
            b_str = f"{b_hits}/{b_total}"
            a_str = f"{a_hits}/{a_total}"
            delta = (a_hits - b_hits)
            sign = "+" if delta > 0 else ""
            print(f"{stage:<16}{b_str:<18}{a_str:<18}{sign}{delta}")

    # Recall@K 与 MRR（以最终 rerank 阶段为准）
    print(f"\n{'=' * 78}")
    print("最终上下文质量（rerank 阶段）")
    print("=" * 78)
    for name, traces in (("baseline", base), ("ablation", ablation)):
        rs = {1: 0, 3: 0, 5: 0, 10: 0}
        mrr_sum = 0.0
        n = 0
        for tid in common:
            query = traces[tid].get("final", {}).get("query", "")
            golds = gold_map.get(query) or []
            payload = traces[tid].get("rerank")
            if not golds or not payload:
                continue
            docs = payload.get("docs", [])
            n += 1
            for k in rs:
                rs[k] += recall_at_k(docs, golds, k)
            mrr_sum += mrr(docs, golds)
        if n:
            parts = "  ".join(f"R@{k}={rs[k]}/{n}" for k in (1, 3, 5, 10))
            print(f"  {name:<10}{parts}   MRR={mrr_sum / n:.3f}")

    # 逐条定位"在哪一步丢的"
    print(f"\n{'=' * 78}")
    print("逐条诊断：gold 切片在哪一步被淘汰")
    print("=" * 78)
    lost_stage = {}
    for tid in common:
        query = base[tid].get("final", {}).get("query", "")
        golds = gold_map.get(query) or []
        if not golds:
            continue
        chain = []
        first_miss = None
        for stage in STAGES:
            payload = base[tid].get(stage)
            if not payload:
                chain.append(f"{stage}=N/A")
                continue
            r = hit_rank(payload.get("docs", []), golds)
            chain.append(f"{stage}={'#' + str(r) if r else 'MISS'}")
            if r is None and first_miss is None:
                first_miss = stage
        if first_miss:
            lost_stage[first_miss] = lost_stage.get(first_miss, 0) + 1
        print(f"\n  [{tid[:12]}] {query[:40]}")
        print(f"    " + "  →  ".join(chain))

    if lost_stage:
        print(f"\n{'=' * 78}")
        print("淘汰位置汇总（baseline）")
        print("=" * 78)
        for stage, cnt in sorted(lost_stage.items(), key=lambda x: -x[1]):
            print(f"  {stage:<16}{cnt} 条")


# ==================================================================
#                      执行查询（采集 trace）
# ==================================================================
def run_queries(testset_csv: Path, limit: int = 0) -> None:
    """按测试集逐条跑查询，采集 trace。

    需要项目依赖可用（Milvus / LLM / embedding 服务在线）。
    """
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

    from knowledge.processor.query_process.main_graph import query_app
    from knowledge.processor.query_process.state import create_default_state

    rows = []
    with open(testset_csv, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            rows.append(row)
    if limit:
        rows = rows[:limit]

    print(f"准备执行 {len(rows)} 条查询")
    for i, row in enumerate(rows, 1):
        question = row.get("question", "").strip()
        if not question:
            continue
        task_id = f"abl_{i:03d}"
        try:
            state = create_default_state(
                original_query=question,
                session_id="ablation_session",
                task_id=task_id,
                is_stream=False,
            )   # 每次新建，避免节点原地改 state 导致串数据
            query_app.invoke(state)
            print(f"  [{i}/{len(rows)}] OK   {question[:36]}")
        except Exception as e:
            print(f"  [{i}/{len(rows)}] FAIL {question[:36]} -> {e}")


# ==================================================================
#                          入口
# ==================================================================
def load_gold(testset_csv: Path) -> Dict[str, List[str]]:
    """从测试集读 {question: [gold 标识, ...]}。

    优先使用 gold_chunk_id 列（若存在），否则用 gold_chunk_title。
    gold_chunk_title 支持用 ';' 分隔多个切片标题。
    """
    gold: Dict[str, List[str]] = {}
    if not testset_csv.exists():
        return gold

    with open(testset_csv, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            q = (row.get("question") or "").strip()
            if not q:
                continue

            # 优先 chunk_id，其次 title
            gid = (row.get("gold_chunk_id") or "").strip()
            if gid:
                gold[q] = [gid]
                continue

            gt = (row.get("gold_chunk_title") or "").strip()
            if gt:
                parts = [p.strip() for p in gt.split(";") if p.strip()]
                if parts:
                    gold[q] = parts
    return gold


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true", help="执行查询采集 trace")
    ap.add_argument("--compare", action="store_true", help="对比两轮 trace")
    ap.add_argument("--testset", default="test/ablation/rag_testset_ablation.csv")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--baseline-dir", default="./temp_data/trace/baseline")
    ap.add_argument("--ablation-dir", default="./temp_data/trace/ablation")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[2]

    if args.run:
        run_queries(root / args.testset, args.limit)

    if args.compare:
        base = load_trace(Path(args.baseline_dir))
        abl = load_trace(Path(args.ablation_dir))
        gold = load_gold(root / args.testset)
        print(f"baseline trace: {len(base)} 条  |  ablation trace: {len(abl)} 条")
        print(f"gold 标注: {len(gold)} 条")
        compare(base, abl, gold)

    if not args.run and not args.compare:
        ap.print_help()


if __name__ == "__main__":
    main()
