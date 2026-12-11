import math
from typing import List, Dict, Any

from knowledge.processor.query_process.base import BaseNode, setup_logging
from knowledge.processor.query_process.state import QueryGraphState
from knowledge.utils.client.ai_clients import AIClients
from knowledge.utils.trace_util import dump_stage


class RerankNode(BaseNode):
    name = "rerank"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        """执行重排序"""
        # 1. 获取 query
        user_query = state.get("rewritten_query", "") or state.get("original_query", "")

        # 2. 合并多源文档
        merged_multi_docs: List[Dict[str, Any]] = self._merge_multi_source_docs(state)

        # ===== 消融分支：跳过精排与断崖截断 =====
        # 说明：合并后的文档没有 score 字段，不能走 _cliff_cutoff，
        # 直接按 RRF 顺序取前 N 条。
        if not self.config.enable_rerank:
            self.logger.warning("[ABLATION] enable_rerank=False，跳过 Rerank 精排")
            state["reranked_docs"] = merged_multi_docs[: self.config.rerank_max_top_k]
            dump_stage("rerank", state.get("task_id"), state["reranked_docs"], note="rerank=off")
            return state
        # ========================================

        # 3. Rerank 精排
        reranked_docs: List[Dict[str, Any]] = self._rerank_merged_docs(user_query, merged_multi_docs)

        # trace：精排后但未截断，用于区分"重排压掉"和"截断砍掉"
        dump_stage("rerank_sorted", state.get("task_id"), reranked_docs)

        # 4. 动态 Top_K 截取(断崖检测)
        cutoff_docs = self._cliff_cutoff(reranked_docs)

        state["reranked_docs"] = cutoff_docs

        # trace：截断后的最终上下文
        dump_stage("rerank", state.get("task_id"), cutoff_docs)

        return state

    def _merge_multi_source_docs(self, state: QueryGraphState) -> List[Dict[str, Any]]:
        """合并本地 RRF 文档和 Web 搜索文档"""
        final_docs = []

        for rrf_doc in state.get('rrf_chunks') or []:
            content = rrf_doc.get('content', '').strip()
            if not content:
                continue
            format_rrf_doc = self._format_rrf_docs(
                content=content,
                title_rrf=rrf_doc.get('title', ''),
                chunk_id=rrf_doc.get('chunk_id', ''),
                url='',
                source="local"
            )
            final_docs.append(format_rrf_doc)

        for web_doc in state.get('web_search_docs') or []:
            if not isinstance(web_doc, dict):
                continue
            content = web_doc.get('content', '') or web_doc.get('snippet', '').strip()
            if not content:
                continue
            format_web_doc = self._format_rrf_docs(
                content=content,
                title_rrf=web_doc.get('title', ''),
                chunk_id='',
                url=web_doc.get('url', ''),
                source='web'
            )
            final_docs.append(format_web_doc)

        self.logger.info(f"收集到准备进行 Rerank 精排的文档 {len(final_docs)}")
        return final_docs

    def _format_rrf_docs(self, content: str, title_rrf: str, chunk_id: None, url: str, source: str) -> Dict[str, Any]:
        return {
            "content": content,
            "title_rrf": title_rrf,
            "chunk_id": chunk_id,
            "url": url,
            "source": source,
        }

    @staticmethod  # 避免实例方法调用时第一个参数传入self
    def _sigmoid(score: float) -> float:
        """归一化，将( -∞ , +∞ )   映射到 （0,1）
            exp(x) 就是以自然常数 e=2.71828 为底的指数函数
            exp(10) ≈ 22026  →  1 / (1 + 22026) ≈ 0.0000454  ≈ 0
            exp(-10) ≈ 0.0000454  →  1 / (1 + 0.0000454) ≈ 0.99995  ≈ 1
        """
        return 1.0 / (1.0 + math.exp(-score))

    def _rerank_merged_docs(self, user_query: str, merged_multi_docs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """使用 Reranker 模型对文档进行精排"""
        if not merged_multi_docs:
            return []

        rerank_client = AIClients.get_bge_m3_rerank_client()
        if rerank_client is None:
            # 修复：模型不可用时不能返回空列表，否则上下文全丢，
            # 退化为按原顺序截断，保证下游仍有参考资料。
            self.logger.error("重排序模型获取失败，退化为按原顺序截断")
            return [
                {**doc, "score": None}
                for doc in merged_multi_docs[: self.config.rerank_max_top_k]
            ]

        query_doc_content_pairs = [(user_query, doc.get('content')) for doc in merged_multi_docs]

        try:
            rerank_sores = rerank_client.compute_score(sentence_pairs=query_doc_content_pairs)

            # 单文档防护
            if isinstance(rerank_sores, (float, int)):
                rerank_sores = [rerank_sores]

            # 没做归一化处理,用于测试比较
            score_docs1 = [{**doc, "score": score} for doc, score in zip(merged_multi_docs, rerank_sores)]
            self.logger.debug(f"没做归一化处理:{score_docs1}")

            # 归一化处理
            score_docs = [{**doc, "score": self._sigmoid(score)} for doc, score in zip(merged_multi_docs, rerank_sores)]
            self.logger.debug(f"归一化处理:{score_docs}")

            sorted_score_docs = sorted(score_docs, key=lambda x: x["score"], reverse=True)
            self.logger.debug(f"排序后结果返回:{sorted_score_docs}")
            return sorted_score_docs
        except Exception as e:
            # 修复：异常时保底返回原顺序截断结果，避免 _cliff_cutoff 因 score=None 失控
            self.logger.error(f"Rerank 重排序失败，退化为按原顺序截断: {str(e)}")
            return [
                {**doc, "score": None}
                for doc in merged_multi_docs[: self.config.rerank_max_top_k]
            ]

    def _cliff_cutoff(self, reranked_docs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """断崖检测动态截断

        扫描所有相邻文档分数差，找到最大落差位置进行截断，
        同时保证返回数量落在 [lower_bound, upper_bound] 区间。

        断崖判定同时支持两种口径（满足其一即可）：
            - 绝对差：相邻分数差 >= rerank_gap_abs
            - 相对差：相邻分数相对跌幅 >= rerank_gap_rel

        参数:
            reranked_docs: 按分数降序排列的文档列表

        返回值:
            截断后的文档列表
        """
        if not reranked_docs:
            return []

        upper_bound = min(self.config.rerank_max_top_k, len(reranked_docs))

        if upper_bound <= 1:
            return reranked_docs[:upper_bound]

        # 修复：原先用 max，导致 lower_bound 恒等于 upper_bound，断崖永不生效
        lower_bound = min(self.config.rerank_min_top_k, upper_bound)

        # 所有分数都缺失（如 Rerank 服务降级）时，直接按上限截断
        scores = [doc.get("score") for doc in reranked_docs[:upper_bound]]
        if all(s is None for s in scores):
            self.logger.info("Rerank 分数全部缺失，按上限截断")
            return reranked_docs[:upper_bound]

        cut_off = upper_bound
        max_gap = 0.0

        for i in range(upper_bound - 1):
            current_score = reranked_docs[i].get("score")
            next_score = reranked_docs[i + 1].get("score")

            if current_score is None or next_score is None:
                continue

            # 绝对差
            gap = current_score - next_score
            # 相对差：相对当前分数的跌幅
            gap_rel = gap / current_score if current_score else 0.0

            is_cliff = (
                gap >= self.config.rerank_gap_abs
                or gap_rel >= self.config.rerank_gap_rel
            )

            if is_cliff and gap > max_gap:
                max_gap = gap
                cut_off = i + 1
                self.logger.info(
                    f"位置{cut_off}发生断崖，gap={gap:.4f}, rel={gap_rel:.2%}"
                )

        # 兜底：不管断崖在哪，至少保留 lower_bound 个
        cut_off = max(cut_off, lower_bound)

        # 修复：return 移出 for 循环，原先缩进在循环内导致只比较第一对分数
        return reranked_docs[:cut_off]


# ================================================================== #
#                        测试入口                                   #
# ================================================================== #

if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()
    setup_logging()

    print("=" * 60)
    print("开始测试: 重排序节点 (RerankNode)")
    print("=" * 60)

    mock_state = {
        "rewritten_query": "怎么测这块主板的短路问题？",
        "rrf_chunks": [
            {"chunk_id": "local_1", "title": "主板维修手册",
             "content": "主板短路通常表现为通电后风扇转一下就停，可以使用万用表的蜂鸣档测量。"},
            {"chunk_id": "local_2", "title": "闲聊",
             "content": "今天中午去吃猪脚饭吧，这块主板外观很漂亮。"},
        ],
        "web_search_docs": [
            {"url": "https://example.com/repair", "title": "短路查修指南",
             "snippet": "主板通电前先打各主供电电感的对地阻值，阻值偏低就是短路。"},
            {"url": "https://example.com/news", "title": "科技新闻",
             "snippet": "苹果发布新款手机，A系列芯片性能提升20%。"},
        ],
    }

    print("【输入状态】:")
    print(f"  查询: {mock_state['rewritten_query']}")
    print(f"  本地文档: {len(mock_state['rrf_chunks'])} 篇")
    print(f"  网络文档: {len(mock_state['web_search_docs'])} 篇")
    print("-" * 60)

    node = RerankNode()
    result = node.process(mock_state)

    print("\n【重排序结果】:")
    for i, doc in enumerate(result["reranked_docs"], 1):
        score = doc.get('score')
        score_str = f"{score:.4f}" if score is not None else "N/A"
        print(f"[{i}] score={score_str} | {doc['source']:5} | {doc['content'][:50]}...")

    print("-" * 60)
    print("测试完成")
