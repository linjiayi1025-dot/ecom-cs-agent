"""客服 Agent 的编排层：意图识别 -> 知识检索 -> 生成回复 -> 兜底转人工。

设计原则是「能确定性解决的绝不交给模型」：

  1. 意图分类用本地模型（~0.02ms），不用 LLM —— 快、免费、可复现
  2. 知识检索用 BM25，不用向量 —— 知识库小，收益覆盖不了成本
  3. LLM 只做两件事：把检索结果改写成自然的回复；以及处理低置信度时的兜底
  4. 置信度低于阈值直接转人工，不让模型硬答

这样在演示和评测时都不依赖外部 API，可离线跑通；接 LLM 只是可选增强。
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

from .classifier import IntentClassifier
from .config import DEFAULT_CONFIDENCE_THRESHOLD, ID_TO_INTENT, INTENTS
from .knowledge import FAQRetriever


@dataclass
class Turn:
    user: str
    intent: str
    confidence: float
    reply: str
    sources: list[dict] = field(default_factory=list)
    escalated: bool = False
    latency_ms: float = 0.0
    used_llm: bool = False


TEMPLATE_REPLY = {
    "logistics":    "您好，关于物流问题：{answer}",
    "return_refund": "您好，关于退换货：{answer}",
    "size_advice":  "您好，关于尺码选择：{answer}",
    "product_info": "您好，关于商品信息：{answer}",
    "payment":      "您好，关于支付问题：{answer}",
    "promo":        "您好，关于优惠活动：{answer}",
    "account":      "您好，关于账号问题：{answer}",
    "complaint":    "非常抱歉给您带来不好的体验，{answer}",
    "out_of_scope": "抱歉，我暂时无法理解您的问题，正在为您转接人工客服。",
}

ESCALATE_REPLY = "您的问题需要更专业的人工协助，正在为您转接人工客服，请稍候。"


class CustomerServiceAgent:
    def __init__(self, threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
                 use_llm: bool = False):
        self.clf = IntentClassifier(threshold=threshold)
        self.retriever = FAQRetriever()
        self.threshold = threshold
        self.use_llm = use_llm and bool(os.getenv("LLM_API_KEY"))
        self.history: list[Turn] = []

    # ---------------------------------------------------------- 核心流程
    def respond(self, text: str) -> Turn:
        t0 = time.perf_counter()

        pred = self.clf.predict(text)
        intent = pred["intent"]
        conf = pred["confidence"]

        # 1) 拒识 / 低置信度 -> 转人工
        if intent == "out_of_scope" or conf < self.threshold:
            turn = Turn(user=text, intent=intent, confidence=conf,
                        reply=ESCALATE_REPLY, escalated=True)
            turn.latency_ms = (time.perf_counter() - t0) * 1000
            self.history.append(turn)
            return turn

        # 2) 检索知识
        hits = self.retriever.search(text, intent=intent)

        # 3) 检索不到足够相关的内容 -> 转人工，不让模型编
        if not hits or hits[0]["raw_score"] < 1.0:
            turn = Turn(user=text, intent=intent, confidence=conf,
                        reply=ESCALATE_REPLY, escalated=True, sources=hits)
            turn.latency_ms = (time.perf_counter() - t0) * 1000
            self.history.append(turn)
            return turn

        best = hits[0]
        reply = TEMPLATE_REPLY.get(intent, "{answer}").format(answer=best["a"])
        used_llm = False

        if self.use_llm:
            try:
                reply = self._polish(text, best, intent)
                used_llm = True
            except Exception:
                pass  # LLM 不可用时静默降级到模板回复

        turn = Turn(user=text, intent=intent, confidence=conf, reply=reply,
                    sources=hits[:2], used_llm=used_llm)
        turn.latency_ms = (time.perf_counter() - t0) * 1000
        self.history.append(turn)
        return turn

    # ---------------------------------------------------------- 可选 LLM 改写
    def _polish(self, query: str, hit: dict, intent: str) -> str:
        """用 LLM 把标准答案改写成贴合用户问法的自然回复。

        刻意约束：只能基于给定答案改写，不得引入新事实。这是客服场景的红线。
        """
        from openai import OpenAI
        client = OpenAI(base_url=os.getenv("LLM_BASE_URL"),
                        api_key=os.getenv("LLM_API_KEY"))
        resp = client.chat.completions.create(
            model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
            temperature=0.3,
            messages=[
                {"role": "system", "content":
                 "你是电商客服。请用给定的事实回答用户，可以换更自然的说法，"
                 "但绝对不能添加事实中没有的信息。回复控制在 80 字以内。"},
                {"role": "user", "content":
                 f"用户问：{query}\n\n事实依据：{hit['a']}"},
            ],
        )
        return resp.choices[0].message.content.strip()


def demo() -> None:
    agent = CustomerServiceAgent()
    samples = [
        "我的快递到哪了",
        "退款多久能到账",
        "我160 50公斤穿什么码",
        "我要投诉你们客服",
        "今天天气不错",
        "我账号登不上了",
    ]
    for q in samples:
        t = agent.respond(q)
        print(f"\n用户: {q}")
        print(f"  意图: {ID_TO_INTENT.get(t.intent, t.intent)} "
              f"({t.confidence:.2f})  转人工={t.escalated}  {t.latency_ms:.1f}ms")
        print(f"  回复: {t.reply}")


if __name__ == "__main__":
    demo()
