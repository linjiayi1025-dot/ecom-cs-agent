"""端到端评测：把意图、检索、兜底三层分开量化，而不是只报一个总准确率。

三个指标回答三个不同的问题：
  intent_accuracy      —— 分类器本身准不准
  retrieval_hit@1      —— 意图对了之后，检索是否找到了正确的那条知识
  e2e_auto_answer_rate —— 真正不需要人工介入的比例（这是业务最关心的）
  escalation_precision —— 转人工的样本里，有多大比例确实是该转的（不能瞎转）
"""
from __future__ import annotations

import json

import pandas as pd

from .agent import CustomerServiceAgent
from .config import DATA_PROC, DATA_RAW, REPORTS


def evaluate_agent(agent: CustomerServiceAgent, df: pd.DataFrame) -> dict:
    rows = []
    for _, r in df.iterrows():
        t = agent.respond(r["text"])
        rows.append({
            "text": r["text"],
            "gold_intent": r["intent"],
            "pred_intent": t.intent,
            "confidence": t.confidence,
            "escalated": t.escalated,
            "latency_ms": t.latency_ms,
            "top_source": t.sources[0]["q"] if t.sources else "",
            "top_source_intent": t.sources[0]["intent"] if t.sources else "",
            "reply": t.reply,
        })
    return pd.DataFrame(rows)


def summarize(detail: pd.DataFrame) -> dict:
    n = len(detail)
    intent_ok = (detail["pred_intent"] == detail["gold_intent"])
    auto = ~detail["escalated"]

    # 检索命中：不转人工且召回的第一条知识属于正确意图
    auto_rows = detail[auto]
    retrieval_hit = ((auto_rows["top_source_intent"] == auto_rows["gold_intent"])
                     & (auto_rows["top_source"] != "")).mean() if len(auto_rows) else 0.0

    # 转人工精确率：转人工的样本里，本应转的比例
    # 本应转 = 金标是 out_of_scope，或者分类器置信度本就低于阈值
    esc = detail[detail["escalated"]]
    esc_should = esc["gold_intent"].eq("out_of_scope") | \
        esc["confidence"].lt(detail.attrs.get("threshold", 0.40))
    esc_precision = esc_should.mean() if len(esc) else 1.0

    # 不该转却被转了（业务损失最大的一类）
    wrongly_escalated = detail[detail["escalated"] & detail["gold_intent"].ne("out_of_scope")]

    return {
        "n": n,
        "intent_accuracy": round(float(intent_ok.mean()), 4),
        "auto_answer_rate": round(float(auto.mean()), 4),
        "retrieval_hit_at_1": round(float(retrieval_hit), 4),
        "escalation_rate": round(float(detail["escalated"].mean()), 4),
        "escalation_precision": round(float(esc_precision), 4),
        "wrongly_escalated": int(len(wrongly_escalated)),
        "avg_latency_ms": round(float(detail["latency_ms"].mean()), 3),
        "p95_latency_ms": round(float(detail["latency_ms"].quantile(0.95)), 3),
    }


def main() -> None:
    agent = CustomerServiceAgent()
    detail = evaluate_agent(agent, pd.read_csv(DATA_RAW / "test.csv",
                                              dtype={"text": str, "intent": str}))
    detail.attrs["threshold"] = agent.threshold
    stats = summarize(detail)

    detail.to_csv(DATA_PROC / "e2e_detail.csv", index=False, encoding="utf-8")
    (DATA_PROC / "e2e_summary.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    print("端到端评测（主评测测试集）")
    print("-" * 46)
    for k, v in stats.items():
        print(f"  {k:24s} {v}")

    print("\n各意图的自动处理情况：")
    detail["correct"] = detail["pred_intent"] == detail["gold_intent"]
    g = detail.groupby("gold_intent").agg(
        n=("text", "size"),
        intent_acc=("correct", "mean"),
        escalated=("escalated", "sum"),
    )
    g["escalate_rate"] = (g["escalated"] / g["n"]).round(3)
    g["intent_acc"] = g["intent_acc"].round(3)
    print(g.to_string())


if __name__ == "__main__":
    main()
