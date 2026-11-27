"""项目全局配置：路径、意图体系、随机种子。"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

for _p in (DATA_RAW, DATA_PROC, REPORTS, FIGURES):
    _p.mkdir(parents=True, exist_ok=True)

SEED = 42

# 意图体系：跨境电商客服场景。key 为英文标识，value 为中文名。
INTENTS = {
    "logistics":    "物流查询",
    "return_refund": "退换货",
    "size_advice":  "尺码咨询",
    "product_info": "商品咨询",
    "payment":      "支付问题",
    "promo":        "优惠活动",
    "account":      "账号问题",
    "complaint":    "投诉建议",
}

INTENT_NAMES = list(INTENTS.values())
INTENT_TO_ID = {k: i for i, k in enumerate(INTENTS)}
ID_TO_INTENT = {i: k for k, i in INTENT_TO_ID.items()}

# 低置信度时转人工的阈值。由 scripts/tune_threshold.py 在验证集上扫描得出：
# SVM 的 softmax 概率被 9 个类别摊薄，绝对值天然偏低，0.45 会把大量正确样本误转人工。
# 0.42 是"自动处理率 >= 95% 且自动处理准确率 >= 99%"约束下的最保守取值。
DEFAULT_CONFIDENCE_THRESHOLD = 0.40
