"""客服知识库与检索。

意图识别只解决"用户想干什么"，还需要回答"具体怎么答"——这一步是检索。
实现走的是线上最常用的两段式：先 BM25 粗排（快、无依赖），再规则重排。
之所以不用向量检索：这份知识库只有几十条，向量模型的收益覆盖不了引入
embedding 服务和延迟的代价。报告里记录了这条选型理由。

数据用 FAQ 对的形式，一条 = 一个标准问题 + 标准答案 + 所属意图。
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from .features import normalize

# ---------------------------------------------------------------- 知识库

FAQ: list[dict] = [
    # 物流
    {"intent": "logistics", "q": "快递一般多久能到",
     "a": "国内订单一般 3-5 个工作日送达，偏远地区 5-7 个工作日。海外订单 7-15 个工作日。"},
    {"intent": "logistics", "q": "怎么查询物流轨迹",
     "a": "在「我的订单」中点击对应订单的「查看物流」即可看到实时轨迹。"},
    {"intent": "logistics", "q": "为什么物流信息不更新",
     "a": "物流信息通常在揽收后 24 小时内更新。超过 48 小时未更新，请联系客服协助催单。"},
    {"intent": "logistics", "q": "可以修改收货地址吗",
     "a": "未发货的订单可在「我的订单」中自助修改地址；已发货的订单需联系快递公司改派。"},
    {"intent": "logistics", "q": "包裹显示签收但没收到",
     "a": "请先确认是否为家人代收或放至快递柜。若确认未收到，请在签收后 48 小时内联系客服，我们将协助核查。"},
    {"intent": "logistics", "q": "可以指定快递公司吗",
     "a": "目前系统默认分配快递公司，暂不支持指定。如对时效有要求，可在下单备注中说明。"},

    # 退换货
    {"intent": "return_refund", "q": "七天无理由退货怎么算",
     "a": "自签收之日起 7 天内（含第 7 天）可申请无理由退货，商品需吊牌完好、不影响二次销售。"},
    {"intent": "return_refund", "q": "退货运费谁承担",
     "a": "质量问题由商家承担来回运费；非质量问题的无理由退货，运费由买家承担，购买了运费险可报销。"},
    {"intent": "return_refund", "q": "退款多久到账",
     "a": "仓库验收通过后 1-3 个工作日原路退回。微信/支付宝一般当日到账，银行卡需 3-7 个工作日。"},
    {"intent": "return_refund", "q": "怎么申请退货",
     "a": "进入「我的订单」→ 选择商品 → 点击「申请售后」→ 选择退货退款 → 填写原因并提交。"},
    {"intent": "return_refund", "q": "换货需要重新下单吗",
     "a": "不需要。在售后页面选择「换货」，选择目标规格后寄回原商品，仓库收到后直接寄出新商品。"},
    {"intent": "return_refund", "q": "商品有质量问题怎么处理",
     "a": "请在收到货 48 小时内拍照上传，经核实后由商家承担运费并提供退换或补偿方案。"},

    # 尺码
    {"intent": "size_advice", "q": "怎么选尺码",
     "a": "请参考商品详情页的尺码表，按身高体重对照选择。介于两码之间建议选大一码。"},
    {"intent": "size_advice", "q": "尺码偏大还是偏小",
     "a": "不同款式版型不同，详情页「尺码说明」会标注偏大/偏小。欧美版型通常偏大一码。"},
    {"intent": "size_advice", "q": "鞋子尺码怎么换算",
     "a": "女鞋 38 码对应脚长 24cm，男鞋 41 码对应脚长 25.5cm。详情页附有完整换算表。"},
    {"intent": "size_advice", "q": "衣服会缩水吗",
     "a": "纯棉面料首次洗涤可能缩水 2-3%，建议冷水手洗、避免高温烘干。混纺面料基本不缩水。"},
    {"intent": "size_advice", "q": "有加大码吗",
     "a": "部分款式提供 XXL 及以上尺码，可在商品页筛选「大码」查看。若无对应尺码表示暂未生产。"},

    # 商品
    {"intent": "product_info", "q": "商品是什么材质",
     "a": "材质成分在商品详情页「产品参数」中标注，含面料成分与含量比例。"},
    {"intent": "product_info", "q": "有没有其他颜色",
     "a": "商品页可切换的颜色即当前全部在售颜色，未显示的颜色表示暂时无货。"},
    {"intent": "product_info", "q": "商品什么时候补货",
     "a": "补货周期通常 7-15 天。可在商品页点击「到货提醒」，补货后会推送通知。"},
    {"intent": "product_info", "q": "商品是正品吗",
     "a": "平台所有商品均为品牌直供或授权渠道，支持专柜验货，假一赔十。"},
    {"intent": "product_info", "q": "怎么洗涤保养",
     "a": "请参考商品洗标。一般建议冷水手洗、阴凉处平铺晾干，避免暴晒和漂白。"},

    # 支付
    {"intent": "payment", "q": "支持哪些支付方式",
     "a": "支持微信、支付宝、银行卡、信用卡及花呗分期。海外用户支持 PayPal。"},
    {"intent": "payment", "q": "付款失败怎么办",
     "a": "请检查银行卡余额与限额，或更换支付方式重试。若扣款成功但订单未生成，请联系客服。"},
    {"intent": "payment", "q": "扣款了但订单没生成",
     "a": "这通常是支付通道延迟，款项会在 24 小时内自动退回。请勿重复下单，可联系客服加急处理。"},
    {"intent": "payment", "q": "可以开发票吗",
     "a": "支持开具电子发票。在订单完成后进入「订单详情」→「申请发票」填写抬头即可。"},
    {"intent": "payment", "q": "重复支付了怎么退款",
     "a": "重复支付的款项会在 1-3 个工作日内自动原路退回，无需申请。"},

    # 优惠
    {"intent": "promo", "q": "现在有什么优惠活动",
     "a": "首页「活动专区」展示当前所有优惠。新人首单可领新人券，会员享额外折扣。"},
    {"intent": "promo", "q": "优惠券怎么用",
     "a": "结算页「优惠券」处选择可用券即可抵扣，需满足券面门槛金额。每单限用一张。"},
    {"intent": "promo", "q": "优惠券能叠加吗",
     "a": "优惠券之间不可叠加，但可与满减活动同享。具体以结算页显示为准。"},
    {"intent": "promo", "q": "下单后降价了能补差价吗",
     "a": "签收后 7 天内商品降价，可申请价格保护，差价以优惠券形式返还。"},
    {"intent": "promo", "q": "优惠券过期了怎么办",
     "a": "优惠券过期后不可恢复。部分活动券会在活动结束后统一补发，请留意站内通知。"},

    # 账号
    {"intent": "account", "q": "忘记密码怎么办",
     "a": "在登录页点击「忘记密码」，通过绑定手机号或邮箱验证后重置。"},
    {"intent": "account", "q": "怎么修改绑定手机号",
     "a": "进入「设置」→「账号与安全」→「手机号」→ 验证原手机号后更换新号码。"},
    {"intent": "account", "q": "收不到验证码",
     "a": "请检查手机号是否正确、是否被拦截软件屏蔽。若 5 分钟内仍未收到，可切换语音验证码。"},
    {"intent": "account", "q": "账号被冻结了怎么办",
     "a": "账号冻结通常因异常登录或违规操作触发。请联系在线客服核验身份后解冻。"},
    {"intent": "account", "q": "怎么注销账号",
     "a": "进入「设置」→「账号与安全」→「注销账号」。注销前需结清所有订单并解绑支付方式。"},

    # 投诉
    {"intent": "complaint", "q": "如何投诉客服",
     "a": "在对话结束后点击「评价」选择投诉，或拨打客服热线。我们会在 24 小时内回访处理。"},
    {"intent": "complaint", "q": "商品质量太差怎么维权",
     "a": "请保留商品与包装，拍照上传至售后页面。核实后我们将提供退换或赔偿方案。"},
    {"intent": "complaint", "q": "要求赔偿损失",
     "a": "因平台或商家原因造成的实际损失，可提交凭证申请赔偿，审核通过后按实际损失赔付。"},
    {"intent": "complaint", "q": "服务态度差怎么反馈",
     "a": "请在评价中选择「服务态度」并描述具体情况，质检部门会调取会话记录核实处理。"},
]

# ---------------------------------------------------------------- BM25

_TOKEN = re.compile(r"[a-z]+|[一-鿿]+")


def _tokenize(text: str) -> list[str]:
    """中文连续串切成字 bigram + 单字，英文按词切。

    只用单字时「改地址」和「穿什么码」共享不了任何 gram，实测会误召回。
    加上 bigram 后「地址」「什么码」这类组合才能被区分开。
    """
    tokens: list[str] = []
    for seg in _TOKEN.findall(normalize(text)):
        if seg.isascii():
            tokens.append(seg)
            continue
        tokens.extend(seg)  # 单字
        tokens.extend(seg[i:i + 2] for i in range(len(seg) - 1))  # bigram
    return tokens


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [_tokenize(d) for d in docs]
        self.N = len(self.docs)
        self.avgdl = sum(len(d) for d in self.docs) / max(self.N, 1)
        self.tf = [Counter(d) for d in self.docs]
        df = Counter()
        for d in self.docs:
            for t in set(d):
                df[t] += 1
        self.idf = {t: math.log(1 + (self.N - n + 0.5) / (n + 0.5))
                    for t, n in df.items()}

    def score(self, query: str) -> list[float]:
        q = _tokenize(query)
        scores = []
        for i, d in enumerate(self.docs):
            s = 0.0
            dl = len(d)
            for t in q:
                if t not in self.tf[i]:
                    continue
                f = self.tf[i][t]
                s += self.idf.get(t, 0.0) * f * (self.k1 + 1) / (
                    f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            scores.append(s)
        return scores


class FAQRetriever:
    def __init__(self, faq: list[dict] | None = None, top_k: int = 3,
                 hard_intent_filter: bool = True):
        self.faq = faq or FAQ
        self.top_k = top_k
        self.hard_intent_filter = hard_intent_filter
        # 问题与答案一起建索引：用户常直接问答案里的词（如"运费""多久"）
        self.bm25 = BM25([f"{e['q']} {e['a']}" for e in self.faq])

    def search(self, query: str, intent: str | None = None) -> list[dict]:
        scores = self.bm25.score(query)
        order = sorted(range(len(self.faq)), key=lambda i: -scores[i])

        out = []
        for i in order:
            if scores[i] <= 0:
                break
            e = self.faq[i]
            # 意图一致时排序优先；hard 模式下直接过滤掉其他意图的条目，
            # 避免「穿什么码」误召回「什么时候补货」这种跨意图噪音
            same = intent is None or e["intent"] == intent
            if self.hard_intent_filter and not same:
                continue
            out.append({
                "q": e["q"], "a": e["a"], "intent": e["intent"],
                "score": round(scores[i] + (0.5 if same else 0.0), 4),
                "raw_score": round(scores[i], 4),
            })
        out.sort(key=lambda x: -x["score"])
        return out[:self.top_k]


if __name__ == "__main__":
    r = FAQRetriever()
    for q in ["退款多久能到", "尺码怎么选", "我要投诉", "快递太慢了"]:
        print(f"\nQ: {q}")
        for hit in r.search(q):
            print(f"  {hit['score']:6.2f} [{hit['intent']:13s}] {hit['q']}")
