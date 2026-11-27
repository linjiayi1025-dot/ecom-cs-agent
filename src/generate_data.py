"""合成跨境电商客服语料。

真实业务语料涉及隐私不能公开，所以这里用「模板 + 槽位填充 + 句式变体」构造一份
可复现的替代数据。设计目标不是让模型好训，而是让数据有真实的难处：

  * 同一意图有多种说法（"我的快递到哪了" / "物流怎么不动了"）
  * 意图之间存在天然重叠（"收到了但是坏了要退" 既是退换货也沾投诉）
  * 混入错别字、口语、无标点、表情符号
  * 少量噪音样本（完全无关的闲聊），用于检验拒识能力

**关键设计：两套评测协议。**

第一版只做随机切分时，测试集 F1 直接到 1.0 —— 因为同一模板生成的句子在训练集和
测试集里都出现，模型只是记住了模板，属于数据泄漏。改成按模板切分后 F1 掉到 0.42，
说明模型对没见过的句式几乎无能为力。

两个数字都有意义，所以两套协议都保留：

  * 主评测（in-distribution）：随机切分 train/val/test。模拟"线上来了一句和
    训练集说法相近的话"，是常规 benchmark。
  * 冷启动评测（cold-start）：整组模板从训练集剔除，只在测试时出现。
    模拟"用户用了一句全新的说法"，检验真实泛化能力。

报告里同时给出两个数字，并说明为什么单看主评测会高估线上表现。
见 docs/experiment_log.md。

运行: python -m src.generate_data
"""
from __future__ import annotations

import random

import pandas as pd

from .config import DATA_RAW, SEED

# ---------------------------------------------------------------- 槽位词表

PRODUCTS = [
    "连衣裙", "卫衣", "牛仔裤", "T恤", "风衣", "羽绒服", "运动鞋", "高跟鞋",
    "背包", "耳环", "项链", "口红", "粉底液", "眼影盘", "床单", "抱枕",
    "手机壳", "充电宝", "耳机", "保温杯", "泳衣", "西装", "半身裙", "毛衣",
]

COLORS = ["黑色", "白色", "米色", "藏青", "酒红", "墨绿", "浅蓝", "杏色", "灰"]

SIZES = ["XS", "S", "M", "L", "XL", "XXL", "均码", "38", "39", "40", "41"]

CITIES = ["广州", "深圳", "上海", "北京", "杭州", "成都", "武汉", "西安",
          "南京", "长沙", "重庆", "苏州", "青岛", "郑州"]

LOGISTICS_CO = ["顺丰", "中通", "圆通", "韵达", "极兔", "EMS", "京东物流"]

ISSUES = ["破损", "开线", "掉色", "尺码不对", "有色差", "少发了一件", "发错货",
          "有污渍", "拉链坏了", "和图片不一样", "味道很大"]

PAY_METHODS = ["微信", "支付宝", "银行卡", "信用卡", "花呗", "PayPal"]

COUPONS = ["满199减30", "新人券", "9折券", "包邮券", "满减券", "会员专享券"]

PLATFORMS = ["APP", "小程序", "网页版", "公众号"]

PREFIX = ["", "", "", "", "你好，", "请问", "我想问下", "麻烦问一下", "在吗", "客服在吗 "]
SUFFIX = ["", "", "", "谢谢", "急！", "在线等", "麻烦尽快", "😂", "。。。", "!!"]

TYPO_MAP = {
    "快递": "快第", "退货": "退获", "尺码": "尺玛", "退款": "退宽",
    "订单": "定单", "怎么": "杂么", "物流": "无流", "优惠": "忧惠",
}

# 每个意图 15 个模板，按 10 / 2 / 3 分配到 train / val / test。
# 分配时把语义相近的模板分到不同集合，避免测试集和训练集只是换词。
TEMPLATES: dict[str, list[str]] = {
    "logistics": [
        "我的{product}什么时候能到{city}",
        "订单{order}的快递到哪了",
        "{logco}的物流一直不动，怎么回事",
        "我下单三天了还没发货",
        "快递显示签收了但我没收到",
        "能不能帮我催一下{logco}的快递",
        "物流信息停在{city}好几天了",
        "请问{order}这个单子发货了吗",
        "包裹被退回了是什么情况",
        "我想改一下收货地址可以吗",
        "快递员说联系不上我，但我手机一直开着",
        "我的{product}从{city}发出到现在没动静",
        "为什么物流显示已揽收却查不到轨迹",
        "订单{order}预计什么时候送达",
        "能不能换成{logco}发货",
    ],
    "return_refund": [
        "我要退{product}，怎么操作",
        "收到的{product}有{issue}，能退吗",
        "七天无理由退货是怎么算时间的",
        "订单{order}我想申请退款",
        "{product}尺码不合适想换大一码",
        "退货的运费谁出",
        "退款多久能到账",
        "我退回去的货你们收到了吗",
        "换货需要重新下单吗",
        "商品{issue}，我要投诉加退货",
        "已经申请退货了但一直没审核",
        "退货运单号填错了怎么改",
        "{product}穿了两次就{issue}，能退吗",
        "我不想退货，能不能只退部分钱",
        "退款退到哪个账户",
    ],
    "size_advice": [
        "我身高{height}体重{weight}穿什么码",
        "{product}的尺码偏大还是偏小",
        "我平时穿M码，这个{product}选什么码",
        "尺码表在哪里看",
        "这条{product}的腰围是多少",
        "{size}码的肩宽是多少",
        "我{height}高{weight}斤，{product}买{size}合适吗",
        "{product}会不会缩水",
        "这款{product}版型是宽松还是修身",
        "两个码之间纠结，我该选哪个",
        "童装{product}对应的身高是多少",
        "鞋子{size}码对应脚长多少厘米",
        "我胸围{chest}，{product}选{size}可以吗",
        "模特多高穿的是什么码",
        "{product}有加肥加大码吗",
    ],
    "product_info": [
        "{product}是什么材质的",
        "这个{product}有{color}的吗",
        "{product}会不会起球",
        "{product}的产地是哪里",
        "{product}支持机洗吗",
        "这个{product}和图片一样吗",
        "{product}有现货吗",
        "{product}的成分表能发一下吗",
        "{product}大概多重",
        "这件{product}是正品吗",
        "{product}的厚度适合冬天穿吗",
        "有没有{color}的{product}",
        "{product}可以定制吗",
        "这个{product}的保修期多久",
        "{product}什么时候补货",
    ],
    "payment": [
        "我付款失败了怎么回事",
        "支持{pay}支付吗",
        "为什么扣了两次钱",
        "订单{order}付款后显示未支付",
        "可以用{pay}分期吗",
        "优惠券为什么用不了",
        "我想改一下支付方式",
        "付款时提示风控拦截",
        "钱扣了但是订单没生成",
        "退款的钱退到{pay}了吗",
        "发票怎么开",
        "能不能货到付款",
        "支付密码忘了怎么办",
        "为什么我的{pay}用不了",
        "重复支付了怎么退",
    ],
    "promo": [
        "现在有什么优惠活动",
        "{coupon}怎么领",
        "满减和{coupon}能叠加吗",
        "双十一什么时候开始",
        "我是会员有什么折扣",
        "优惠券过期了能补吗",
        "{product}参加活动吗",
        "为什么我的{coupon}显示不可用",
        "新用户有什么福利",
        "下单后降价了能补差价吗",
        "有没有拼团活动",
        "积分怎么用",
        "活动什么时候结束",
        "{coupon}的使用门槛是多少",
        "预售的定金能退吗",
    ],
    "account": [
        "我账号登录不上了",
        "怎么修改绑定的手机号",
        "忘记密码了怎么办",
        "我的收货地址怎么删除",
        "账号被冻结了是什么原因",
        "怎么注销账号",
        "手机号换了怎么改",
        "为什么收不到验证码",
        "我的会员等级怎么掉了",
        "怎么绑定{pay}",
        "账号被盗了怎么办",
        "{platform}和APP的账号是通用的吗",
        "怎么查看我的历史订单",
        "实名认证怎么弄",
        "怎么解绑微信",
    ],
    "complaint": [
        "我要投诉你们的客服态度",
        "这个{product}质量太差了",
        "你们这个服务太让人失望了",
        "说好的次日达结果一周才到",
        "我已经联系三次了都没人处理",
        "{product}和描述完全不符，太坑了",
        "我要投诉{logco}的快递员",
        "你们是不是骗子",
        "我要找你们领导",
        "这种{issue}的问题已经不是第一次了",
        "要求赔偿我的损失",
        "客服一直踢皮球",
        "我要去12315投诉",
        "这个体验太差了，再也不买了",
        "我要给差评",
    ],
}

NOISE = [
    "今天天气不错", "你好", "在吗", "哈哈哈哈", "随便问问",
    "你们公司还招人吗", "测试一下", "1", "？？？", "。。。",
    "我想问个问题", "有人吗", "hello", "早上好", "拜拜",
    "这个怎么弄", "好的谢谢", "嗯嗯", "哦哦哦", "你们几点下班",
    "我朋友推荐我来的", "你们是哪个公司的", "有没有优惠啊", "哈喽",
    "我想问一下", "能便宜点吗", "无语了", "666", "笑死", "请问",
]

# 拒识样本的变体：把噪音句加上口语前缀/后缀，扩充到足够训练的量
NOISE_FILLER = ["", "在吗", "你好", "请问一下", "那个", "就是想问", "打扰一下"]

# 模板分配：每意图 15 个模板 -> train 前 10，val 中间 2，test 最后 3
N_TRAIN_TPL, N_VAL_TPL = 10, 2

# 冷启动协议下从训练集整体剔除、只在测试时出现的模板（每意图 3 个）
COLD_START_TPL = {
    "logistics":    ["包裹被退回了是什么情况", "订单{order}预计什么时候送达", "能不能换成{logco}发货"],
    "return_refund": ["换货需要重新下单吗", "退货运单号填错了怎么改", "退款退到哪个账户"],
    "size_advice":  ["两个码之间纠结，我该选哪个", "模特多高穿的是什么码", "{product}有加肥加大码吗"],
    "product_info": ["{product}可以定制吗", "这个{product}的保修期多久", "{product}什么时候补货"],
    "payment":      ["支付密码忘了怎么办", "为什么我的{pay}用不了", "重复支付了怎么退"],
    "promo":        ["活动什么时候结束", "{coupon}的使用门槛是多少", "预售的定金能退吗"],
    "account":      ["怎么查看我的历史订单", "实名认证怎么弄", "怎么解绑微信"],
    "complaint":    ["我要去12315投诉", "这个体验太差了，再也不买了", "我要给差评"],
}


def _fill(tpl: str, rng: random.Random) -> str:
    return tpl.format(
        product=rng.choice(PRODUCTS),
        color=rng.choice(COLORS),
        size=rng.choice(SIZES),
        city=rng.choice(CITIES),
        logco=rng.choice(LOGISTICS_CO),
        issue=rng.choice(ISSUES),
        pay=rng.choice(PAY_METHODS),
        coupon=rng.choice(COUPONS),
        platform=rng.choice(PLATFORMS),
        order="".join(rng.choice("0123456789") for _ in range(12)),
        height=rng.choice([155, 158, 160, 162, 165, 168, 170, 172, 175, 178, 180]),
        weight=rng.choice([45, 48, 50, 52, 55, 58, 60, 63, 65, 70, 75, 80, 85]),
        chest=rng.choice([80, 84, 88, 90, 92, 96, 100]),
    )


def _maybe_typo(text: str, rng: random.Random, p: float = 0.12) -> str:
    if rng.random() > p:
        return text
    for k, v in TYPO_MAP.items():
        if k in text and rng.random() < 0.4:
            return text.replace(k, v, 1)
    return text


def _variant(tpl: str, rng: random.Random) -> str:
    text = _fill(tpl, rng)
    text = _maybe_typo(text, rng)
    text = rng.choice(PREFIX) + text + rng.choice(SUFFIX)
    return text.strip()


def generate(per_template: int = 30) -> pd.DataFrame:
    """生成全部样本。

    每条样本带两套协议字段：
      split      —— 主评测（in-distribution）：每个意图内按样本随机 70/15/15
      cold_split —— 冷启动协议：冷启动模板的样本全部进 test，其余全部进 train

    主评测不按模板切分，是刻意的：它的定义就是"来了一句和训练集说法相近的话"。
    按模板切分是冷启动协议要回答的问题，两件事分开测，才不会互相污染。
    """
    rng = random.Random(SEED)
    rows = []
    seen: set[str] = set()

    cold_templates = {t for ts in COLD_START_TPL.values() for t in ts}

    for intent, tpls in TEMPLATES.items():
        for ti, tpl in enumerate(tpls):
            is_cold = tpl in cold_templates
            n = per_template
            made, attempts = 0, 0
            while made < n and attempts < n * 60:
                attempts += 1
                text = _variant(tpl, rng)
                if text in seen or len(text) < 3:
                    continue
                seen.add(text)
                rows.append({
                    "text": text, "intent": intent,
                    "template_id": f"{intent}_{ti}",
                    "cold_split": "test" if is_cold else "train",
                    "is_cold_start": is_cold,
                })
                made += 1

    # 拒识样本：每句噪音扩展出若干口语变体，凑够训练量
    noise_rows = []
    for text in NOISE:
        for _ in range(8):
            v = (rng.choice(NOISE_FILLER) + text).strip()
            if v in seen:
                continue
            seen.add(v)
            noise_rows.append(v)
    for text in noise_rows:
        rows.append({"text": text, "intent": "out_of_scope",
                     "template_id": "noise", "cold_split": "train",
                     "is_cold_start": False})
    # 留一批原句只进测试集，检验拒识在"没见过的闲聊"上的表现
    for text in NOISE:
        rows.append({"text": text, "intent": "out_of_scope",
                     "template_id": "noise", "cold_split": "test",
                     "is_cold_start": False})

    df = pd.DataFrame(rows).sample(frac=1.0, random_state=SEED).reset_index(drop=True)

    # 主评测切分：每个意图内部按样本随机 70/15/15
    split_col = []
    for intent, grp in df.groupby("intent"):
        idx = list(grp.index)
        rng.shuffle(idx)
        n = len(idx)
        n_tr, n_va = int(n * 0.7), int(n * 0.15)
        assign = {}
        for i in idx[:n_tr]:
            assign[i] = "train"
        for i in idx[n_tr:n_tr + n_va]:
            assign[i] = "val"
        for i in idx[n_tr + n_va:]:
            assign[i] = "test"
        split_col.extend(assign.items())
    df["split"] = pd.Series(dict(split_col))
    return df


def main() -> None:
    df = generate()
    df.to_csv(DATA_RAW / "all.csv", index=False, encoding="utf-8")
    for name, part in df.groupby("split"):
        part.to_csv(DATA_RAW / f"{name}.csv", index=False, encoding="utf-8")
    for name, part in df.groupby("cold_split"):
        part.to_csv(DATA_RAW / f"cold_{name}.csv", index=False, encoding="utf-8")

    print(f"总计 {len(df)} 条\n")
    print("主评测 split 分布：")
    print(pd.crosstab(df["intent"], df["split"]).to_string())
    print("\n冷启动协议分布：")
    print(pd.crosstab(df["intent"], df["cold_split"]).to_string())
    print()
    for name in ["train", "val", "test"]:
        sub = df[df.split == name]
        print(f"{name:10s} {len(sub):5d} 条  {sub['template_id'].nunique():3d} 个模板")
    cold_test = df[df.cold_split == "test"]
    cold_train = df[df.cold_split == "train"]
    print(f"cold_train {len(cold_train):5d} 条  {cold_train['template_id'].nunique():3d} 个模板")
    print(f"cold_test  {len(cold_test):5d} 条  {cold_test['template_id'].nunique():3d} 个模板"
          f"（其中冷启动句式 {cold_test['is_cold_start'].sum()} 条）")


if __name__ == "__main__":
    main()
