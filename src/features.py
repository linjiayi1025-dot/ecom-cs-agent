"""文本归一化与特征构造。

中文没有空格，这里不引入分词库，改用字符 n-gram —— 对短文本客服语料来说，
字符 2~3 gram 已经能捕捉 "快递/退货/尺码" 这类词，且对错别字有一定容忍度
（"快第" 仍与 "快递" 共享 "快" 这个 gram）。
"""
from __future__ import annotations

import re
import unicodedata

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion

_PUNCT = re.compile(r"[^\w一-鿿]+")
_EMOJI = re.compile(
    "[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF]+"
)
_DIGITS = re.compile(r"\d{4,}")


def normalize(text: str) -> str:
    """统一全角半角、去表情、脱敏长数字、压缩空白。

    长数字串（订单号）替换成占位符，否则模型会记住具体号码而不是学到意图。
    """
    text = unicodedata.normalize("NFKC", text)
    text = _EMOJI.sub(" ", text)
    text = _DIGITS.sub(" <num> ", text)
    text = _PUNCT.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def build_vectorizer(max_features: int = 20000) -> FeatureUnion:
    """字符 2-gram 与 3-gram 拼接，兼顾词形与短语。"""
    return FeatureUnion([
        ("c2", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 2),
                               max_features=max_features // 2,
                               sublinear_tf=True, min_df=1)),
        ("c3", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 3),
                               max_features=max_features // 2,
                               sublinear_tf=True, min_df=1)),
    ])


def vectorize_texts(texts):
    return [normalize(t) for t in texts]
