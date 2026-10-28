import re
from functools import lru_cache

from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

_TAG = re.compile(r"<[^>]+>")
_TOKEN = re.compile(r"[a-z0-9]+")
_stemmer = PorterStemmer()


@lru_cache(maxsize=None)
def _stem(word):
    return _stemmer.stem(word)


class Tokenizer:
    def __init__(self, stem=True, stopwords=True):
        self.stem = stem
        self.stopwords = ENGLISH_STOP_WORDS if stopwords else frozenset()

    def __call__(self, text):
        text = _TAG.sub(" ", (text or "").lower())
        tokens = [t for t in _TOKEN.findall(text) if t not in self.stopwords]
        if self.stem:
            tokens = [_stem(t) for t in tokens]
        return tokens
