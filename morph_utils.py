from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple

import fugashi
import unidic

# UniDic の導入は pip + `python -m unidic download` が必要 :contentReference[oaicite:7]{index=7}
_TAGGER = fugashi.Tagger(f'-d "{unidic.DICDIR}"')


@dataclass
class MorphToken:
    surface: str
    pos1: str
    pos2: str
    lemma: str
    orth_base: str
    kana_base: str  # 読み（カタカナが多い）


def _safe_get(feat, name: str) -> str:
    v = getattr(feat, name, "")
    if v is None:
        return ""
    return str(v)


def tokenize(text: str) -> List[MorphToken]:
    out: List[MorphToken] = []
    for w in _TAGGER(text):
        feat = w.feature
        pos1 = _safe_get(feat, "pos1")
        pos2 = _safe_get(feat, "pos2")
        lemma = _safe_get(feat, "lemma")
        orth_base = _safe_get(feat, "orthBase")
        kana_base = _safe_get(feat, "kanaBase")

        # orth_base が '*' っぽい時のフォールバック
        if not orth_base or orth_base == "*":
            orth_base = lemma if lemma and lemma != "*" else w.surface

        # kana_base が無い時は lForm / kana を試す（UniDicのフィールド説明あり :contentReference[oaicite:8]{index=8}）
        if not kana_base or kana_base == "*":
            kana_base = _safe_get(feat, "lForm")
        if not kana_base or kana_base == "*":
            kana_base = _safe_get(feat, "kana")

        out.append(MorphToken(
            surface=w.surface,
            pos1=pos1,
            pos2=pos2,
            lemma=lemma,
            orth_base=orth_base,
            kana_base=kana_base,
        ))
    return out


def extract_content_words(
    text: str,
    allow_pos1: Optional[set[str]] = None,
) -> List[Tuple[str, str, str]]:
    """
    content words 列を返す：
      [(word, pos1, reading), ...]
    """
    if allow_pos1 is None:
        allow_pos1 = {"名詞", "形容詞", "動詞", "感動詞"}  # 定型句枠として感動詞を入れる（不要なら外す）

    toks = tokenize(text)
    out: List[Tuple[str, str, str]] = []
    for t in toks:
        if t.pos1 not in allow_pos1:
            continue
        # 助動詞/助詞/記号系は pos1 側で落ちる想定
        out.append((t.orth_base, t.pos1, t.kana_base))
    return out
