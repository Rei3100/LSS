"""語彙に無い日本語の「欲しい音」を、訳して、元の日本語で裏付けられたときだけ英語の音として読む（worker側、GPU）。

1. `an_separation.translate` で日本語の句を英語へ訳す（beam searchの上位候補）。
2. 各候補を英語の名詞句へ整え（"The sound of rain hitting the window." → "rain hitting the window"）、
   英語の句と元の日本語の両方に出てくる語彙の音（`an_separation.intent.english_mentions` /
   ``japanese_mentions``）を比べる（**裏付け**）。
   - 日本語に語彙の音が出てくる句（「雨が窓に当たる音」の「雨」）: 訳に出てくる語彙の音の集まりが、日本語の
     それと一致する候補だけを使う。訳が日本語に無い音を持ち込んだ候補（「猫が喉を鳴らす音」→ "cat barking"
     の barking＝犬）は捨てる。訳が語彙の語そのもの（「ヘリコプターのローター音」→ "helicopter"）の候補を先に使う。
   - 日本語に語彙の音が1つも無い句: 訳だけでは裏付けが無い。2つの多言語の文の埋め込み（`an_separation.xling` の
     LaBSE と multilingual MiniLM）がどちらも高い候補だけを使う。訳の誤り（「サイレン」→ "Silence"、
     「歓声」→ "Let's go"）は、どちらかの埋め込みが低いことで捨てる。
3. 使う候補は、語彙の語ならその音、語彙の音を1つだけ含む句ならその音と同じ経路・確かめ方の句、それ以外は
   言葉で分離する音（``open:``）として読む。成果物の名前は利用者の日本語のまま。

どの候補も裏付けられなければ ``None``（その言葉は読めなかったものとして扱い、推測で別の音を作らない）。
実測（開発時の Evidence）: 訳だけをLaBSEの閾値0.80で確かめる旧方式は、正しい訳77件のうち3件しか
通さなかった（翻訳器そのものは上流と一致、判定器の値も一致）。
"""
from __future__ import annotations

import re
from dataclasses import asdict, replace
from typing import Callable

from an_separation import lexicon
from an_separation.models import ModelAssetError

JUDGES = ("labse", "mminilm")
# 日本語に語彙の音が無い句だけに使う。両方の埋め込みの類似度が届いた候補だけを使う。
UNGROUNDED_MIN_SIMILARITY = {"lexicon": {"labse": 0.60, "mminilm": 0.80},   # 訳が語彙の語そのもの
                             "open": {"labse": 0.70, "mminilm": 0.90}}      # 訳が語彙に無い句
CANDIDATES = 6
MAX_WORDS = 8
_LEADING = re.compile(r"^(?:(?:it|that|this)(?:'s| is| was)\s+(?:like\s+|called\s+)?|i (?:heard|hear)\s+|"
                      r"sounds?\s+like\s+|(?:the\s+|a\s+|an\s+)?sounds?\s+of\s+|the\s+|a\s+|an\s+)+")
_TRAILING = re.compile(r"(?:\s+(?:sounds?|noises?|sound effects?))+$")


def english_phrase(text: str) -> str | None:
    """訳文を、言葉で分離するmodelへ渡す英語の名詞句へ整える。整えられなければNone。"""
    value = text.strip().lower().replace("’", "'")
    value = re.sub(r"[\"“”!?.;:()\[\]]", " ", value)
    value = " ".join(value.split())
    previous = None
    while previous != value:
        previous = value
        value = _LEADING.sub("", value).strip()
        value = _TRAILING.sub("", value).strip()
        value = re.sub(r"'s$", "", value).strip(" ,")
    if not value or not re.fullmatch(r"[a-z0-9 '\-,&]+", value) or len(value.split()) > MAX_WORDS:
        return None
    return value


def grounding(japanese: str, phrase: str) -> tuple[str, list[str], list[str]]:
    """訳の候補の裏付け。("grounded" / "contradicted" / "ungrounded", 日本語の音, 英語の音)。"""
    from an_separation import intent

    said = sorted({concept.base_id for concept in intent.japanese_mentions(japanese)})
    heard = sorted({concept.base_id for concept in intent.english_mentions(phrase)})
    if not said:
        return "ungrounded", said, heard
    if heard and set(heard) <= set(said):
        return "grounded", said, heard     # 訳は日本語に無い音を持ち込んでいない（細部を落とすのは可）
    return ("contradicted" if heard else "unsupported"), said, heard


def choose(japanese: str, candidates: list[dict]) -> dict | None:
    """訳の候補（``english`` と、日本語に語彙の音が無い句なら ``similarity`` {判定model: 値}）から1つを選ぶ。

    裏付けた候補のうち、訳が語彙の語そのものの候補、日本語の音を多く含む候補、順位の高い候補の順。
    裏付けた候補が無くても、上位の候補がそろって日本語の同じ1つの音を含む（「猫がミャーと鳴く声」→
    "cat moaning" / "cat crying" …、細部の訳だけが割れる）ときは、その音として読む（``agreed``）。
    日本語に語彙の音が無い句は、両方の埋め込みが閾値に届いた候補だけ。どれも使えなければNone。"""
    from an_separation import intent

    usable, shared = [], None
    for rank, candidate in enumerate(candidates):
        phrase = english_phrase(candidate["english"])
        if phrase is None:
            continue
        verdict, said, heard = grounding(japanese, phrase)
        if said:
            common = set(said) & set(heard)
            shared = common if shared is None else shared & common
        concept = intent._resolve(phrase, open_vocabulary=True)
        if concept is None or verdict in ("contradicted", "unsupported"):
            continue
        exact = intent._lookup_sound(phrase) is not None
        if verdict == "ungrounded":
            similarity = candidate.get("similarity") or {}
            floor = UNGROUNDED_MIN_SIMILARITY["lexicon" if exact else "open"]
            if any(similarity.get(name, -1.0) < value for name, value in floor.items()):
                continue
        usable.append((0 if exact else 1, -len(heard), rank, phrase, concept, verdict))
    if usable:
        _, _, _, phrase, concept, verdict = min(usable, key=lambda item: item[:3])
    elif shared is not None and len(shared) == 1 and len(candidates) >= 2:
        concept = lexicon.BY_ID[next(iter(shared))]
        phrase, verdict = concept.prompt, "agreed"
    else:
        return None
    if concept.id.startswith("open:") or "~" in concept.id:
        concept = replace(concept, label=intent.label_safe(japanese))   # 成果物の名前は利用者の言葉
    return {"phrase": phrase, "concept": concept, "verdict": verdict}


class Interpreter:
    """Translate and ground out-of-lexicon Japanese with local models."""

    def __init__(self, *, models, device: str = "cuda:0", before_gpu: Callable[[], None]):
        self._models = models
        self._device = device
        self._translator = None
        self._judges: dict = {}
        self._before_gpu = before_gpu
        self.records: list[dict] = []
        self.unavailable: str | None = None

    def _load_translator(self) -> None:
        from an_separation import translate

        if self._translator is None:
            paths = self._models.bundle("opus_mt_ja_en")
            self._before_gpu()
            self._translator = translate.Translator(paths, device=self._device)

    def _judge(self, name: str):
        from an_separation import xling

        if name not in self._judges:
            paths = self._models.bundle(name)
            self._before_gpu()
            self._judges[name] = xling.Judge(name, paths, device=self._device)
        return self._judges[name]

    def close(self) -> None:
        for engine in [self._translator, *self._judges.values()]:
            if engine is not None:
                engine.close()
        self._translator = None
        self._judges = {}

    def __call__(self, japanese: str):
        if self.unavailable is not None:
            return None
        try:
            self._load_translator()
        except ModelAssetError as exc:
            self.unavailable = f"{type(exc).__name__}: {exc}"[:300]
            self.close()
            return None
        record = {"text": japanese, "candidates": [], "chosen": None}
        self.records.append(record)
        candidates = [{"english": english, "log_probability": round(score, 4)}
                      for english, score in self._translator.translate(japanese, candidates=CANDIDATES)]
        if all(grounding(japanese, english_phrase(item["english"]) or "")[0] == "ungrounded" for item in candidates):
            try:
                for name in JUDGES:
                    judge = self._judge(name)
                    for item in candidates:
                        item.setdefault("similarity", {})[name] = round(judge.similarity(japanese, item["english"]), 4)
            except ModelAssetError as exc:
                self.unavailable = f"{type(exc).__name__}: {exc}"[:300]
                self.close()
                return None
        record["candidates"] = candidates
        chosen = choose(japanese, candidates)
        if chosen is None:
            return None
        concept, phrase = chosen["concept"], chosen["phrase"]
        record["chosen"] = {"phrase": phrase, "concept": concept.id, "verdict": chosen["verdict"]}
        return concept, phrase


def label_safe(text: str) -> str:
    """利用者の日本語を、成果物の名前に使える形へ（`an_separation.intent.label_safe`）。"""
    from an_separation import intent

    return intent.label_safe(text)
