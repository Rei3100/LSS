"""経路（`an_separation.plan` の式）を実際の音へ計算する。

節ごとの結果は作業フォルダへfloat32のWAVで置き、同じ節は1つの処理の中で一度だけ計算する。
どの節も元の音と同じ周波数・同じ長さ・同じchannel数へ揃える（分離器が44.1kHzでも、戻して揃える）。
GPUのmodelは種類ごとにまとめて使い、使い終えたら手放す（同時に2つの大きなmodelを載せない）。
"""
from __future__ import annotations

import hashlib
from math import gcd
from pathlib import Path
from typing import Callable

import numpy as np
import soundfile as sf

from tempfile import TemporaryDirectory

from an_separation import plan
from an_separation.models import JobModels

SCNET_STEMS = ("drums", "bass", "other", "vocals")
VOICES = ("male", "female")


def _merge(base: dict, extra: dict) -> dict:
    out = dict(base)
    for key, value in extra.items():
        out[key] = _merge(out.get(key) or {}, value) if isinstance(value, dict) else value
    return out


MODEL_STEM_SECONDS = 4000.0
MODEL_BLOCK_OVERLAP = 4.0


def block_frames(stem_count: int, rate: int) -> int:
    return int(MODEL_STEM_SECONDS / max(1, stem_count) * rate)


def block_plan(frames: int, block: int, overlap: int) -> list[tuple[int, int, np.ndarray]]:
    """長さ ``frames`` を、``overlap`` だけ重ねた ``block`` ごとの区切りへ分ける。各区切りの重み（重なりは
    直線のcrossfade）の和は、どの標本でも1。"""
    if frames <= block:
        return [(0, frames, np.ones(frames, dtype=np.float32))]
    overlap = max(1, min(overlap, block // 2))
    hop = block - overlap
    starts = list(range(0, frames - overlap, hop))
    plan_ = []
    for number, start in enumerate(starts):
        stop = min(frames, start + block)
        weights = np.ones(stop - start, dtype=np.float32)
        if number > 0:
            weights[:overlap] = np.linspace(0.0, 1.0, overlap, endpoint=False, dtype=np.float32)
        if number < len(starts) - 1 and stop - start > overlap:
            weights[-overlap:] = np.linspace(1.0, 0.0, overlap, endpoint=False, dtype=np.float32)
        plan_.append((start, stop, weights))
    return plan_


class ExtractionError(RuntimeError):
    """経路を計算できない。"""


def _resample(values: np.ndarray, source: int, target: int) -> np.ndarray:
    from scipy.signal import resample_poly

    if source == target:
        return values.astype(np.float32, copy=False)
    divisor = gcd(source, target)
    return resample_poly(values, target // divisor, source // divisor, axis=0).astype(np.float32)


def _fit(values: np.ndarray, frames: int, channels: int) -> np.ndarray:
    """長さとchannel数を元の音へ揃える（端数の数sampleだけを詰め・削る）。"""
    if values.ndim == 1:
        values = values[:, None]
    if values.shape[1] != channels:
        values = values.mean(axis=1, keepdims=True) if channels == 1 else np.repeat(values[:, :1], channels, axis=1)
    if len(values) < frames:
        values = np.pad(values, ((0, frames - len(values)), (0, 0)))
    values = values[:frames]
    if not np.isfinite(values).all():
        raise ExtractionError("経路の途中の音に有限でない値があります")
    return np.ascontiguousarray(values, dtype=np.float32)


def _key(node: dict) -> str:
    return hashlib.sha256(plan.canonical(node).encode("utf-8")).hexdigest()[:20]


class Workspace:
    """1つの音源について、経路の節を計算して作業フォルダへ置く。"""

    def __init__(self, source: Path, folder: Path, *, models: JobModels, progress: Callable[[dict], None] | None = None,
                 device: str = "cuda:0", checkpoint: Callable[[], None] | None = None):
        info = sf.info(str(source))
        self.source = Path(source)
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.rate, self.frames, self.channels = int(info.samplerate), int(info.frames), int(info.channels)
        self.device = device
        self.models = models
        self._progress = progress
        self._checkpoint = checkpoint or (lambda: None)
        self._paths: dict[str, Path] = {}
        self._sam = None
        self._spans: dict[str, tuple[tuple[float, float], ...]] = {}
        self._whole: dict[str, np.ndarray] = {}     # 楽器: その楽器しか鳴っていない秒（親をそのまま使う）
        self._wanted: dict[tuple[str, str], set[str]] = {}   # 専門model（model, 親）ごとの要る出力
        self.used: dict[str, dict] = {}
        self._msst_runtime = None

    # ---- bookkeeping ----
    def report(self, **details) -> None:
        if self._progress is not None:
            self._progress({"phase": "separating", **details})

    def _store(self, node: dict, values: np.ndarray) -> Path:
        path = self.folder / f"{_key(node)}.wav"
        temporary = path.with_name(f".{path.name}.tmp")
        sf.write(str(temporary), _fit(values, self.frames, self.channels), self.rate, subtype="FLOAT", format="WAV")
        temporary.replace(path)
        self._paths[plan.canonical(node)] = path
        return path

    def path(self, node: dict) -> Path:
        if node == plan.SOURCE:
            return self.source
        key = plan.canonical(node)
        if key not in self._paths:
            self._compute(node)
        return self._paths[key]

    def audio(self, node: dict) -> np.ndarray:
        values, _ = sf.read(str(self.path(node)), dtype="float32", always_2d=True)
        return _fit(values, self.frames, self.channels)

    # ---- engines ----
    def _compute(self, node: dict) -> None:
        kind = node["node"]
        self._checkpoint()
        if kind == "dnr":
            self._dnr()
        elif kind == "vocals":
            self._msst_vocals(node["parent"])
        elif kind == "lead":
            self._msst_lead(node["parent"])
        elif kind == "stems":
            self._msst_stems(node["parent"])
        elif kind == "voices":
            self._msst_voices(node["parent"])
        elif kind == "model":
            key = (node["model"], plan.canonical(node["parent"]))
            self._msst_model(node["model"], node["parent"], self._wanted.get(key, set()) | {node["stem"]})
        elif kind == "text":
            self._text(node)
        elif kind == "sum":
            total = np.zeros((self.frames, self.channels), dtype=np.float32)
            for item in node["items"]:
                total += self.audio(item)
            self._store(node, total)
        elif kind == "subtract":
            self._store(node, self.audio(node["base"]) - self.audio(node["minus"]))
        else:
            raise ExtractionError(f"未知の節です: {kind}")
        if plan.canonical(node) not in self._paths:
            raise ExtractionError(f"節を計算できませんでした: {plan.canonical(node)}")

    def _dnr(self) -> None:
        from an_separation import sfc_analysis

        weights = self.models.resolve("sfc_locoformer_dnr_medium")
        copy = self.folder / "dnr-input.wav"
        preparation = sfc_analysis.analysis_copy(self.source, copy)
        out = self.folder / "dnr"
        self.report(provider=sfc_analysis.PROVIDER)
        separated = sfc_analysis.separate_stems(copy, out, weights, device=self.device, checkpoint=self._checkpoint,
                                                progress=lambda event: self.report(**{k: v for k, v in event.items()
                                                                                      if k != "phase"}))
        for role in sfc_analysis.STEM_ORDER:
            values, rate = sf.read(separated["stems"][role]["path"], dtype="float32", always_2d=True)
            self._store(plan.dnr(role), _resample(values, rate, self.rate))
            Path(separated["stems"][role]["path"]).unlink(missing_ok=True)
        copy.unlink(missing_ok=True)
        self.used["dnr"] = {"provider": sfc_analysis.PROVIDER, "analysis_preparation": preparation,
                            "analyzer_id": sfc_analysis.analyzer_revision()["analyzer_id"]}

    def _msst(self, arch: str, ckpt: Path, config: Path, target: str, parent: dict | Path,
              keep: set[str] | None = None) -> dict[str, np.ndarray]:
        """``keep`` があれば、その名前の出力だけを読む（他の出力は作業フォルダと一緒に消える）。"""
        from an_separation import infer, vram

        source = parent if isinstance(parent, Path) else self.path(parent)
        if self._msst_runtime is None:
            self._msst_runtime = infer.capture_msst_runtime()
            self.used["msst"] = self._msst_runtime.to_dict()
        with TemporaryDirectory(prefix="msst-", dir=self.folder) as store:
            infer.msst_separate(arch, source, ckpt, config, target, Path(store),
                                progress=lambda event: self.report(**{k: v for k, v in event.items() if k != "phase"}),
                                load_estimate=False, checkpoint=self._checkpoint, runtime_revision=self._msst_runtime)
            stems = {}
            for item in Path(store).iterdir():
                if (item.is_file() and item.suffix.lower() in {".wav", ".flac"}
                        and (keep is None or item.stem.lower() in keep)):
                    values, rate = sf.read(str(item), dtype="float32", always_2d=True)
                    stems[item.stem.lower()] = _resample(values, rate, self.rate)
        try:
            vram.release_unused_vram()
        except Exception:
            pass
        return stems

    def _msst_assets(self, model_id: str) -> tuple[dict, Path, Path]:
        spec = self.models.spec(model_id)
        weights = self.models.resolve(model_id)
        config = self.models.resolve(model_id, "config")
        if overrides := spec.get("overrides"):
            import yaml
            from an_separation.model_config import load_model_config

            derived = self.folder / f"{model_id}.yaml"
            derived.write_text(yaml.safe_dump(_merge(load_model_config(config), overrides), sort_keys=False),
                               encoding="utf-8")
            config = derived
        self.report(provider=spec["provider"])
        return spec, weights, config

    def _msst_vocals(self, parent: dict) -> None:
        spec, ckpt, config = self._msst_assets("becruily_deux_inst")
        stems = self._msst(spec["arch"], ckpt, config, "Vocals", parent)
        for name in ("vocals", "instrumental"):
            self._store(plan.vocals(name, parent), stems[name])

    def _msst_lead(self, parent: dict) -> None:
        spec, ckpt, config = self._msst_assets("becruily_karaoke_bs_roformer")
        stems = self._msst(spec["arch"], ckpt, config, "Vocals", parent)
        self._store(plan.lead(parent), stems["vocals"])

    def _msst_stems(self, parent: dict) -> None:
        spec, ckpt, config = self._msst_assets("scnet_xl_ihf_4stem")
        stems = self._msst(spec["arch"], ckpt, config, "vocals", parent)
        for name in SCNET_STEMS:
            self._store(plan.stems(name, parent), stems[name])

    def _msst_voices(self, parent: dict) -> None:
        spec, ckpt, config = self._msst_assets("chorus_male_female_bs_roformer")
        stems = self._msst(spec["arch"], ckpt, config, "male", parent)
        for name in VOICES:
            self._store(plan.voices(name, parent), stems[name])

    def _msst_model(self, model_id: str, parent: dict, wanted: set[str]) -> None:
        spec, ckpt, config = self._msst_assets(model_id)
        names = plan.MODEL_STEMS[model_id]
        keep = {name.lower() for name in names if name in wanted}
        block = block_frames(len(names), self.rate)
        if self.frames <= block:
            stems = self._msst(spec["arch"], ckpt, config, names[0], parent, keep)
        else:
            stems = self._msst_blocks(spec["arch"], ckpt, config, names[0], parent, keep, block)
        for name in names:
            if name.lower() in keep:
                self._store(plan.model(model_id, name, parent), stems[name.lower()])

    def _msst_blocks(self, arch: str, ckpt: Path, config: Path, target: str, parent: dict, keep: set[str],
                     block: int) -> dict[str, np.ndarray]:
        source = self.audio(parent)
        overlap = int(MODEL_BLOCK_OVERLAP * self.rate)
        out = {name: np.zeros((self.frames, self.channels), dtype=np.float32) for name in keep}
        for start, stop, weights in block_plan(self.frames, block, overlap):
            self._checkpoint()
            piece = self.folder / f".block-{start}.wav"
            sf.write(str(piece), source[start:stop], self.rate, subtype="FLOAT", format="WAV")
            try:
                stems = self._msst(arch, ckpt, config, target, piece, keep)
            finally:
                piece.unlink(missing_ok=True)
            for name in keep:
                if name in stems:
                    out[name][start:stop] += _fit(stems[name], stop - start, self.channels) * weights[:, None]
        return out

    def _separator(self):
        from an_separation import sam_audio

        if self._sam is None:
            paths = self.models.bundle("t5_base")
            paths["text"] = paths.pop("model")
            paths["model"] = self.models.resolve("sam_audio_base_tv")
            self.report(provider=sam_audio.PROVIDER, loading=True)
            self._sam = sam_audio.Separator(paths, device=self.device)
            self.used["text"] = {"engine_id": sam_audio.engine_revision()["engine_id"]}
        return self._sam

    def release_text_engine(self) -> None:
        if self._sam is not None:
            self._sam.close()
            self._sam = None

    def _text(self, node: dict) -> None:
        from an_separation import sam_audio

        parent = self.audio(node["parent"])
        prompt = node["prompt"]
        if float(np.abs(parent).max(initial=0.0)) == 0.0:
            self._store(node, np.zeros_like(parent))
            return
        separator = self._separator()
        spans = self._spans.get(plan.canonical(node), ()) if node.get("anchors") == "frames" else ()
        target, residual = separator.estimate(
            parent.mean(axis=1), self.rate, prompt, spans=spans, checkpoint=self._checkpoint,
            progress=lambda done, total: self.report(provider=sam_audio.PROVIDER, prompt=prompt,
                                                     completed_blocks=done, total_blocks=total))
        if node.get("instrument"):
            from an_separation import verify

            projected = sam_audio.project(parent, target, residual, device=self.device, rate=self.rate,
                                          floor=verify.INSTRUMENT_MASK_FLOOR,
                                          whole_seconds=self._whole.get(plan.canonical(node)))
        else:
            projected = sam_audio.project(parent, target, residual, device=self.device, rate=self.rate)
        self._store(node, projected)

    def instrument_tags(self, nodes: list[dict]) -> dict[str, np.ndarray]:
        """楽器の言葉の分離の親（その他）のタグ（秒, 527）。タグ付けは使い終えたら手放す。"""
        from an_separation import verify

        parents = {plan.canonical(node["parent"]): node["parent"] for node in nodes}
        if not parents:
            return {}
        tagger = verify.Tagger.load(self.models.resolve("panns_cnn14"), device=self.device, checkpoint=self._checkpoint)
        try:
            return {key: tagger.seconds(self.audio(parent), self.rate) for key, parent in parents.items()}
        finally:
            tagger.close()

    def frame_probabilities(self, items: list[tuple[dict, str]]) -> dict[tuple[str, str], "np.ndarray"]:
        """(節, 言葉) ごとの、40 msごとの「その言葉の音が鳴っている」確率。検出器は使い終えたら手放す。"""
        from an_separation import pe_frame

        out: dict[tuple[str, str], np.ndarray] = {}
        wanted: dict[str, list[str]] = {}
        nodes: dict[str, dict] = {}
        for node, prompt in items:
            key = plan.canonical(node)
            nodes[key] = node
            if prompt not in wanted.setdefault(key, []):
                wanted[key].append(prompt)
        if not wanted:
            return out
        self.report(provider=pe_frame.PROVIDER, loading=True)
        detector = pe_frame.Detector(self.models.bundle(f"pe_a_frame_{pe_frame.SIZE}"), device=self.device)
        self.used["frames"] = {"engine_id": pe_frame.engine_revision()["engine_id"]}
        try:
            for key, prompts in wanted.items():
                self._checkpoint()
                audio = self.audio(nodes[key])
                if float(np.abs(audio).max(initial=0.0)) == 0.0:
                    probabilities = np.zeros((len(prompts), max(1, int(np.ceil(
                        len(audio) / self.rate * pe_frame.FRAMES_PER_SECOND)))), dtype=np.float32)
                else:
                    self.report(provider=pe_frame.PROVIDER, prompts=prompts)
                    probabilities = detector.frame_probabilities(audio, self.rate, prompts, checkpoint=self._checkpoint)
                for prompt, row in zip(prompts, probabilities):
                    out[(key, prompt)] = row
        finally:
            detector.close()
        return out

    def prepare(self, expressions: list[dict]) -> None:
        """式に要る節を、modelの種類ごとにまとめて計算する。同時に2つの大きなmodelを載せない:
        専門modelの節 → 楽器の親のタグ（その楽器しか鳴っていない秒）→ 言葉の分離に渡す時刻（検出器）→
        言葉の分離（SAM）の順。"""
        from an_separation import verify

        every = []
        for expression in expressions:
            for node in plan.nodes(expression):
                if all(plan.canonical(node) != plan.canonical(seen) for seen in every):
                    every.append(node)
        for node in every:
            if node["node"] == "model":
                self._wanted.setdefault((node["model"], plan.canonical(node["parent"])), set()).add(node["stem"])
        order = {"dnr": 0, "vocals": 1, "lead": 2, "voices": 2, "stems": 3, "model": 3, "text": 4, "sum": 5,
                 "subtract": 5, "source": -1}
        for node in sorted(every, key=lambda item: order.get(item["node"], 6)):
            if node["node"] in {"dnr", "vocals", "lead", "voices", "stems", "model"}:
                self.path(node)
        texts = [node for node in every if node["node"] == "text" and plan.canonical(node) not in self._paths]
        instruments = [node for node in texts if node.get("instrument")
                       and plan.canonical(node) not in self._whole]
        if instruments:
            tags = self.instrument_tags(instruments)
            for node in instruments:
                _, alone = verify.instrument_seconds(tags[plan.canonical(node["parent"])], node["instrument"])
                self._whole[plan.canonical(node)] = alone
        anchored = [node for node in texts if node.get("anchors") == "frames"
                    and plan.canonical(node) not in self._spans]
        if anchored:
            # 言葉の分離の親は専門modelの節か元の音（計算済み）。検出器とSAMを同時に載せない。
            probabilities = self.frame_probabilities([(node["parent"], node["prompt"]) for node in anchored])
            from an_separation import pe_frame

            for node in anchored:
                flags = probabilities[(plan.canonical(node["parent"]), node["prompt"])] > verify.SPAN_PROBABILITY
                self._spans[plan.canonical(node)] = tuple(pe_frame.frames_to_spans(flags))
        for node in texts:
            self.path(node)
        self.release_text_engine()
