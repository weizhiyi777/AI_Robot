"""本地语音转文字（ASR）：faster-whisper + 中文后处理。

浏览器录音（webm/ogg/mp4/wav）POST 到 `/api/asr`，本模块负责在本地 GPU/CPU
上转写为简体中文文本。模型默认使用 `assets/models/faster-whisper-medium`
（由 `scripts/setup_asr.sh` 下载，来自 hf-mirror，无需访问 huggingface.co）。
"""

from __future__ import annotations

import os
import re
import tempfile
import threading
import time
from pathlib import Path

import zhconv

PROJECT_ROOT = Path(__file__).resolve().parents[3]
MODELS_ROOT = PROJECT_ROOT / "assets" / "models"

# 领域热词：只用于偏置识别，不把整段提示词塞进 initial_prompt。
# 之前用 initial_prompt 注入领域词，模型在静音/噪声上会复读提示词或
# 产生“请不吝点赞”等 Whisper 典型幻觉。
ASR_HOTWORDS = (
    "红方块 红色方块 绿方块 绿色方块 蓝方块 蓝色方块 "
    "蓝箱 蓝框 蓝色方框 绿箱 绿框 绿色方框 "
    "放进箱子 放到 取出来 继续 停止 暂停 回原点 桌角 外侧 方位"
)

# 语音同音/近音纠错（机器人领域常用词）
_CORRECTIONS = {
    "篮箱": "蓝箱",
    "篮框": "蓝框",
    "蓝色箱": "蓝色箱",
    "回源点": "回原点",
    "回远点": "回原点",
    "回原点是": "回原点",
    "方快": "方块",
    "红色放块": "红色方块",
    "绿色放块": "绿色方块",
    "蓝色放块": "蓝色方块",
    "绿箱孑": "绿箱",
    "蓝箱孑": "蓝箱",
}

# Whisper 在静音/非语音上常见的幻觉文本；命中时按“未识别到有效语音”处理。
_HALLUCINATION_RE = re.compile(
    r"(请不吝点赞|订阅.*转发|打赏支持|明镜|点点栏目|谢谢收看|"
    r"感谢观看|字幕由|以下是普通话的简体中文机器人指令|"
    r"这些简体中文机器人指令)"
)


def _looks_like_hallucination(text: str) -> bool:
    """过滤静音噪声引发的复读/常见幻觉文本。"""
    t = str(text or "").strip()
    if not t:
        return False
    if _HALLUCINATION_RE.search(t):
        return True
    parts = [p for p in re.split(r"[，,。.!！?？、;；\s]+", t) if len(p) >= 2]
    if len(parts) >= 4:
        uniq = set(parts)
        if len(uniq) == 1:
            return True
        if len(parts) >= 6 and len(uniq) <= 2:
            return True
    return False


class ASRError(RuntimeError):
    """ASR 不可用或转写失败。"""


def normalize_text(text: str) -> str:
    """繁体 -> 简体、去除首尾标点并修正常见同音词。"""
    text = zhconv.convert(text or "", "zh-cn")
    for wrong, right in _CORRECTIONS.items():
        text = text.replace(wrong, right)
    text = text.strip()
    text = re.sub(r"^[，,。.！!？?、\s]+", "", text)
    text = re.sub(r"[。.！!？?、\s]+$", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


class WhisperASR:
    """faster-whisper 封装：懒加载模型，线程安全转写。"""

    def __init__(
        self,
        model_name: str = "medium",
        device: str = "auto",
        models_root: Path | None = None,
    ):
        self.model_name = str(model_name)
        self.requested_device = device or "auto"
        self.models_root = Path(models_root or MODELS_ROOT)
        self.model_path: Path | None = None
        self._model = None
        self._device: str | None = None
        self._compute_type: str | None = None
        self._load_error: str | None = None
        self._load_lock = threading.Lock()
        self._transcribe_lock = threading.Lock()

    # ---- 模型定位 / 加载 ------------------------------------------
    def resolve_model_path(self) -> Path | None:
        if self.model_path is not None:
            return self.model_path
        raw = Path(self.model_name).expanduser()
        candidates = [
            raw,
            self.models_root / f"faster-whisper-{self.model_name}",
            self.models_root / self.model_name,
        ]
        for p in candidates:
            if (p / "model.bin").exists():
                self.model_path = p
                return p
        return None

    def available(self) -> bool:
        """依赖和模型文件是否就绪（不触发模型加载）。"""
        try:
            import faster_whisper  # noqa: F401
        except Exception:
            return False
        return self.resolve_model_path() is not None

    def status(self) -> dict:
        path = self.resolve_model_path()
        return {
            "enabled": True,
            "model": self.model_name,
            "model_found": path is not None,
            "model_path": str(path) if path else None,
            "loaded": self._model is not None,
            "device": self._device,
            "compute_type": self._compute_type,
            "error": self._load_error,
        }

    def _ensure_loaded(self):
        if self._model is not None:
            return self._model
        with self._load_lock:
            if self._model is not None:
                return self._model
            try:
                from faster_whisper import WhisperModel
            except Exception as e:
                self._load_error = (
                    "未安装 faster-whisper，请执行 pip install -e '.[voice]'"
                )
                raise ASRError(self._load_error) from e
            path = self.resolve_model_path()
            if path is None:
                self._load_error = (
                    f"未找到语音模型 faster-whisper-{self.model_name}，"
                    "请运行 ./scripts/setup_asr.sh 下载"
                )
                raise ASRError(self._load_error)

            want = self.requested_device
            if want == "auto":
                want = "cuda"
            attempts: list[tuple[str, str]] = []
            if want == "cuda":
                attempts = [("cuda", "float16"), ("cpu", "int8")]
            else:
                attempts = [("cpu", "int8")]
            last_err: Exception | None = None
            for dev, comp in attempts:
                try:
                    model = WhisperModel(
                        str(path), device=dev, compute_type=comp
                    )
                    self._model = model
                    self._device = dev
                    self._compute_type = comp
                    self._load_error = None
                    return model
                except Exception as e:  # CUDA 库缺失/显存不足时回退 CPU
                    last_err = e
            self._load_error = f"加载语音模型失败: {last_err}"
            raise ASRError(self._load_error) from last_err

    def warmup(self) -> None:
        try:
            self._ensure_loaded()
        except Exception:
            pass

    # ---- 转写 -----------------------------------------------------
    def transcribe_bytes(
        self,
        data: bytes,
        suffix: str = ".webm",
        language: str = "zh",
    ) -> dict:
        if not data or len(data) < 200:
            raise ASRError("录音太短")
        t0 = time.perf_counter()
        load_t0 = time.perf_counter()
        model = self._ensure_loaded()
        load_ms = (time.perf_counter() - load_t0) * 1000
        tmp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                suffix=suffix, delete=False
            ) as f:
                f.write(data)
                tmp_path = f.name
            with self._transcribe_lock:
                segments, info = model.transcribe(
                    tmp_path,
                    language=language or None,
                    beam_size=5,
                    temperature=0.0,
                    # 服务端再跑一次 VAD，过滤静音/纯噪声片段，避免 Whisper 幻觉
                    vad_filter=True,
                    vad_parameters={
                        "min_silence_duration_ms": 300,
                        "speech_pad_ms": 120,
                    },
                    initial_prompt=None,
                    hotwords=ASR_HOTWORDS,
                    condition_on_previous_text=False,
                )
                raw = "".join(seg.text for seg in segments)
        except ASRError:
            raise
        except Exception as e:
            raise ASRError(f"转写失败: {type(e).__name__}: {e}") from e
        finally:
            if tmp_path:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
        text = normalize_text(raw)
        if _looks_like_hallucination(text):
            text = ""
        elapsed_ms = (time.perf_counter() - t0) * 1000
        return {
            "text": text,
            "raw": raw,
            "language": getattr(info, "language", language),
            "audio_duration_s": round(float(getattr(info, "duration", 0.0)), 2),
            "elapsed_ms": round(elapsed_ms, 1),
            "load_ms": round(load_ms, 1),
            "model": self.model_name,
            "device": self._device,
        }
