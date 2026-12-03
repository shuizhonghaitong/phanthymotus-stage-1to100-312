"""Protocol and numeric behaviour of the CUDA Whisper Turbo adapter.

The real worker needs CUDA and the 548 MB GGML model; these tests replace it
with a tiny executable that speaks the same JSON lines, so the adapter's
process lifecycle, language tag and numeric rendering are covered without a
Jetson or a model.
"""
from __future__ import annotations

import io
import json
import sys
import wave
from pathlib import Path

PERCEPTION_ROOT = Path(__file__).resolve().parents[1]
if str(PERCEPTION_ROOT) not in sys.path:
    sys.path.insert(0, str(PERCEPTION_ROOT))

from plugins.whisper_turbo import WhisperTurboAdapter  # noqa: E402
from plugins.whisper_turbo import _strip_repetition_loops
import pytest
import time


def _wav_bytes(seconds: float = 0.1) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(16000)
        output.writeframes(b"\x00\x00" * int(16000 * seconds))
    return buffer.getvalue()


def _fake_worker(path: Path, text: str = "hello 2024", language: str = "en") -> None:
    path.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        "print(json.dumps({'ready': True, 'gpu': True, 'load_s': 0.01}), flush=True)\n"
        "for line in sys.stdin:\n"
        f"    print(json.dumps({{'raw_text': {text!r}, 'predicted_language': {language!r}}}), flush=True)\n")
    path.chmod(0o755)


def test_transcribe_rich_returns_text_and_language(tmp_path, monkeypatch):
    worker = tmp_path / "worker"
    _fake_worker(worker)
    (tmp_path / "model.bin").write_bytes(b"model")
    monkeypatch.setenv("WHISPER_TURBO_WORKER", str(worker))
    adapter = WhisperTurboAdapter(str(tmp_path), "gpu", 2)
    try:
        text, tags = adapter.transcribe_rich(_wav_bytes(), "auto")
    finally:
        adapter.close()
    assert text == "hello 2024"
    assert tags == {"lang": "en"}
    assert adapter.last_language == "en"


def test_unknown_language_is_not_published(tmp_path, monkeypatch):
    worker = tmp_path / "worker"
    _fake_worker(worker, text="plain", language="xx")
    (tmp_path / "model.bin").write_bytes(b"model")
    monkeypatch.setenv("WHISPER_TURBO_WORKER", str(worker))
    adapter = WhisperTurboAdapter(str(tmp_path), "gpu", 2)
    try:
        text, tags = adapter.transcribe_rich(_wav_bytes(), "auto")
    finally:
        adapter.close()
    assert text == "plain"
    assert tags == {}


def test_cpu_is_rejected():
    import pytest
    with pytest.raises(ValueError):
        WhisperTurboAdapter("/does/not/exist", "cpu", 2)


@pytest.mark.parametrize('unit,separator,count', [
    ('ขอบคุณครับ', '', 200), ('ขอบคุณครับ', ' ', 200),
    ('ありがとうございます', '', 120), ('ありがとうございます', '。', 120),
    ('谢谢大家', '，', 5), ('Спасибо за просмотр', '! ', 5),
    ('Vielen Dank fürs Zuschauen', '. ', 4),
    ('Merci beaucoup pour votre attention', '; ', 4),
    ('Gracias por ver este vídeo', ', ', 4),
    ('एलसेबत वासबोर्दी सेमेजास मरिया', ' ', 2),
    ('one two three four', ' ', 2), ('no', ' ', 3),
])
def test_repetition_loops(unit, separator, count):
    raw = separator.join([unit] * count)
    assert _strip_repetition_loops(raw) == unit
    assert _strip_repetition_loops('前文。' + raw) == '前文。' + unit


@pytest.mark.parametrize('text', [
    '大使馆全年都为各类政治人物和公众举办了许多活动包括庆祝以色列独立日独立日',
    '哈哈', '谢谢', 'はは', '10000', '1000', '2026', '5555', '000',
    'very very good', 'no no', 'ดีๆ', '独立日独立日', '123 123 123',
])
def test_safety(text):
    assert _strip_repetition_loops('  ' + text + '  ') == text


def test_idempotence_and_latency():
    samples = ['ขอบคุณครับ' * 200, 'hello, ' * 100, 'abcabcabcxyzxyzxyz',
               'ありがとうございます。' * 100, '10000', 'very very good']
    for text in samples:
        once = _strip_repetition_loops(text)
        assert _strip_repetition_loops(once) == once
    raw = ('ขอบคุณครับ' * 250)[:2000]
    timings = []
    for _ in range(30):
        start = time.perf_counter_ns()
        _strip_repetition_loops(raw, 'th')
        timings.append((time.perf_counter_ns() - start) / 1e6)
    assert max(timings) < 5, timings


def test_adapter_strips_before_render(tmp_path, monkeypatch):
    worker = tmp_path / 'worker'
    _fake_worker(worker, 'ขอบคุณครับ' * 30, 'th')
    (tmp_path / 'model.bin').write_bytes(b'model')
    monkeypatch.setenv('WHISPER_TURBO_WORKER', str(worker))
    adapter = WhisperTurboAdapter(str(tmp_path))
    seen = []
    def render(text, language):
        seen.append((text, language))
        return 'rendered:' + text
    monkeypatch.setattr(adapter, '_render', render)
    try:
        assert adapter._transcribe(_wav_bytes(), 'auto') == ('rendered:ขอบคุณครับ', 'th')
        assert seen == [('ขอบคุณครับ', 'th')]
    finally:
        adapter.close()
