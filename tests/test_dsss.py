"""DSSS scheme: coding, embed -> channel -> detect round trips, options, frame events."""

import re
from pathlib import Path

import numpy as np
import pytest

import hap_watermark
from hap_watermark.impls import dsss as _dsss

FS, PACKET = 8000, 160
PAYLOAD = bytes.fromhex("0123456789ABCDEF")


def pcmu_roundtrip(x: np.ndarray) -> np.ndarray:
    """G.711 mu-law encode + decode (enough of a phone channel for tests)."""
    pcm14 = np.round(np.clip(x, -1, 1) * 32767).astype(np.int32) >> 2
    sign = np.where(pcm14 < 0, 0x80, 0)
    mag = np.minimum(np.where(pcm14 < 0, -pcm14, pcm14) + 0x21, 0x1FFF)
    exp = np.clip(np.floor(np.log2(mag >> 5)), 0, 7).astype(np.int32)
    code = ~(sign | (exp << 4) | ((mag >> (exp + 1)) & 0x0F)) & 0xFF
    u = ~code & 0xFF
    m = ((((u & 0x0F) << 3) + 0x84) << ((u >> 4) & 7)) - 0x84
    return (np.where(u & 0x80, -m, m) / 32768.0).astype(np.float32)


def speechlike(n: int, seed: int = 0) -> np.ndarray:
    """Loud, bursty, low-pass noise standing in for speech (~-20 dBFS while 'talking')."""
    rng = np.random.default_rng(seed)
    x = np.convolve(rng.normal(0, 1, n), np.ones(6) / 6, "same").astype(np.float32)
    env = np.repeat(rng.random(n // 1600 + 1) < 0.7, 1600)[:n]  # 200 ms talk/pause blocks
    return (0.1 * x * env).astype(np.float32)


def embed(scheme, payload: bytes, voice: np.ndarray, block: int = PACKET):
    e = scheme.embedder(payload)
    out, events = [], []
    for i in range(0, len(voice), block):
        out.append(e.process(voice[i:i + block]))
        events += e.drain_events()
    return np.concatenate(out), events


def detect(scheme, rx: np.ndarray, block: int = PACKET):
    d = scheme.detector()
    for i in range(0, len(rx), block):
        r = d.push(rx[i:i + block])
        if r is not None:
            return r
    return None


def phone_channel(x: np.ndarray, seed: int = 1, invert: bool = False) -> np.ndarray:
    rng = np.random.default_rng(seed)
    y = np.concatenate([np.zeros(int(rng.integers(0, 20)) * PACKET + 43, np.float32), x])  # unknown offset
    y = -y if invert else y
    y = pcmu_roundtrip(y)
    for t in (int(1.3 * FS) // PACKET * PACKET, int(4.1 * FS) // PACKET * PACKET):  # jitter-buffer repeats
        y = np.concatenate([y[:t], y[t - PACKET:t], y[t:]])
    return pcmu_roundtrip(y * 0.7)


def create(**opts):
    return hap_watermark.default_factory.create("dsss", {k: str(v) for k, v in opts.items()})


# --- coding --------------------------------------------------------------------------------
@pytest.mark.parametrize("bits", [64, 128])
def test_codec_roundtrip_and_error_correction(bits):
    rng = np.random.default_rng(bits)
    codec = _dsss._codec(bits)
    p = rng.integers(0, 2, bits).astype(np.uint8)
    sym = codec.encode(p)
    assert len(sym) == 2 * (bits + 22)
    assert np.array_equal(codec.decode(sym), p)
    flipped = sym.copy()
    flipped[rng.choice(len(sym), int(0.03 * len(sym)), replace=False)] *= -1  # 3% hard errors
    assert np.array_equal(codec.decode(flipped), p)
    assert codec.decode(-sym) is None  # CRC rejects garbage


def test_crc_rejects_noise():
    codec = _dsss._codec(64)
    rng = np.random.default_rng(0)
    assert all(codec.decode(rng.normal(0, 1, codec.n_coded)) is None for _ in range(300))


# --- round trips ---------------------------------------------------------------------------
def test_roundtrip_silent_caller_through_phone_channel():
    s = create()
    tx, _ = embed(s, PAYLOAD, np.zeros(FS * 8, np.float32))
    r = detect(s, phone_channel(tx))
    assert r is not None and r.payload == PAYLOAD and r.verified
    assert r.at_sample / FS < 4.5  # first frame (2.84 s) + offset + margin


def test_roundtrip_inverted_polarity():
    s = create()
    tx, _ = embed(s, PAYLOAD, np.zeros(FS * 8, np.float32))
    r = detect(s, phone_channel(tx, invert=True))
    assert r is not None and r.payload == PAYLOAD


def test_roundtrip_under_speech_with_speech_margin():
    s = create(speech_margin_db=20)
    tx, _ = embed(s, PAYLOAD, speechlike(FS * 12))
    r = detect(s, phone_channel(tx, seed=3))
    assert r is not None and r.payload == PAYLOAD


def test_roundtrip_128_bit_payload():
    s = create(payload_bits=128)
    p = bytes(range(16))
    assert s.payload_bits == 128
    tx, _ = embed(s, p, np.zeros(FS * 10, np.float32))
    r = detect(s, phone_channel(tx))
    assert r is not None and r.payload == p


def test_roundtrip_at_another_pipeline_rate():
    s = create()
    emb = hap_watermark.at_rate(s.embedder(PAYLOAD), 16000, s)
    det = hap_watermark.at_rate(s.detector(), 16000, s)
    tx = np.concatenate([emb.process(np.zeros(320, np.float32)) for _ in range(16000 * 8 // 320)])
    r = None
    for i in range(0, len(tx), 320):
        r = det.push(tx[i:i + 320])
        if r is not None:
            break
    assert r is not None and r.payload == PAYLOAD


def test_detector_ignores_unwatermarked_audio():
    s = create()
    assert detect(s, pcmu_roundtrip(speechlike(FS * 10, seed=5))) is None


def test_frame_layout_mismatch_does_not_decode():
    tx, _ = embed(create(), PAYLOAD, np.zeros(FS * 8, np.float32))
    assert detect(create(chips_per_symbol=80), phone_channel(tx)) is None


# --- options and events ----------------------------------------------------------------------
@pytest.mark.parametrize("block", [160, 77, 5000])
def test_frame_events_with_gap_and_start_delay(block):
    s = create(gap_s=1, start_delay_s=2)
    _, events = embed(s, PAYLOAD, np.zeros(FS * 13, np.float32), block=block)
    starts = [e.at_sample / FS for e in events if e.kind == "frame_start"]
    frames = [e for e in events if e.kind == "frame"]
    period = 2.836 + 1.0
    assert starts == pytest.approx([2.0 + k * period for k in range(len(starts))], abs=1e-3)
    assert [f.info["end_sample"] - f.info["start_sample"] for f in frames] == [_dsss._frame_chips(s.options)] * len(frames)
    assert all(f.info["payload"] == "0x0123456789ABCDEF" for f in frames)


def test_start_delay_and_gap_still_decode():
    s = create(gap_s=1, start_delay_s=3)
    tx, _ = embed(s, PAYLOAD, np.zeros(FS * 10, np.float32))
    r = detect(s, phone_channel(tx))
    assert r is not None and r.payload == PAYLOAD


@pytest.mark.parametrize("opts", [{"payload_bits": 100}, {"payload_bits": 0}, {"payload_bits": 264},
                                  {"gap_s": -1}, {"gap_fill": "pink"}, {"start_delay_s": -1}])
def test_invalid_options_rejected(opts):
    with pytest.raises(ValueError):
        create(**opts)


def test_wrong_payload_size_rejected():
    with pytest.raises(ValueError):
        create().embedder(b"\x01\x02")


def test_missing_bed_path_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        create(bed_path=tmp_path / "nope.wav").embedder(PAYLOAD)


def test_readme_quick_start_runs():
    readme = (Path(__file__).resolve().parents[1] / "README.md")
    if not readme.exists():
        pytest.skip("README not available")
    code = re.search(r"## Quick start\s+```python\n(.*?)```", readme.read_text(), re.S).group(1)
    exec(compile(code, "README quick start", "exec"), {})


def test_sync_fft_reuse_and_length_changes():
    detector = create(sync_chips=1024).detector()
    silence = np.zeros(1600, np.float32)
    assert detector.push(silence) is None
    first = detector._sync_fft
    np.testing.assert_array_equal(first, np.conj(np.fft.rfft(detector._sync, 4096)))
    assert detector.push(silence) is None
    assert detector._sync_fft is first
    assert detector.push(np.zeros(4000, np.float32)) is None
    second = detector._sync_fft
    np.testing.assert_array_equal(second, np.conj(np.fft.rfft(detector._sync, 8192)))
    assert detector.push(np.zeros(10000, np.float32)) is None
    assert detector._sync_fft is second


@pytest.mark.parametrize("invert", [False, True])
def test_cached_sync_survives_bulk_input(invert):
    scheme = create()
    detector = scheme.detector()
    for _ in range(40):
        assert detector.push(np.zeros(PACKET, np.float32)) is None
    tx, _ = embed(scheme, PAYLOAD, np.zeros(4 * FS, np.float32))
    result = detector.push(-tx if invert else tx)
    assert result is not None and result.verified and result.payload == PAYLOAD
    assert result.at_sample == 40 * PACKET + len(tx)
