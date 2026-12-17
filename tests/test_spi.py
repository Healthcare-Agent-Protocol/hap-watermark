"""SPI and factory behaviour."""

import inspect
from dataclasses import dataclass

import numpy as np
import pytest

import hap1_watermark
from hap1_watermark import BaseScheme, Detection, Detector, Embedder, SchemeFactory, spi
from hap1_watermark.factory import parse_opts
from hap1_watermark.util import payload_from_hex, payload_hex


def test_spi_module_is_interfaces_only():
    concrete = [f"{c.__name__}.{n}" for c in (spi.Embedder, spi.Detector, spi.Scheme, spi.EventSource)
                for n, f in vars(c).items() if inspect.isfunction(f) and not getattr(f, "__isabstractmethod__", False)]
    functions = [n for n, v in vars(spi).items() if inspect.isfunction(v) and v.__module__ == spi.__name__]
    assert concrete == [] and functions == []


def test_version_is_set():
    assert hap1_watermark.__version__


def test_default_factory_has_dsss():
    assert "dsss" in hap1_watermark.default_factory.names()


def test_factory_errors():
    f = SchemeFactory.with_builtins()
    with pytest.raises(ValueError, match="unknown scheme"):
        f.create("nope")
    with pytest.raises(ValueError, match="unknown option"):
        f.create("dsss", {"levle": "1"})
    with pytest.raises(TypeError):
        f.register("bad", int)
    f.register("lazy", "builtins:int")  # strings are checked on first use
    with pytest.raises(TypeError):
        f.scheme_class("lazy")


def test_option_coercion():
    s = hap1_watermark.default_factory.create("dsss", parse_opts(["payload_bits=128", "level_dbfs=-50",
                                                                   "speech_margin_db=none", "gap_fill=silence"]))
    o = s.options
    assert (o.payload_bits, o.level_dbfs, o.speech_margin_db, o.gap_fill) == (128, -50.0, None, "silence")


def test_parse_opts_rejects_bad_pairs():
    with pytest.raises(ValueError):
        parse_opts(["novalue"])


def test_payload_helpers():
    s = hap1_watermark.default_factory.create("dsss")
    assert payload_from_hex(s, None) == bytes.fromhex("0123456789ABCDEF")
    assert payload_from_hex(s, "0xff") == bytes(7) + b"\xff"
    assert payload_hex(b"\x01\xab") == "0x01AB"
    with pytest.raises(ValueError):
        payload_from_hex(s, "0x" + "11" * 9)


def test_custom_scheme_plugs_in():
    @dataclass
    class EchoOptions:
        gain: float = 1.0

    class _Emb(Embedder):
        sample_rate = 8000

        def process(self, audio):
            return audio

    class _Det(Detector):
        sample_rate = 8000

        def push(self, audio):
            return Detection(payload=b"\x2a", confidence=1.0, at_sample=len(audio), verified=False)

    class EchoScheme(BaseScheme):
        name = "echo"
        Options = EchoOptions
        payload_bits = 8
        sample_rate = 8000

        def embedder(self, payload):
            self.check_payload(payload)
            return _Emb()

        def detector(self):
            return _Det()

    f = SchemeFactory()
    f.register("echo", EchoScheme)
    s = f.create("echo", {"gain": "2"})
    assert s.options.gain == 2.0 and "echo: 8-bit payload" in s.describe()
    assert s.detector().push(np.zeros(10, np.float32)).payload == b"\x2a"
    with pytest.raises(ValueError):
        s.embedder(b"\x01\x02")
