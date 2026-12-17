"""hap_watermark: telephony-robust audio watermarking behind a pluggable embedder/detector SPI.

    hap_watermark.spi       interfaces: Scheme, Embedder, Detector, Detection
    hap_watermark.factory   SchemeFactory (register / create), options parsing, `default_factory` with the built-ins
    hap_watermark.base      BaseScheme: convenience base for implementations
    hap_watermark.impls     implementations: dsss
    hap_watermark.adapters  at_rate(): run a scheme at another pipeline sample rate
    hap_watermark.util      payload helpers

    import hap_watermark
    scheme = hap_watermark.default_factory.create("dsss", {"level_dbfs": "-57"})
    embedder = hap_watermark.at_rate(scheme.embedder(payload), 8000, scheme)
    detector = hap_watermark.at_rate(scheme.detector(), 8000, scheme)
"""

from importlib.metadata import PackageNotFoundError, version

from .adapters import at_rate
from .base import BaseScheme
from .factory import SchemeFactory, default_factory
from .spi import Detection, Detector, EmbedEvent, Embedder, EventSource, Scheme

try:
    __version__ = version("hap-watermark")
except PackageNotFoundError:  # running from a source tree without installation
    __version__ = "0+unknown"

__all__ = ["__version__", "BaseScheme", "Detection", "Detector", "EmbedEvent", "Embedder", "EventSource", "Scheme", "SchemeFactory",
           "at_rate", "default_factory"]
