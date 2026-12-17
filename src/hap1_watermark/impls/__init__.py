"""Watermark scheme implementations (one module per scheme, registered in hap1_watermark.factory.builtins).

Naming: module hap1_watermark/impls/<name>.py defines <Name>Scheme (registered as "<name>") and
<Name>Options; its Embedder/Detector implementations are private (_<Name>Embedder,
_<Name>Detector) and are created only through the scheme.

Modules are imported lazily by the factory, so only the schemes you create get imported.
"""
