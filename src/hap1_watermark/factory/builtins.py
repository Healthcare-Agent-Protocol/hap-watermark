"""Implementations shipped in hap1_watermark.impls, as lazy "module:Class" paths.

Other implementations can be registered at runtime: default_factory.register(name, "module:Class").
"""

BUILTIN_IMPLS = {
    "dsss": "hap1_watermark.impls.dsss:DsssScheme",
}
