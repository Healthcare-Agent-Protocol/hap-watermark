"""Implementations shipped in hap_watermark.impls, as lazy "module:Class" paths.

Other implementations can be registered at runtime: default_factory.register(name, "module:Class").
"""

BUILTIN_IMPLS = {
    "dsss": "hap_watermark.impls.dsss:DsssScheme",
}
