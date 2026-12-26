from license_kit import LicenseDefinition, LicenseTerms, Permission

UNDECLARED_LICENSE: LicenseDefinition = LicenseDefinition(
    title="Licensing not declared to object_detection",
    short_title="Undeclared",
    identifier="LicenseRef-Undeclared",
    url=None,
    terms=LicenseTerms(
        commercial_use=Permission.UNSPECIFIED,
        non_research_use=Permission.UNSPECIFIED,
        ai_training=Permission.UNSPECIFIED,
        modification=Permission.UNSPECIFIED,
        redistribution=Permission.UNSPECIFIED,
        modified_redistribution=Permission.UNSPECIFIED,
        network_service=Permission.UNSPECIFIED,
        attribution=None,
        modification_notice=None,
        source_disclosure=None,
        downstream_terms=None,
        share_alike=None,
    ),
)
"""
Licensing assumed for checkpoints the catalog does not know and the caller does not describe: every kind of use is
unspecified, so a ``UsePolicy`` refuses them unless it accepts ``Permission.UNSPECIFIED``.
"""
