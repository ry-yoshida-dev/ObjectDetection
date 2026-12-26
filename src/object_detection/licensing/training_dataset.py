from enum import StrEnum
from functools import cache

from license_kit import LicenseDefinition, LicenseTerms, ObligationCondition, ObligationTrigger, Permission, WorkScope


class TrainingDataset(StrEnum):
    """
    Datasets checkpoints were trained on, with the terms of each as they may bear on the trained weights.

    Whether the terms of training data reach the weights trained on it is legally unsettled, so the terms are modelled
    without guessing: what the dataset's own terms state for the data is kept for the weights only where it cannot
    harm the user to follow it (attribution of the annotations), and every point the terms leave open for the weights
    is ``Permission.UNSPECIFIED``, to be confirmed with the rights holders or a lawyer.

    Attributes
    ----------
    COCO : str
        Microsoft COCO (https://cocodataset.org/#termsofuse): the annotations are licensed under CC BY 4.0 by the
        COCO Consortium; the consortium does not own the images, whose use "must abide by the Flickr Terms of Use",
        and many of them carry non-commercial Creative Commons licenses. Commercial use of weights trained on them is
        therefore unspecified; attribution follows the annotations' CC BY 4.0 when the weights are redistributed.
    OBJECTS365 : str
        Objects365 (https://www.objects365.org/download.html): "available for the academic purpose only"; the
        annotations are licensed under CC BY 4.0 by the Objects365 Consortium, and the images follow the Flickr Terms
        of Use and must not be distributed. Commercial and other non-research use of weights trained on it is
        unspecified; attribution follows the annotations' CC BY 4.0 when the weights are redistributed.
    """

    COCO = "coco"
    OBJECTS365 = "objects365"

    @property
    def definition(self) -> LicenseDefinition:
        """
        The terms of the dataset as a license of the weights trained on it.

        Returns
        -------
        LicenseDefinition
            Terms built once per process.
        """
        return _define(self)


_ATTRIBUTION_ON_REDISTRIBUTION: ObligationCondition = ObligationCondition(
    trigger=ObligationTrigger.REDISTRIBUTION, scope=WorkScope.ANY_FORM
)


@cache
def _define(dataset: TrainingDataset) -> LicenseDefinition:
    match dataset:
        case TrainingDataset.COCO:
            return LicenseDefinition(
                title="COCO Terms of Use, as they bear on weights trained on COCO",
                short_title="COCO terms",
                identifier="LicenseRef-COCO-Terms-of-Use",
                url="https://cocodataset.org/#termsofuse",
                terms=LicenseTerms(
                    commercial_use=Permission.UNSPECIFIED,
                    non_research_use=Permission.ALLOWED,
                    ai_training=Permission.ALLOWED,
                    modification=Permission.ALLOWED,
                    redistribution=Permission.ALLOWED,
                    modified_redistribution=Permission.ALLOWED,
                    network_service=Permission.ALLOWED,
                    attribution=_ATTRIBUTION_ON_REDISTRIBUTION,
                    modification_notice=None,
                    source_disclosure=None,
                    downstream_terms=None,
                    share_alike=None,
                ),
            )
        case TrainingDataset.OBJECTS365:
            return LicenseDefinition(
                title="Objects365 license, as it bears on weights trained on Objects365",
                short_title="Objects365 terms",
                identifier="LicenseRef-Objects365-License",
                url="https://www.objects365.org/download.html",
                terms=LicenseTerms(
                    commercial_use=Permission.UNSPECIFIED,
                    non_research_use=Permission.UNSPECIFIED,
                    ai_training=Permission.ALLOWED,
                    modification=Permission.ALLOWED,
                    redistribution=Permission.ALLOWED,
                    modified_redistribution=Permission.ALLOWED,
                    network_service=Permission.ALLOWED,
                    attribution=_ATTRIBUTION_ON_REDISTRIBUTION,
                    modification_notice=None,
                    source_disclosure=None,
                    downstream_terms=None,
                    share_alike=None,
                ),
            )
