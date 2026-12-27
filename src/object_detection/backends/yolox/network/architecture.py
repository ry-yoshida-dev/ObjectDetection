from enum import StrEnum


class YoloxArchitecture(StrEnum):
    """
    Sizes of YOLOX, which a checkpoint does not name: the ``depth``, ``width`` and ``depthwise`` of its ``exps``.

    Attributes
    ----------
    NANO, TINY, S, M, L, X : str
        The sizes with a CSPDarknet backbone, smallest first. ``NANO`` alone has depthwise convolutions.
    """

    NANO = "nano"
    TINY = "tiny"
    S = "s"
    M = "m"
    L = "l"
    X = "x"

    @property
    def block_count(self) -> int:
        """
        Bottlenecks of the shortest stages; the longest have three times as many.

        Returns
        -------
        int
            ``round(3 * depth)``.
        """
        match self:
            case YoloxArchitecture.NANO | YoloxArchitecture.TINY | YoloxArchitecture.S:
                return 1
            case YoloxArchitecture.M:
                return 2
            case YoloxArchitecture.L:
                return 3
            case YoloxArchitecture.X:
                return 4

    @property
    def base_channels(self) -> int:
        """
        Channels after the first layer, which every other layer has a multiple of.

        Returns
        -------
        int
            ``64 * width``.
        """
        match self:
            case YoloxArchitecture.NANO:
                return 16
            case YoloxArchitecture.TINY:
                return 24
            case YoloxArchitecture.S:
                return 32
            case YoloxArchitecture.M:
                return 48
            case YoloxArchitecture.L:
                return 64
            case YoloxArchitecture.X:
                return 80

    @property
    def is_depthwise(self) -> bool:
        """
        Whether 3x3 convolutions are split into a depthwise and a pointwise one.

        Returns
        -------
        bool
            True for ``NANO``.
        """
        return self is YoloxArchitecture.NANO
