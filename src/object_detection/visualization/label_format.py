from collections.abc import Sequence
from dataclasses import dataclass

from array_type import Float64Array, Int64Array


@dataclass(frozen=True)
class LabelFormat:
    """
    Text of each detection's label: optional track id, class name and confidence, in that order.

    With the defaults a label reads ``"#7 person 92%"`` when track ids are given and ``"person 92%"`` otherwise.

    Attributes
    ----------
    is_track_id_shown : bool
        Whether to show the track id when the caller gives track ids.
    is_class_name_shown : bool
        Whether to show the canonical class name.
    is_confidence_shown : bool
        Whether to show the confidence as a percentage.
    confidence_decimals : int
        Decimal places of the percentage.
    track_id_prefix : str
        Text before the track id.
    separator : str
        Text between the parts.

    Raises
    ------
    ValueError
        If ``confidence_decimals`` is negative or a text holds a line break.
    """

    is_track_id_shown: bool = True
    is_class_name_shown: bool = True
    is_confidence_shown: bool = True
    confidence_decimals: int = 0
    track_id_prefix: str = "#"
    separator: str = " "

    def __post_init__(self) -> None:
        if self.confidence_decimals < 0:
            raise ValueError(f"confidence_decimals must not be negative. got {self.confidence_decimals}")
        if any(character in text for text in (self.track_id_prefix, self.separator) for character in "\r\n"):
            raise ValueError("track_id_prefix and separator must not hold line breaks.")

    def texts(self, class_names: Sequence[str], confidences: Float64Array, track_ids: Int64Array | None) -> list[str]:
        """
        Format the label text of each detection.

        Parameters
        ----------
        class_names : Sequence[str]
            Class name of each detection.
        confidences : Float64Array
            Confidence of each detection in ``[0, 1]``, shape (N,).
        track_ids : Int64Array | None
            Track id of each detection, shape (N,), or None when the detections are not tracked.

        Returns
        -------
        list[str]
            One text per detection; empty when every part is hidden.
        """
        percentages: list[float] = (confidences * 100.0).tolist()
        identifiers: list[int] | None = None if track_ids is None else track_ids.tolist()
        texts: list[str] = []
        for index, class_name in enumerate(class_names):
            parts: list[str] = []
            if self.is_track_id_shown and identifiers is not None:
                parts.append(f"{self.track_id_prefix}{identifiers[index]}")
            if self.is_class_name_shown:
                parts.append(class_name)
            if self.is_confidence_shown:
                parts.append(f"{percentages[index]:.{self.confidence_decimals}f}%")
            texts.append(self.separator.join(parts))
        return texts
