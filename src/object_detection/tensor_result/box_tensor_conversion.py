import torch
from geometry import Box2DFormat


class BoxTensorConversion:
    """
    Converts boxes held in torch tensors between the formats of ``geometry.Box2DFormat``, on their device.

    The arithmetic is that of ``geometry.Box2dConverter``, which works on NumPy arrays: aliases are standardized and
    every pair of formats is routed through XYWH, so both give the same values. Nothing is copied when the formats
    agree, and no conversion synchronizes with the host.
    """

    @classmethod
    def convert(cls, boxes: torch.Tensor, source_format: Box2DFormat, target_format: Box2DFormat) -> torch.Tensor:
        """
        Convert boxes from one format to another.

        Parameters
        ----------
        boxes : torch.Tensor
            Floating-point boxes of shape (..., 4) on any device.
        source_format : Box2DFormat
            Format of ``boxes``; aliases are accepted.
        target_format : Box2DFormat
            Format to return; aliases are accepted.

        Returns
        -------
        torch.Tensor
            ``boxes`` itself when the canonical formats agree, else converted boxes of the same shape, dtype and
            device.

        Raises
        ------
        ValueError
            If ``boxes`` does not end in a dimension of 4 or is not floating-point.
        """
        if boxes.ndim == 0 or boxes.shape[-1] != 4:
            raise ValueError(f"boxes must have shape (..., 4). got {tuple(boxes.shape)}")
        if not boxes.is_floating_point():
            raise ValueError(f"boxes must be floating-point. got {boxes.dtype}")
        source: Box2DFormat = source_format.standardize_format()
        target: Box2DFormat = target_format.standardize_format()
        if source is target:
            return boxes
        return cls._from_xywh(cls._to_xywh(boxes, source), target)

    @staticmethod
    def _to_xywh(boxes: torch.Tensor, source: Box2DFormat) -> torch.Tensor:
        first, second, third, fourth = boxes.unbind(-1)
        match source:
            case Box2DFormat.XYWH:
                return boxes
            case Box2DFormat.XYXY:
                return torch.stack([first, second, third - first, fourth - second], dim=-1)
            case Box2DFormat.UVWH:
                return torch.stack([first - third / 2, second - fourth / 2, third, fourth], dim=-1)
            case Box2DFormat.UVAH:
                width: torch.Tensor = third * fourth
                return torch.stack([first - width / 2, second - fourth / 2, width, fourth], dim=-1)
            case Box2DFormat.UVSR:
                area_width: torch.Tensor = torch.sqrt(third * fourth)
                area_height: torch.Tensor = torch.sqrt(third / fourth)
                return torch.stack([first - area_width / 2, second - area_height / 2, area_width, area_height], dim=-1)
            case _:
                raise ValueError(f"{source} is not a canonical format.")

    @staticmethod
    def _from_xywh(boxes: torch.Tensor, target: Box2DFormat) -> torch.Tensor:
        x, y, width, height = boxes.unbind(-1)
        match target:
            case Box2DFormat.XYWH:
                return boxes
            case Box2DFormat.XYXY:
                return torch.stack([x, y, x + width, y + height], dim=-1)
            case Box2DFormat.UVWH:
                return torch.stack([x + width / 2, y + height / 2, width, height], dim=-1)
            case Box2DFormat.UVAH:
                return torch.stack([x + width / 2, y + height / 2, width / height, height], dim=-1)
            case Box2DFormat.UVSR:
                return torch.stack([x + width / 2, y + height / 2, width * height, width / height], dim=-1)
            case _:
                raise ValueError(f"{target} is not a canonical format.")
