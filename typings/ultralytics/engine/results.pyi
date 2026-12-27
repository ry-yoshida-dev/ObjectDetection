import torch

class Boxes:
    @property
    def xyxy(self) -> torch.Tensor: ...
    @property
    def conf(self) -> torch.Tensor: ...
    @property
    def cls(self) -> torch.Tensor: ...
    def __len__(self) -> int: ...

class Results:
    # None for the tasks without boxes, whose models this package refuses.
    boxes: Boxes
