from enum import StrEnum

import torch


class DetrClassScoring(StrEnum):
    """
    How the classifier of a DETR family turns the logits of a query into class confidences, and how queries are ranked.

    Attributes
    ----------
    SIGMOID : str
        One independent sigmoid per class, trained with a focal loss; every (query, class) pair is ranked, so one
        query may yield boxes of several classes, as in the reference post-processing of these models.
    SOFTMAX_WITH_NO_OBJECT : str
        One softmax over the classes and a trailing no-object class (DETR, YOLOS); each query yields its most
        confident class.
    """

    SIGMOID = "sigmoid"
    SOFTMAX_WITH_NO_OBJECT = "softmax_with_no_object"

    def extra_column_count(self) -> int:
        """
        Logit columns beyond those ``id2label`` names.

        Returns
        -------
        int
            1 for the no-object column of ``SOFTMAX_WITH_NO_OBJECT``, else 0.
        """
        match self:
            case DetrClassScoring.SIGMOID:
                return 0
            case DetrClassScoring.SOFTMAX_WITH_NO_OBJECT:
                return 1

    def confidences(self, logits: torch.Tensor) -> torch.Tensor:
        """
        Class confidences of every query.

        Parameters
        ----------
        logits : torch.Tensor
            Classifier logits, shape (B, Q, K + ``extra_column_count()``).

        Returns
        -------
        torch.Tensor
            Float32 confidences in ``[0, 1]`` of the ``K`` named columns, shape (B, Q, K).
        """
        values: torch.Tensor = logits.float()
        match self:
            case DetrClassScoring.SIGMOID:
                return values.sigmoid()
            case DetrClassScoring.SOFTMAX_WITH_NO_OBJECT:
                return values.softmax(dim=-1)[..., :-1]

    def rank(self, confidences: torch.Tensor, count: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Take the most confident detections of every image.

        Parameters
        ----------
        confidences : torch.Tensor
            Confidences of the candidate classes, shape (B, Q, M) with ``M > 0``.
        count : int
            Most detections per image; fewer when there are fewer candidates.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]
            Confidences, query indices and candidate-class positions of the detections, each of shape (B, N), ordered
            by descending confidence.
        """
        query_count: int = confidences.shape[1]
        candidate_count: int = confidences.shape[2]
        match self:
            case DetrClassScoring.SIGMOID:
                top_confidences, flat_indices = confidences.flatten(1).topk(min(count, query_count * candidate_count))
                return top_confidences, flat_indices // candidate_count, flat_indices % candidate_count
            case DetrClassScoring.SOFTMAX_WITH_NO_OBJECT:
                best_confidences, best_positions = confidences.max(dim=-1)
                top_confidences, query_indices = best_confidences.topk(min(count, query_count))
                return top_confidences, query_indices, best_positions.gather(1, query_indices)
