"""
Template Matching Baseline

This provides a simpler classical computer vision approach as a baseline
comparison to our CNN model.
"""

from __future__ import annotations

import cv2
import numpy as np
import os
from typing import Tuple

import config


_METHOD_LOOKUP = {
    name: getattr(cv2, name)
    for name in dir(cv2)
    if name.startswith("TM_")
}


class TemplateMatcher:
    """
    Simple template matching helper
    
    This compares a face image against two reference templates
    (one with mask, one without) to make a prediction.
    """

    def __init__(
        self,
        with_mask_template: str | None = None,
        without_mask_template: str | None = None,
        method: str | int = None,
    ):
        self.with_mask_template_path = with_mask_template or config.WITH_MASK_TEMPLATE
        self.without_mask_template_path = without_mask_template or config.WITHOUT_MASK_TEMPLATE

        if method is None:
            method = config.TEMPLATE_METHOD

        if isinstance(method, str):
            if method in _METHOD_LOOKUP:
                method = _METHOD_LOOKUP[method]
            else:
                raise ValueError(f"Invalid template matching method: {method}")

        self.method = method

        self.with_mask_template = self._load_template(self.with_mask_template_path)
        self.without_mask_template = self._load_template(self.without_mask_template_path)

    @staticmethod
    def _load_template(path: str) -> np.ndarray:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Template image not found at '{path}'. "
                "Please provide reference templates in the templates/ directory."
            )

        template = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if template is None:
            raise ValueError(f"Failed to read template image: {path}")

        return template

    def _compute_score(self, roi_bgr: np.ndarray, template: np.ndarray) -> float:
        # Resize the face to match template size for fair comparison
        roi_resized = cv2.resize(roi_bgr, (template.shape[1], template.shape[0]))
        roi_gray = cv2.cvtColor(roi_resized, cv2.COLOR_BGR2GRAY)

        result = cv2.matchTemplate(roi_gray, template, self.method)
        return float(result.max())

    def compare(self, roi_bgr: np.ndarray) -> Tuple[int, float, float]:
        """
        Compare a face image against both templates
        
        Returns:
            (predicted_class, with_mask_score, without_mask_score)
            where predicted_class: 0 = with mask, 1 = without mask
        """
        with_mask_score = self._compute_score(roi_bgr, self.with_mask_template)
        without_mask_score = self._compute_score(roi_bgr, self.without_mask_template)

        # Whichever template matches better, that's our prediction
        predicted_class = 0 if with_mask_score >= without_mask_score else 1
        return predicted_class, with_mask_score, without_mask_score

