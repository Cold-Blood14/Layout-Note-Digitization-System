"""
pipeline.ade
Automatic Document Element (ADE) detection package.

Public entry point is the ADEAgent class, which orchestrates multiple
detection strategies and returns a validated layout for downstream OCR.
"""

from pipeline.ade.agent import ADEAgent, ADEResult
from pipeline.ade.profiler import DocumentProfile

__all__ = ["ADEAgent", "ADEResult", "DocumentProfile"]
