"""CogNav: Self-Adaptive Cognitive Navigation.

A localized framework for behavior-evolving, explainable and context-aware
route intelligence. Module numbering follows the specification figures:
105 core, 200 fusion, 204 cognitive context, 206 confidence, 300 drift
learning, 307 local user model, 400 explainability.
"""
from .config import Config
from .context import TripContext
from .core import CognitiveNavigator, Recommendation
from .map_data import CandidateRouteGenerator, build_city
from .telemetry import EventType, TelemetryEvent, TelemetryStatus
from .user_model import LocalUserModel, UserProfile

__all__ = ["Config", "TripContext", "CognitiveNavigator", "Recommendation", "CandidateRouteGenerator",
           "build_city", "EventType", "TelemetryEvent", "TelemetryStatus", "LocalUserModel", "UserProfile"]
__version__ = "1.0.0"
