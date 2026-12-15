"""Studio recording kit for MultiVoice pilot voices."""

from multivoice_recorder.qc import CheckResult, QCReport, QCThresholds, analyze
from multivoice_recorder.session import SessionManifest, take_name

__version__ = "0.0.1"

__all__ = [
    "CheckResult",
    "QCReport",
    "QCThresholds",
    "SessionManifest",
    "__version__",
    "analyze",
    "take_name",
]
