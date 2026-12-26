"""Better prompts for multi-step agents on local models, with version control for every prompt."""

from .versions import Version, Versions, load

__version__ = "0.0.1"
__all__ = ["Version", "Versions", "load"]
