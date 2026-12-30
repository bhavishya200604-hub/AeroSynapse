"""AeroSynapse Lite: three small solvers, each checked against an exact or published answer.

This is a sample written for reading. The solvers of AeroSynapse itself are not in it.
"""

from . import heat, nozzle, panel

__all__ = ["heat", "nozzle", "panel"]
__version__ = "0.1.0"
