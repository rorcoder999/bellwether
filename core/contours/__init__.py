"""Nozzle contour families.

conical  -- closed form, the baseline everything is quoted against
rao      -- closed form given theta_n and theta_e; the chart that supplies them
            is stubbed pending digitisation (rule 3)
ideal    -- not implemented; see the module docstring for the two blockers
base     -- the Contour type every family returns and every exporter consumes
"""

from core.contours.base import Contour

__all__ = ["Contour"]
