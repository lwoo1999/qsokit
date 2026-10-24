"""Spectra aligned to SourceId, never to a filtered integer index."""

from qsokit.spectra.composite import WW, composite_from_indices
from qsokit.spectra.lines import process_mcmc_chain
from qsokit.spectra.specm import SpecmBundle

__all__ = ["SpecmBundle", "process_mcmc_chain", "WW", "composite_from_indices"]
