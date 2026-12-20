#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Source-count likelihood equations for IXPE polarization analysis.
"""

import numpy as np
from scipy.optimize import brentq


def likelihood_bg_weights(n0, q, u, ci, si, mu, area_ratio, count_bg):
    """
    Evaluate the derivative of the log-likelihood with respect
    to the expected source counts, assuming unpolarized background.

    Parameters
    ----------
    n0 : float or array_like
        Expected number of source counts.
    q, u : float
        Normalized source Stokes parameters.
    ci, si : array_like
        Cosine and sine terms of twice the photon azimuthal angles.
    mu : float or array_like
        Instrument modulation factors.
    area_ratio : float
        Ratio of source to background extraction areas.
    count_bg : int or float
        Number of background counts.

    Returns
    -------
    array_like
        Derivative of the log-likelihood with respect to n0.
        A zero corresponds to a stationary point of the likelihood.
    """
    mu = np.asarray(mu).reshape(-1, 1)
    ci = np.asarray(ci).reshape(-1, 1)
    si = np.asarray(si).reshape(-1, 1)

    g = 1.0 + q*mu*ci + u*mu*si
    background = area_ratio * count_bg

    return np.sum(g / (n0*g + background), axis=0) - 1.0


def likelihood_polarbg_weights(n0, q, u, qb, ub, ci, si, mu,
                               area_ratio, count_bg):
    """
    Evaluate the derivative of the log-likelihood with respect
    to the expected source counts, including polarized background.

    Parameters
    ----------
    n0 : float or array_like
        Expected number of source counts.
    q, u : float
        Normalized source Stokes parameters.
    qb, ub : float
        Normalized background Stokes parameters.
    ci, si : array_like
        Cosine and sine terms of twice the photon azimuthal angles.
    mu : float or array_like
        Instrument modulation factors.
    area_ratio : float
        Ratio of source to background extraction areas.
    count_bg : int or float
        Number of background counts.

    Returns
    -------
    array_like
        Derivative of the log-likelihood with respect to n0.
        A zero corresponds to a stationary point of the likelihood.
    """
    mu = np.asarray(mu).reshape(-1, 1)
    ci = np.asarray(ci).reshape(-1, 1)
    si = np.asarray(si).reshape(-1, 1)

    g = 1.0 + q*mu*ci + u*mu*si
    h = 1.0 + qb*mu*ci + ub*mu*si

    background = area_ratio * count_bg * h

    return np.sum(g / (n0*g + background), axis=0) - 1.0

def solve_source_counts(g, background):
    """
    Determine the nonnegative source-count normalization that
    maximizes the polarization log-likelihood.

    Parameters
    ----------
    g : array_like
        Source polarization modulation term for each event.
    background : float or array_like
        Expected background contribution to each event.

    Returns
    -------
    float
        Maximum-likelihood estimate of the expected source counts.

    Raises
    ------
    ValueError
        If the modulation or background terms are invalid.

    Notes
    -----
    The derivative of the log-likelihood is monotonically decreasing.
    Brent's method is used to locate its root within physical bounds.
    The boundary solution n0 = 0 is permitted.
    """
    g = np.asarray(g)
    background = np.asarray(background)

    if g.ndim != 1:
        raise ValueError("g must be a one-dimensional event array.")

    if np.iscomplexobj(g) or np.iscomplexobj(background):
        raise ValueError("Modulation and background must be real.")

    g = g.astype(float, copy=False)
    background = np.broadcast_to(
        background.astype(float, copy=False), g.shape
    )

    if (
        np.any(~np.isfinite(g))
        or np.any(~np.isfinite(background))
        or np.any(g < 0)
        or np.any(background < 0)
    ):
        raise ValueError("Invalid modulation or background terms.")

    if np.any((g == 0) & (background == 0)):
        raise ValueError("An event has identically zero intensity.")

    N = len(g)

    if N == 0:
        return 0.0

    # Analytical solution for zero background
    if np.all(background == 0):
        return float(N)

    def score(n0):
        return float(
            np.sum(g / (n0*g + background)) - 1.0
        )

    # Physical bounds on the source-count normalization
    lower = float(np.count_nonzero(background == 0))
    upper = float(N)

    if score(lower) <= 0:
        return lower

    if score(upper) >= 0:
        return upper

    return brentq(
        score, lower, upper,
        xtol=1e-8,
        rtol=1e-12
    )
