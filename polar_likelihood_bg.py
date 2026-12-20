#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Event-level polarization likelihoods with background correction.
"""

import numpy as np
from likelihood_bg_weights import solve_source_counts


def _profile_statistic(g, background):
    """
    Calculate the profile likelihood statistic S = -2 ln L
    after maximizing over the expected source counts.

    Parameters
    ----------
    g : array_like
        Source polarization modulation terms.
    background : float or array_like
        Expected background contribution.

    Returns
    -------
    float
        Profile likelihood statistic, or infinity for invalid
        likelihood evaluations.
    """
    try:
        n0 = solve_source_counts(g, background)

        intensity = n0*g + background

        if np.any(~np.isfinite(intensity)) or np.any(intensity <= 0):
            return np.inf

        statistic = -2.0*np.sum(np.log(intensity)) + 2.0*n0

        return float(statistic) if np.isfinite(statistic) else np.inf

    except (ValueError, RuntimeError, FloatingPointError, OverflowError):
        return np.inf


def polar_likelihood_bg(q, u, ci, si, mu, area_ratio, count_bg):
    """
    Calculate the polarization likelihood statistic assuming
    unpolarized background.

    Parameters
    ----------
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
    float
        Profile likelihood statistic S = -2 ln L.
    """
    ci, si, mu = map(np.asarray, (ci, si, mu))

    g = 1.0 + mu*(q*ci + u*si)
    background = area_ratio * count_bg

    return _profile_statistic(g, background)


def polar_likelihood_polarbg(q, u, qb, ub, ci, si, cj, sj,
                             mu, mu_bg, area_ratio, count_bg):
    """
    Calculate the polarization likelihood statistic including
    explicit modeling of polarized background.

    Parameters
    ----------
    q, u : float
        Normalized source Stokes parameters.
    qb, ub : float
        Normalized background Stokes parameters.
    ci, si : array_like
        Source-region photon azimuthal terms.
    cj, sj : array_like
        Background-region photon azimuthal terms.
    mu : float or array_like
        Source-region instrument modulation factors.
    mu_bg : float or array_like
        Background-region instrument modulation factors.
    area_ratio : float
        Ratio of source to background extraction areas.
    count_bg : int or float
        Number of background counts.

    Returns
    -------
    float
        Profile likelihood statistic S = -2 ln L.
    """
    ci, si, cj, sj, mu, mu_bg = map(
        np.asarray, (ci, si, cj, sj, mu, mu_bg)
    )

    g = 1.0 + mu*(q*ci + u*si)
    h = 1.0 + mu*(qb*ci + ub*si)
    h_bg = 1.0 + mu_bg*(qb*cj + ub*sj)

    if (
        np.iscomplexobj(h_bg)
        or np.any(~np.isfinite(h_bg))
        or np.any(h_bg <= 0)
    ):
        return np.inf

    background = area_ratio * count_bg * h

    statistic = _profile_statistic(g, background)
    statistic -= 2.0*np.sum(np.log(h_bg))

    return float(statistic) if np.isfinite(statistic) else np.inf

def polar_likelihood_bg_safe(q, u, ci, si, mu, area_ratio, count_bg):
    """
    Safeguarded constant-polarization likelihood.

    Validates parameter values and event arrays before evaluating
    the same profile likelihood used by the regular model.

    Returns
    -------
    float
        Profile likelihood statistic S = -2 ln L, or infinity
        for invalid evaluations.
    """
    try:
        params = np.asarray([q, u, area_ratio, count_bg])

        if (
            params.shape != (4,)
            or np.iscomplexobj(params)
            or not np.all(np.isfinite(params))
        ):
            return np.inf

        if np.hypot(q, u) > 1 or area_ratio < 0 or count_bg < 0:
            return np.inf

        ci, si, mu = map(np.asarray, (ci, si, mu))

        if (
            ci.ndim != 1
            or si.shape != ci.shape
            or (mu.ndim != 0 and mu.shape != ci.shape)
        ):
            return np.inf

        for arr in (ci, si, mu):
            if np.iscomplexobj(arr) or not np.all(np.isfinite(arr)):
                return np.inf

        with np.errstate(divide="raise", invalid="raise", over="raise"):
            return polar_likelihood_bg(
                q, u, ci, si, mu, area_ratio, count_bg
            )

    except (TypeError, ValueError, FloatingPointError, OverflowError):
        return np.inf
