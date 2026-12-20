#!/usr/bin/env python
# -*- coding: utf-8 -*-
from __future__ import division, print_function
import numpy as np
from frame_rotate import frame_rotate
from likelihood_bg_weights import likelihood_bg_weights, likelihood_polarbg_weights
import utils_2
from polar_likelihood_bg import polar_likelihood_bg, _profile_statistic, polar_likelihood_bg_safe

def polar_likelihood_rotate(param, ci, si, mu, t, tref, area_ratio, count_bg):
    """
    Calculate the polarization likelihood statistic for
    linear EVPA evolution with time.

    Parameters
    ----------
    param : array_like
        Source parameters [q, u, rotrate], where q and u are
        defined at tref and rotrate is in degrees per second.
    ci, si : array_like
        Source-region photon azimuthal terms.
    mu : float or array_like
        Instrument modulation factors.
    t : array_like
        Photon arrival times in seconds.
    tref : float
        Reference time in seconds.
    area_ratio : float
        Ratio of source to background extraction areas.
    count_bg : int or float
        Number of background counts.

    Returns
    -------
    float
        Profile likelihood statistic S = -2 ln L.
    """
    q, u, rotrate = param

    theta = np.deg2rad(2.0*rotrate*(np.asarray(t)-tref))

    ci_rot, si_rot = frame_rotate(ci, si, theta)

    return polar_likelihood_bg(
        q, u, ci_rot, si_rot, mu, area_ratio, count_bg
    )


def polar_likelihood_rotate_polarbg(param, ci, si, cj, sj, mu, mu_bg, t, tref, area_ratio, count_bg):
    """
    Calculate the likelihood statistic for a rotating source
    with stationary polarized background.

    Parameters
    ----------
    param : array_like
        Parameters [q, u, qb, ub, rotrate], where rotrate
        is in degrees per second.
    ci, si : array_like
        Source-region photon azimuthal terms.
    cj, sj : array_like
        Background-region photon azimuthal terms.
    mu, mu_bg : float or array_like
        Source-region and background-region modulation factors.
    t : array_like
        Photon arrival times in seconds.
    tref : float
        Reference time in seconds.
    area_ratio : float
        Ratio of source to background extraction areas.
    count_bg : int or float
        Number of background counts.

    Returns
    -------
    float
        Profile likelihood statistic S = -2 ln L.
    """
    q, u, qb, ub, rotrate = param

    ci, si, cj, sj, mu, mu_bg = map(
        np.asarray, (ci, si, cj, sj, mu, mu_bg)
    )

    theta = np.deg2rad(2.0*rotrate*(np.asarray(t)-tref))

    ci_rot, si_rot = frame_rotate(ci, si, theta)

    g = 1.0 + mu*(q*ci_rot + u*si_rot)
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

def polar_likelihood_rotate_safe(param, ci, si, mu, t, tref,
                                 area_ratio, count_bg):
    """
    Safeguarded likelihood for linear EVPA evolution.

    Parameters
    ----------
    param : array_like
        Parameters [q, u, rotrate], with rotrate in degrees
        per second.
    ci, si, mu : array_like
        Photon azimuthal terms and modulation factors.
    t : array_like
        Photon arrival times in seconds.
    tref : float
        Reference time in seconds.
    area_ratio : float
        Source-to-background extraction area ratio.
    count_bg : int or float
        Number of background counts.

    Returns
    -------
    float
        Profile likelihood statistic S = -2 ln L, or infinity
        for invalid evaluations.
    """
    try:
        param = np.asarray(param)

        if (
            param.shape != (3,)
            or np.iscomplexobj(param)
            or not np.all(np.isfinite(param))
        ):
            return np.inf

        q, u, rotrate = param

        ci, si, t = map(np.asarray, (ci, si, t))

        if (
            ci.ndim != 1
            or si.shape != ci.shape
            or t.shape != ci.shape
            or np.ndim(tref) != 0
        ):
            return np.inf

        for arr in (ci, si, t, tref):
            if np.iscomplexobj(arr) or not np.all(np.isfinite(arr)):
                return np.inf

        with np.errstate(divide="raise", invalid="raise", over="raise"):

            theta = np.deg2rad(2.0*rotrate*(t-tref))

            ci_rot, si_rot = frame_rotate(ci, si, theta)

            return polar_likelihood_bg_safe(
                q, u, ci_rot, si_rot, mu,
                area_ratio, count_bg
            )

    except (TypeError, ValueError, FloatingPointError, OverflowError):
        return np.inf


