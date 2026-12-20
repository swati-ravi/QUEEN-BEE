#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Likelihood functions for linearly time-dependent polarization
degree with constant EVPA.
"""

from polar_likelihood_pd_energy import (
    polar_likelihood_pd_energy,
    polar_likelihood_pd_energy_safe
)


def polar_likelihood_pd_time(param, ci, si, mu, t, tref,
                              area_ratio, count_bg):
    """
    Calculate the polarization likelihood statistic for
    linear polarization degree evolution with time.

    Parameters
    ----------
    param : array_like
        Parameters [q, u, p_rate_t], where q and u are defined
        at tref and p_rate_t is the polarization fraction
        slope per second.
    ci, si : array_like
        Photon azimuthal terms.
    mu : float or array_like
        Instrument modulation factors.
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
        Profile likelihood statistic S = -2 ln L.

    Notes
    -----
    Linear PD evolution has the same mathematical form for
    time and energy. The existing energy-dependent PD likelihood
    is therefore reused with time as the independent variable.
    """
    return polar_likelihood_pd_energy(
        param, ci, si, mu, t, tref,
        area_ratio, count_bg
    )


def polar_likelihood_pd_time_safe(param, ci, si, mu, t, tref,
                                   area_ratio, count_bg):
    """
    Safeguarded likelihood for linear polarization degree
    evolution with time.

    Parameters
    ----------
    param : array_like
        Parameters [q, u, p_rate_t], with p_rate_t expressed
        as polarization fraction per second.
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
    return polar_likelihood_pd_energy_safe(
        param, ci, si, mu, t, tref,
        area_ratio, count_bg
    )
