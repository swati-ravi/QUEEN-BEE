#!/usr/bin/env python
# -*- coding: utf-8 -*-

import numpy as np
from polar_likelihood_bg import polar_likelihood_bg


def polar_likelihood_pd_energy(param, ci, si, mu, energy,
                               eref, area_ratio, count_bg):
    """
    Calculate the likelihood statistic for a linearly varying
    polarization degree with energy.

    Parameters
    ----------
    param : array_like
        Reference Stokes parameters q and u, and polarization
        degree slope per keV.
    ci, si : array_like
        Event-level cosine and sine Stokes terms.
    mu : array_like
        Event-level modulation factors.
    energy : array_like
        Event energies in keV.
    eref : float
        Reference energy in keV.
    area_ratio : float
        Ratio of source to background extraction areas.
    count_bg : int
        Number of background counts.

    Returns
    -------
    float
        Likelihood statistic S = -2 ln(L), or np.inf for
        unphysical polarization parameters.

    Notes
    -----
    The EVPA is constant, while the polarization degree varies as

        p(E) = p_ref + p_rate_e * (E - eref).

    The slope is expressed as a polarization fraction per keV.
    A slope of 0.01 corresponds to 1 percentage point per keV.

    The constant-polarization model is recovered when the
    polarization degree slope is zero.
    """
    q, u, p_rate_e = param

    if not np.all(np.isfinite([q, u, p_rate_e])):
        return np.inf

    p0 = np.hypot(q, u)

    if p0 > 1.0:
        return np.inf

    # Energy-dependent polarization degree
    p_energy = p0 + p_rate_e * (energy - eref)

    # Reject unphysical polarization degrees
    if np.any(~np.isfinite(p_energy)):
        return np.inf

    if np.any(p_energy < 0) or np.any(p_energy > 1):
        return np.inf

    # The polarization direction is undefined at zero PD
    if p0 == 0:
        if np.any(p_energy != 0):
            return np.inf

        return polar_likelihood_bg(
            q, u, ci, si, mu, area_ratio, count_bg
        )

    # Scale the event modulation terms to reproduce q(E), u(E)
    scale = p_energy / p0
    mu_scaled = mu * scale

    return polar_likelihood_bg(
        q, u, ci, si, mu_scaled, area_ratio, count_bg
    )

def polar_likelihood_pd_energy_safe(param, ci, si, mu, energy,
                                    eref, area_ratio, count_bg):
    """
    Calculate the likelihood statistic for energy-dependent PD
    with additional numerical stability checks.

    Parameters
    ----------
    Same as polar_likelihood_pd_energy.

    Returns
    -------
    float
        Likelihood statistic S = -2 ln(L), or np.inf for
        invalid parameters or numerical solutions.
    """
    from polar_likelihood_energy_rotate import (
        polar_likelihood_energy_rotate_safe
    )

    q, u, p_rate_e = param

    if not np.all(np.isfinite([q, u, p_rate_e, eref])):
        return np.inf

    p0 = np.hypot(q, u)

    if p0 >= 1.0:
        return np.inf

    try:
        with np.errstate(divide="raise", invalid="raise",
                         over="raise"):

            p_energy = p0 + p_rate_e * (energy - eref)

            if np.any(~np.isfinite(p_energy)):
                return np.inf

            if np.any(p_energy < 0) or np.any(p_energy > 1):
                return np.inf

            if p0 == 0:
                if np.any(p_energy != 0):
                    return np.inf

                mu_scaled = mu
            else:
                mu_scaled = mu * (p_energy / p0)

            return polar_likelihood_energy_rotate_safe(
                [q, u, 0.0], ci, si, mu_scaled, energy,
                eref, area_ratio, count_bg
            )

    except (FloatingPointError, ValueError, OverflowError):
        return np.inf
