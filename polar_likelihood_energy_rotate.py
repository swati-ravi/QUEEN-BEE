#!/usr/bin/env python
# -*- coding: utf-8 -*-

import numpy as np
from frame_rotate import frame_rotate
from polar_likelihood_bg import polar_likelihood_bg
from polar_likelihood_rotate import polar_likelihood_rotate_safe


def polar_likelihood_energy_rotate(param, ci, si, mu, energy, eref, area_ratio, count_bg):
    """
    Calculate the likelihood statistic for a linearly varying
    polarization angle with energy.

    Parameters
    ----------
    param : array_like
        Reference Stokes parameters q and u, and EVPA rotation
        rate in degrees per keV.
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
        Likelihood statistic S = -2 ln(L), up to additive
        model-independent constants.

    Notes
    -----
    The polarization degree is constant, while the EVPA varies as

        psi(E) = psi_ref + rotrate_e * (E - eref).

    The constant-polarization likelihood is recovered exactly
    when the rotation rate is zero.
    """
    q, u, rotrate_e = param

    theta = np.deg2rad(2.0 * rotrate_e * (energy - eref))

    ci_rot, si_rot = frame_rotate(ci, si, theta)

    return polar_likelihood_bg(
        q, u, ci_rot, si_rot, mu, area_ratio, count_bg
    )

def polar_likelihood_energy_rotate_safe(param, ci, si, mu, energy, eref, area_ratio, count_bg):
    """
    Safeguarded likelihood for linear EVPA evolution with energy.

    Parameters
    ----------
    param : array_like
        Parameters [q, u, rotrate_e], with rotrate_e in degrees
        per keV.
    ci, si, mu : array_like
        Photon azimuthal terms and modulation factors.
    energy : array_like
        Photon energies in keV.
    eref : float
        Reference energy in keV.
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
    return polar_likelihood_rotate_safe(
        param, ci, si, mu, energy, eref,
        area_ratio, count_bg
    )
