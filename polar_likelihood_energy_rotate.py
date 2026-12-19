#!/usr/bin/env python
# -*- coding: utf-8 -*-

import numpy as np
from frame_rotate import frame_rotate
from polar_likelihood_bg import polar_likelihood_bg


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

def polar_likelihood_energy_rotate