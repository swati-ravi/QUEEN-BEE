#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Polarization prior functions for QUEEN-BEE.

Defines agnostic and informative EVPA priors for Bayesian polarization
inference while preserving a uniform circular prior in Stokes (q, u)
space in the agnostic case.
"""

import numpy as np
from bilby.core.prior import PriorDict, Uniform, TruncatedGaussian


def stokes_from_polar(p2, psi_deg):
    """
    Convert polarization degree and EVPA into normalized Stokes
    parameters q and u.

    Parameters
    ----------
    p2 : float or array_like
        Squared polarization degree, p^2, ranging from 0 to 1.
    psi_deg : float or array_like
        Electric vector position angle (EVPA) in degrees.

    Returns
    -------
    q : float or ndarray
        Normalized Stokes parameter Q/I.
    u : float or ndarray
        Normalized Stokes parameter U/I.

    Notes
    -----
    The normalized Stokes parameters are defined as:

        q = p * cos(2 * psi)
        u = p * sin(2 * psi)

    where p = sqrt(p2). The factor of two accounts for the intrinsic
    180-degree periodicity of linear polarization.

    Sampling uniformly in p^2 rather than p preserves the radial
    distribution associated with a uniform prior over the unit disk
    in Stokes (q, u) space.
    """
    p = np.sqrt(p2)
    psi = np.deg2rad(psi_deg)

    q = p * np.cos(2 * psi)
    u = p * np.sin(2 * psi)

    return q, u


def polarization_priors(psi0_deg=None, sigma_deg=None, rotrate_max=None):
    """
    Construct normalized polarization priors for Bayesian inference
    with optional external constraints on the EVPA.

    Parameters
    ----------
    psi0_deg : float, optional
        Central EVPA of the informative angular prior, in degrees.
        If None, a uniform agnostic EVPA prior is adopted.
    sigma_deg : float, optional
        Standard deviation of the underlying Gaussian EVPA prior,
        in degrees. Required when psi0_deg is specified.
    rotrate_max : float, optional
        Maximum absolute EVPA rotation rate in degrees per day.
        If specified, a symmetric uniform rotation-rate prior is
        included. If None, no rotation-rate parameter is introduced.

    Returns
    -------
    priors : bilby.core.prior.PriorDict
        Dictionary containing the normalized sampling priors for
        squared polarization degree (p2), EVPA (psi_deg), and,
        optionally, EVPA rotation rate (rotrate).

    Raises
    ------
    ValueError
        If an EVPA width is specified without a central EVPA,
        if an informative EVPA prior has no positive width, or
        if the maximum absolute rotation rate is nonpositive.

    Notes
    -----
    - The squared polarization degree is sampled uniformly between
      0 and 1, corresponding to a marginal PD prior of:

          pi(p) = 2 * p

      This preserves the original radial prior of QUEEN-BEE.

    - For the agnostic model, the EVPA is sampled uniformly between
      -90 and +90 degrees with periodic boundaries. Together with
      the uniform p^2 prior, this produces a uniform circular prior
      in Stokes (q, u) space.

    - For the informative model, the EVPA is sampled from a Gaussian
      distribution centered on psi0_deg and truncated over one
      180-degree axial period. The central EVPA is mapped onto
      the interval [-90, 90) degrees.

    - External geometric information is incorporated directly into
      the sampling prior rather than as an additional likelihood
      term. Bilby handles the prior normalization internally.

    - For rotating EVPA models, the angular prior constrains the
      EVPA at the reference epoch, not throughout the observation.
    """
    priors = PriorDict()
    priors["p2"] = Uniform(0, 1, name="p2")

    # Agnostic EVPA prior
    if psi0_deg is None:
        if sigma_deg is not None:
            raise ValueError("An EVPA center must be specified.")

        priors["psi_deg"] = Uniform(
            -90, 90, name="psi_deg", boundary="periodic"
        )

    # Informative axial EVPA prior
    else:
        if sigma_deg is None or sigma_deg <= 0:
            raise ValueError("EVPA prior width must be positive.")

        psi0 = (psi0_deg + 90) % 180 - 90

        priors["psi_deg"] = TruncatedGaussian(
            mu=psi0,
            sigma=sigma_deg,
            minimum=psi0 - 90,
            maximum=psi0 + 90,
            name="psi_deg"
        )

    # Optional rotation-rate prior in deg/day
    if rotrate_max is not None:
        if rotrate_max <= 0:
            raise ValueError("Rotation-rate limit must be positive.")

        priors["rotrate"] = Uniform(
            -rotrate_max, rotrate_max, name="rotrate"
        )

    return priors

def pd_energy_priors(psi0_deg=None, sigma_deg=None):
    """
    Construct normalized priors for energy-dependent PD.

    The reference polarization follows the same prior as the
    constant-polarization model. A dimensionless slope parameter
    is sampled uniformly within its physically allowed range.
    """
    priors = polarization_priors(psi0_deg, sigma_deg)

    priors["p_rate_fraction"] = Uniform(
        -1, 1, name="p_rate_fraction"
    )

    return priors


def pd_energy_slope(p2, p_rate_fraction, energy_half_range, p_rate_max=0.5):
    """
    Convert the dimensionless PD slope parameter into a physical
    polarization degree slope.

    Parameters
    ----------
    p2 : float or array_like
        Squared polarization degree at the reference energy.
    p_rate_fraction : float or array_like
        Dimensionless slope parameter between -1 and 1.
    energy_half_range : float
        Half-width of the energy band in keV.
    p_rate_max : float, optional
        Maximum absolute polarization degree slope per keV.

    Returns
    -------
    float or ndarray
        Physical PD slope in polarization fraction per keV.
    """
    if energy_half_range <= 0 or p_rate_max <= 0:
        raise ValueError("Energy range and slope limit must be positive.")

    p0 = np.sqrt(p2)

    physical_limit = np.minimum(p0, 1 - p0) / energy_half_range

    slope_limit = np.minimum(physical_limit, p_rate_max)

    return p_rate_fraction * slope_limit

def pd_time_priors(psi0_deg=None, sigma_deg=None):
    """
    Construct normalized polarization priors for linear
    time-dependent polarization degree.

    Parameters
    ----------
    psi0_deg : float, optional
        Central EVPA of the informative prior in degrees.
    sigma_deg : float, optional
        Width of the informative EVPA prior in degrees.

    Returns
    -------
    PriorDict
        Priors for p2, psi_deg, and p_rate_fraction.
    """
    return pd_energy_priors(psi0_deg, sigma_deg)


def pd_time_slope(p2, p_rate_fraction, time_half_range,
                  p_rate_max=0.5):
    """
    Convert the dimensionless PD slope parameter into a
    physical polarization degree slope.

    Parameters
    ----------
    p2 : float or array_like
        Squared polarization degree at the reference time.
    p_rate_fraction : float or array_like
        Dimensionless slope parameter between -1 and 1.
    time_half_range : float
        Half-width of the observation time interval in days.
    p_rate_max : float, optional
        Maximum absolute PD slope in polarization fraction per day.

    Returns
    -------
    float or array_like
        Physically allowed PD slope in polarization fraction per day.
    """
    return pd_energy_slope(
        p2, p_rate_fraction, time_half_range, p_rate_max
    )
