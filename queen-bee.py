#!/usr/bin/env python
# coding: utf-8
from __future__ import division, print_function
import numpy as np  
from scipy.interpolate import interp1d #,LinearNDInterpolator
from polarization_bg_radii import polarization_bg_radii
import bilby
from bilby.core.prior import (
    Prior, PriorDict, ConditionalPriorDict,
    Uniform, ConditionalUniform, Constraint, 
    DeltaFunction, Gaussian
)
from astropy.io import fits
import mpmath
import copy
import dynesty
import corner
import matplotlib.pyplot as plt
from utils_2 import PolarLikelihoodBG, PolarLikelihoodRotate, PolarLikelihood_PolarBG, PolarLikelihoodRotate_PolarBG, PolarLikelihoodPolarCoordinates, PolarLikelihoodEnergyRotate, PolarLikelihoodPDEnergy, PolarLikelihoodPDEnergyCoordinates
import argparse
from polarization_priors import polarization_priors, stokes_from_polar, pd_energy_priors, pd_energy_slope
from pathlib import Path
import json

__version__ = "3.3"  

WELCOME_BANNER = f"""
============================================================
  Welcome to QUEEN-BEE
  Version: {__version__}
  Authors: Swati Ravi, Mason Ng, and Herman Marshall
------------------------------------------------------------
  Copyright (C) 2025, the QUEEN-BEE team.

  License: This is free research software provided as-is for scientific use.
  You are welcome to redistribute it under certain conditions.
  Licensed under the MIT License (see LICENSE file for details).

  Disclaimer: QUEEN-BEE comes with ABSOLUTELY NO WARRANTY.

  Contact: swatir@mit.edu
============================================================
"""

import logging
logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("queen-bee")

modfact = 'ixpe_d1_obssim20240101_mfact_v013.fits'
eventdir = "/Users/swatiravi/Downloads/13p1_test/ixpe03003401_det{0}_evt2_v01_rej_3.fits"
emin = 2.0
emax = 8.0
x_center = 288.37227
y_center = 301.97537
reg = 60
r_innerbg = 150
r_outerbg = 300
source = "13p1_test"
modfact_directory = '/Users/swatiravi/anaconda3/lib/python3.11/site-packages/ixpeobssim/caldb/ixpe/gpd/cpf/modfact/'








mpmath.mp.dps = 50 # decimal digits of precision

def convert_to_radial(parameters):
    '''
    Convert Cartesian Stokes parameters (q, u) into a radial 
    polarization parameterization.

    Parameters
    ----------
    parameters : dict
        Dictionary of parameters containing at least:
        - 'q' : float, normalized Stokes parameter Q/I.
        - 'u' : float, normalized Stokes parameter U/I.

    Returns
    -------
    dict
        Copy of the input dictionary with an additional entry:
        - 'r' : float, radial polarization parameter defined as 
                r = q² + u².

    Notes
    -----
    - This function is typically used for defining conditional priors 
      in `bilby` analyses (see: 
      https://lscsoft.docs.ligo.org/bilby/conditional_priors.html).
    - High-precision arithmetic is enabled by setting 
      `mpmath.mp.dps = 50` for numerical stability in downstream 
      Bayesian inference.
    '''
    p = parameters.copy()
    p['r'] = p['q']**2 + p['u']**2
    return p


def setup(tmin=None,tmax=None):
    '''
    Load and preprocess IXPE event data with optional time filtering

        Parameters
    ----------
    tmin : float, optional
        Minimum time (relative to TSTART) for event selection. 
        If None, no lower time bound is applied.
    tmax : float, optional
        Maximum time (relative to TSTART) for event selection. 
        If None, no upper time bound is applied.

    Returns
    -------
    tuple
        A collection of event- and region-specific quantities:
        - r_max : ndarray
            Maximum source extraction radius (arcsec).
        - r : ndarray
            Radial distances of events from the source center (arcsec).
        - evtq : ndarray
            Event Stokes Q contributions.
        - evtu : ndarray
            Event Stokes U contributions.
        - evtq_bg : ndarray
            Background Stokes Q contributions.
        - evtu_bg : ndarray
            Background Stokes U contributions.
        - wt1 : ndarray
            Event weights.
        - mu2 : ndarray
            Event-by-event modulation factors with corrections applied.
        - mu_bg : ndarray
            Modulation factors for background events.
        - mu1 : ndarray
            Energy-dependent modulation factors (linear interpolation).
        - mu0 : ndarray
            Unweighted modulation factors from calibration model.
        - nbg : int
            Number of background events.
        - nbg_wt : float
            Weighted number of background events.
        - area_ratio : float
            Ratio of source to background extraction areas.
        - times : ndarray
            Event times relative to TSTART (filtered if `tmin`/`tmax` given).

    Notes
    -----
    - Loads IXPE event FITS files defined by `eventdir`.
    - Applies energy cuts (`emin`, `emax`) and quality cuts 
      derived from `bg_flag.pro`.
    - Computes:
        * Event energies and PIs.
        * Source modulation factors (`mu1`, `mu2`, `mu0`).
        * Background region events and weights.
    - Time filtering is applied if both `tmin` and `tmax` are set.
    - Returns variables suitable for downstream polarization and 
      likelihood calculations.
    '''
    ixpe_modfact = modfact_directory
    modf_w = fits.open(ixpe_modfact + modfact)['SPECRESP'].data
    energy_w = 0.5 * (modf_w['ENERG_LO'] + modf_w['ENERG_HI'])
    mu_w = modf_w['SPECRESP']

    modf_uw = fits.open(ixpe_modfact + modfact)['SPECRESP'].data
    energy_uw = 0.5 * (modf_uw['ENERG_LO'] + modf_uw['ENERG_HI'])
    mu_uw = modf_uw['SPECRESP']

    eventfiles = np.array([eventdir.format(i) for i in range(1,4)])

    header = fits.open(eventfiles[0])[1].header
    events = np.concatenate([fits.open(eventfiles[i])[1].data for i in range(len(eventfiles))])

    scale = header['TCDLT7'] if header['TCDLT7'] > 0 else header['TCDLT8']
    t0 = header['TSTART']
    arcsec_per_pix = scale * 3600

    events_pi = events['PI']
    events_energy = 0.04 * events_pi 
    alpha = events['W_MOM']**(4/3)

    ### From bg_flag.pro 
    a1 = 0.35 
    a2 = 0.7 
    nrg0 = 2.0 
    b1 = (1-a1)/(5.5-nrg0)
    b2 = (0.95-a2)/(8.0-nrg0)

    bad1 = (alpha > a1 + b1*(events_energy-nrg0))
    bad2 = (alpha > a2 + b2*(events_energy-nrg0))
    bad = bad1 | bad2 
    good = ~bad 

    conditions = (events_energy >= emin) & (events_energy <= emax) & good & (np.isfinite(events['X'])) & (np.isfinite(events['Y']))
    
    times = events['TIME'][conditions] - t0

    # Apply time filtering if `tmin` and `tmax` are provided
    if tmin is not None and tmax is not None:
        time_mask = (times >= tmin) & (times <= tmax)
        times = times[time_mask]
    else:
        time_mask = np.ones_like(times, dtype=bool)  # Select all times if no filtering

    nevt = len(times)
    x = events['X'][conditions][time_mask]
    y = events['Y'][conditions][time_mask]
    energy = events_energy[conditions][time_mask]
    pi = events_pi[conditions][time_mask]
    evtq = 0.5 * events['Q'][conditions][time_mask]
    evtu = 0.5 * events['U'][conditions][time_mask]
    wt1 = events['W_MOM'][conditions][time_mask]

    alpha = wt1**(4/3)

    aa = -0.28 
    bb = 0.2 
    cc = 0.21 
    dd = 1.0/18.5 
    mu0 = (1.0 / ((-aa - bb * energy)**(-4) + (-cc - dd * energy)**(-4)))**0.25

    mu1 = interp1d(energy_w, mu_w, kind='linear', fill_value='extrapolate')(energy)
    mu2 = 0.05 + 0.80 * alpha

    center_extra = 0.476 + 0.0011 * pi 
    norm_extra = np.zeros(nevt)
    
    low_pi = np.where(pi < 66)
    norm_extra[low_pi] = -0.643 + 0.0124*pi[low_pi]

    mid_pi = np.where((pi>=66)&(pi<150))
    norm_extra[mid_pi] = 0.309 - 0.0021 * pi[mid_pi]

    sigma2_extra = np.ones(nevt)
    low_pi = np.where((pi>=55)&(pi<85))
    sigma2_extra[low_pi] = 0.02

    mid_pi = np.where((pi>=85)&(pi<150))
    sigma2_extra[mid_pi] = 0.03 

    delta_mu = norm_extra * np.exp( -0.5*(np.sqrt(alpha) - center_extra )**2 / sigma2_extra  )
    mu2 += delta_mu

    size = reg/arcsec_per_pix #60'' is the default source region size; can change 

    x0_best, y0_best = np.array([x_center, y_center])  # GX 13+1, Apr 2024

    dx = x - x0_best 
    dy = y - y0_best    
    r = np.sqrt(dx**2 + dy**2) * arcsec_per_pix
    pa = np.degrees(np.arctan2(-dx, dy))

    rmax_bg = r_outerbg #arcsec 
    rmin_bg = r_innerbg #arcsec 
    conditions_bg = (r > rmin_bg) & (r <= rmax_bg) 
    bg = r[conditions_bg]
    area_bg = np.pi * (rmax_bg**2 - rmin_bg**2)
    nbg = len(bg)
    nbg_wt = np.sum(wt1[conditions_bg])
    nbg_wt2 = np.sum(wt1[conditions_bg]**2)

    evtq_bg = 0.5 * events['Q'][conditions][time_mask][conditions_bg]
    evtu_bg = 0.5 * events['U'][conditions][time_mask][conditions_bg]
    mu_bg = mu2[conditions_bg]

    count_bg = nbg 
    count_bg_wt = nbg_wt 

    r_max = np.array([reg]) #arcsec; default source region size
    area_source = np.pi * r_max**2

    return r_max, r, evtq, evtu, evtq_bg, evtu_bg, wt1, mu2, mu_bg, mu1, mu0, nbg, nbg_wt, area_source/area_bg, times, energy

def scout_unpolar(outdir=None):
    """
    Compute the log-evidence for an exactly unpolarized source.

    Parameters
    ----------
    outdir : str, optional
        Output directory for the unpolarized model.

    Returns
    -------
    float
        Log-evidence of the unpolarized model under the existing
        QUEEN-BEE profile-likelihood formulation.

    Notes
    -----
    - The normalized Stokes parameters are fixed at q = u = 0.
    - The source normalization is determined analytically using
      the observed source-region and background-region counts.
    - No nested sampling or Gaussian approximation to zero
      polarization is required.
    - The same likelihood convention is retained as in the
      polarized QUEEN-BEE models.
    - There is no nested-sampling uncertainty in the evidence.
    """
    n_events = len(evtqq)
    background = float(area_ratios[0] * nbg)

    if n_events == 0:
        raise ValueError("No source-region events available.")

    n0 = max(0.0, n_events - background)

    log_evidence = float(
        n_events * np.log(n0 + background) - n0
    )

    if outdir is None:
        outdir = f"{source}_scout_unpolar_v{__version__}"

    Path(outdir).mkdir(parents=True, exist_ok=False)

    results = {
        "q": 0.0,
        "u": 0.0,
        "n0": n0,
        "log_evidence": log_evidence,
        "log_evidence_err": 0.0
    }

    with open(Path(outdir) / "unpolarized_evidence.json", "w") as f:
        json.dump(results, f, indent=4)

    print("Fixed q = 0.0, Fixed u = 0.0")
    print(f"Log-evidence: {log_evidence:.3f}")

    return log_evidence

def scout_const():
    '''
    Perform Bayesian inference of the normalized Stokes parameters 
    (q, u) for a constant polarization model using Bilby.

    This function runs nested sampling with uniform priors on (q, u) 
    constrained to the unit circle, computes credible intervals, 
    and visualizes the posterior distributions.

    Returns
    -------
    None
        Prints median and 90% credible intervals for q and u, and 
        generates a corner plot of the posterior samples.

    Notes
    -----
    - Priors:
        * q ~ Uniform(-1, 1)
        * u ~ Uniform(-1, 1)
        * r = q² + u² constrained to [0, 1]
      with a conversion applied by `convert_to_radial`.
    - Likelihood:
        Uses `PolarLikelihoodBG` with background correction.
    - Sampler:
        Runs Bilby with the `dynesty` nested sampler:
            * nlive = 100 live points
            * Output directory = "{source}_scout_const"
    - Posterior summaries:
        * Prints q and u median values with 90% credible intervals.
        * Generates and displays a corner plot of posterior distributions.
    '''
    # Define prior for parameters q and u on the unit circle
    uniform_circular_prior = PriorDict(dictionary=dict(q=Uniform(-1, 1),u=Uniform(-1, 1),r=Constraint(0, 1)),conversion_function=convert_to_radial)
    likelihood = PolarLikelihoodBG(evtqq,evtuu,mu1,area_ratios[0],nbg)
    result = bilby.run_sampler(likelihood,uniform_circular_prior,sampler="dynesty",nlive=100,outdir=f"{source}_scout_const_v{__version__}",)

    median_q = np.percentile(result.samples[:,0],50)
    lower_q = np.percentile(result.samples[:,0],5)
    upper_q = np.percentile(result.samples[:,0],95)

    median_u = np.percentile(result.samples[:,1],50)
    lower_u = np.percentile(result.samples[:,1],5)
    upper_u = np.percentile(result.samples[:,1],95)

    print('q = {0} +{1} -{2}'.format(median_q,upper_q-median_q,median_q-lower_q))
    print('u = {0} +{1} -{2}'.format(median_u,upper_u-median_u,median_u-lower_u))

    result.plot_corner()
    plt.show()

def scout_rot():
    '''
    Perform Bayesian inference of normalized Stokes parameters (q, u) and 
    the EVPA rotation rate using Bilby for a rotating polarization model.

    This function runs nested sampling with uniform priors on q, u, and 
    rotation rate, computes credible intervals, and visualizes the posterior.

    Returns
    -------
    None
        Prints median values with 90% credible intervals for q, u, and 
        the EVPA rotation rate, and generates a corner plot of the posteriors.

    Notes
    -----
    - Priors:
        * q ~ Uniform(-1, 1)
        * u ~ Uniform(-1, 1)
        * r = q² + u² constrained to [0, 1]
        * rotrate ~ Uniform(-200, 200) [deg/day]
    - Reference time `tref` is chosen as the midpoint of the observed times.
    - Likelihood:
        Uses `PolarLikelihoodRotate` with background correction and rotation.
    - Sampler:
        Runs Bilby with the `dynesty` nested sampler:
            * nlive = 100 live points
            * Output directory = "{source}_scout_rot"
    - Posterior summaries:
        * Prints q, u, and rotrate with 5th–95th percentile intervals (90% CI).
        * Generates and displays a corner plot of the posterior samples.
    '''
    tref = 0.5 * (np.min(ttimes) + np.max(ttimes))
    # Define prior for parameters q and u on the unit circle
    uniform_circular_prior = PriorDict(dictionary=dict(q=Uniform(-1, 1),u=Uniform(-1, 1),r=Constraint(0, 1),rotrate=Uniform(-200,200)),conversion_function=convert_to_radial)
    #uniform_circular_prior = PriorDict(dictionary=dict(q=Uniform(0.05, 0.10),u=Uniform(0.1, 0.2),r=Constraint(0, 1)),conversion_function=convert_to_radial)
    likelihood = PolarLikelihoodRotate(evtqq,evtuu,mu1,ttimes,tref,area_ratios[0],nbg)
    result = bilby.run_sampler(likelihood,uniform_circular_prior,sampler="dynesty",nlive=100,outdir=f"{source}_scout_rot_v{__version__}",)

    median_q = np.percentile(result.samples[:,0],50)
    lower_q = np.percentile(result.samples[:,0],5)
    upper_q = np.percentile(result.samples[:,0],95)

    median_u = np.percentile(result.samples[:,1],50)
    lower_u = np.percentile(result.samples[:,1],5)
    upper_u = np.percentile(result.samples[:,1],95)

    median_r = np.percentile(result.samples[:,2],50)
    lower_r = np.percentile(result.samples[:,2],5)
    upper_r = np.percentile(result.samples[:,2],95)

    print('q = {0} +{1} -{2}'.format(median_q,upper_q-median_q,median_q-lower_q))
    print('u = {0} +{1} -{2}'.format(median_u,upper_u-median_u,median_u-lower_u))
    print('rotrate = {0} +{1} -{2}'.format(median_r,upper_r-median_r,median_r-lower_r))

    result.plot_corner(parameters=['q','u','rotrate'])
    plt.show()

def scout_polar_prior(rotating=False, psi0_deg=None, sigma_deg=None, rotrate_max=200, nlive=500, outdir=None):
    """
    Perform Bayesian polarization inference using normalized priors
    in polar coordinates.

    Parameters
    ----------
    rotating : bool, optional
        If True, fit a linearly rotating EVPA model. Otherwise,
        fit a constant polarization model.
    psi0_deg : float, optional
        Central EVPA of the informative prior in degrees.
        If None, adopt a uniform EVPA prior.
    sigma_deg : float, optional
        Width of the informative EVPA prior in degrees.
    rotrate_max : float, optional
        Maximum absolute rotation rate in degrees per day.
    nlive : int, optional
        Number of live points used by the nested sampler.
    outdir : str, optional
        Output directory for the Bayesian analysis.

    Returns
    -------
    bilby.core.result.Result
        Nested-sampling results, including posterior samples
        and Bayesian evidence.

    Notes
    -----
    The underlying event-level likelihood is identical to that
    used by the original QUEEN-BEE models.

    Informative EVPA priors are incorporated directly into
    the sampling prior. For rotating models, the prior applies
    to the EVPA at the reference epoch.
    """
    if rotating:
        model = "rotating"
        tref = 0.5 * (np.min(ttimes) + np.max(ttimes))

        base_likelihood = PolarLikelihoodRotate(
            evtqq, evtuu, mu1, ttimes, tref,
            area_ratios[0], nbg
        )

        priors = polarization_priors(
            psi0_deg, sigma_deg, rotrate_max
        )

    else:
        model = "constant"

        base_likelihood = PolarLikelihoodBG(
            evtqq, evtuu, mu1, area_ratios[0], nbg
        )

        priors = polarization_priors(
            psi0_deg, sigma_deg
        )

    likelihood = PolarLikelihoodPolarCoordinates(base_likelihood)

    # Construct a unique output directory
    if psi0_deg is None:
        prior_tag = "agnostic"
    else:
        prior_tag = f"pa{psi0_deg:g}_sigma{sigma_deg:g}"

    if rotating:
        prior_tag += f"_rotmax{rotrate_max:g}"

    if outdir is None:
        model_tag = "rot" if rotating else "const"

        outdir = (
            f"{source}_scout_{model_tag}_{prior_tag}_"
            f"v{__version__}"
        )

    if Path(outdir).exists():
        raise FileExistsError(
            f"Output directory already exists: {outdir}"
        )

    result = bilby.run_sampler(
        likelihood=likelihood,
        priors=priors,
        sampler="dynesty",
        nlive=nlive,
        outdir=outdir,
        label=model,
        resume=False
    )

    # Transform posterior samples into Stokes parameters
    posterior = result.posterior

    posterior["q"], posterior["u"] = stokes_from_polar(
        posterior["p2"].to_numpy(),
        posterior["psi_deg"].to_numpy()
    )

    posterior["pd"] = np.sqrt(posterior["p2"])
    posterior["pa"] = (posterior["psi_deg"] + 90) % 180 - 90

    posterior.to_csv(
        Path(outdir) / "posterior_stokes.csv", index=False
    )

    print(f"Log-evidence: {result.log_evidence:.3f} "
          f"+/- {result.log_evidence_err:.3f}")

    return result

def scout_energy_rot(rotrate_max=200, safemode=False, nlive=500, outdir=None):
    """
    Perform Bayesian inference for linearly energy-dependent EVPA
    with constant polarization degree.

    Parameters
    ----------
    rotrate_max : float, optional
        Maximum absolute EVPA rotation rate in degrees per keV.
    safemode : bool, optional
        Use the numerically safeguarded likelihood.
    nlive : int, optional
        Number of live points used by the nested sampler.
    outdir : str, optional
        Output directory for the Bayesian analysis.

    Returns
    -------
    bilby.core.result.Result
        Nested-sampling results, including posterior samples
        and Bayesian evidence.
    """
    if not np.isfinite(rotrate_max) or rotrate_max <= 0:
        raise ValueError("Rotation-rate limit must be positive.")

    eref = 0.5 * (np.min(energies) + np.max(energies))

    priors = PriorDict(
        dictionary=dict(
            q=Uniform(-1, 1),
            u=Uniform(-1, 1),
            r=Constraint(0, 1),
            rotrate_e=Uniform(-rotrate_max, rotrate_max)
        ),
        conversion_function=convert_to_radial
    )

    likelihood = PolarLikelihoodEnergyRotate(
        evtqq, evtuu, mu1, energies, eref,
        area_ratios[0], nbg, safemode=safemode
    )

    safe_tag = "_safe" if safemode else ""

    if outdir is None:
        outdir = (
            f"{source}_scout_energy_rot{safe_tag}_"
            f"rotmax{rotrate_max:g}_v{__version__}"
        )

    if Path(outdir).exists():
        raise FileExistsError(
            f"Output directory already exists: {outdir}"
        )

    result = bilby.run_sampler(
        likelihood=likelihood,
        priors=priors,
        sampler="dynesty",
        nlive=nlive,
        outdir=outdir,
        label="energy_rotating",
        resume=False
    )

    posterior = result.posterior

    posterior["pd"] = np.hypot(posterior["q"], posterior["u"])
    posterior["pa"] = (
        0.5 * np.rad2deg(
            np.arctan2(posterior["u"], posterior["q"])
        ) + 90
    ) % 180 - 90

    posterior.to_csv(
        Path(outdir) / "posterior_stokes.csv", index=False
    )

    print(f"Reference energy: {eref:.3f} keV")

    for param in ["q", "u", "rotrate_e"]:
        lo, med, hi = posterior[param].quantile([0.05, 0.5, 0.95])
        print(f"{param} = {med:.6f} +{hi-med:.6f} -{med-lo:.6f}")

    print(f"Log-evidence: {result.log_evidence:.3f} "
          f"+/- {result.log_evidence_err:.3f}")

    return result

def scout_pd_energy(p_rate_max=0.5, safemode=False, psi0_deg=None, sigma_deg=None, nlive=500, outdir=None):
    """
    Perform Bayesian inference for linearly energy-dependent
    polarization degree with constant EVPA.

    Parameters
    ----------
    p_rate_max : float, optional
        Maximum absolute PD slope in polarization fraction per keV.
    safemode : bool, optional
        Use the numerically safeguarded likelihood.
    psi0_deg : float, optional
        Central EVPA of the informative prior in degrees.
    sigma_deg : float, optional
        Width of the informative EVPA prior in degrees.
    nlive : int, optional
        Number of live points used by the nested sampler.
    outdir : str, optional
        Output directory for the Bayesian analysis.

    Returns
    -------
    bilby.core.result.Result
        Nested-sampling results, including posterior samples
        and Bayesian evidence.
    """
    if not np.isfinite(p_rate_max) or p_rate_max <= 0:
        raise ValueError("PD slope limit must be positive.")

    eref = 0.5 * (emin + emax)
    energy_half_range = 0.5 * (emax - emin)

    priors = pd_energy_priors(psi0_deg, sigma_deg)

    base_likelihood = PolarLikelihoodPDEnergy(
        evtqq, evtuu, mu1, energies, eref,
        area_ratios[0], nbg, safemode=safemode
    )

    likelihood = PolarLikelihoodPDEnergyCoordinates(
        base_likelihood, energy_half_range, p_rate_max
    )

    safe_tag = "_safe" if safemode else ""

    if psi0_deg is None:
        prior_tag = "agnostic"
    else:
        prior_tag = f"pa{psi0_deg:g}_sigma{sigma_deg:g}"

    if outdir is None:
        outdir = (
            f"{source}_scout_pd_energy{safe_tag}_{prior_tag}_"
            f"pmax{p_rate_max:g}_v{__version__}"
        )

    if Path(outdir).exists():
        raise FileExistsError(
            f"Output directory already exists: {outdir}"
        )

    result = bilby.run_sampler(
        likelihood=likelihood,
        priors=priors,
        sampler="dynesty",
        nlive=nlive,
        outdir=outdir,
        label="pd_energy",
        resume=False
    )

    posterior = result.posterior

    posterior["q"], posterior["u"] = stokes_from_polar(
        posterior["p2"].to_numpy(),
        posterior["psi_deg"].to_numpy()
    )

    posterior["pd"] = np.sqrt(posterior["p2"])
    posterior["pa"] = (posterior["psi_deg"] + 90) % 180 - 90

    posterior["p_rate_e"] = pd_energy_slope(
        posterior["p2"].to_numpy(),
        posterior["p_rate_fraction"].to_numpy(),
        energy_half_range,
        p_rate_max
    )

    posterior.to_csv(
        Path(outdir) / "posterior_stokes.csv", index=False
    )

    print(f"Reference energy: {eref:.3f} keV")

    for param in ["q", "u", "p_rate_e"]:
        lo, med, hi = posterior[param].quantile([0.05, 0.5, 0.95])
        print(f"{param} = {med:.6f} +{hi-med:.6f} -{med-lo:.6f}")

    print(f"Log-evidence: {result.log_evidence:.3f} "
          f"+/- {result.log_evidence_err:.3f}")

    return result

MODEL_FUNCS = {
    "unpolarized": scout_unpolar,
    "constant": scout_const,
    "rotating": scout_rot,
    "constant-prior": scout_polar_prior,
    "rotating-prior": scout_polar_prior,
    "energy-rotating": scout_energy_rot,
    "pd-energy": scout_pd_energy,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        prog="queen-bee",
        description="QUEEN-BEE — Bayesian EVPA Evolution Framework"
    )
    parser.add_argument(
        "model",
        choices=MODEL_FUNCS.keys(),
        help="which model to run: %(choices)s"
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="increase output verbosity"
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"QUEEN-BEE {__version__} \n"
                "Contact: swatir@mit.edu"
    )

    parser.add_argument(
        "--evpa-center", type=float, default=None,
        help="Central EVPA of the informative prior in degrees"
    )

    parser.add_argument(
        "--evpa-sigma", type=float, default=None,
        help="Width of the informative EVPA prior in degrees"
    )

    parser.add_argument(
        "--rotrate-max", type=float, default=200,
        help="Maximum absolute EVPA rotation rate in degrees/day"
    )

    parser.add_argument(
        "--nlive", type=int, default=500,
        help="Number of live points for the new prior-based models"
    )

    parser.add_argument(
        "--outdir", type=str, default=None,
        help="Custom output directory for the new prior-based models"
    )

    parser.add_argument(
        "--energy-rotrate-max", type=float, default=200,
        help="Maximum absolute EVPA rotation rate in degrees/keV"
    )

    parser.add_argument(
        "--safemode", action="store_true",
        help="Use the numerically safeguarded likelihood"
    )

    parser.add_argument(
        "--pd-rate-max", type=float, default=0.5,
        help="Maximum absolute PD slope in polarization fraction per keV"
    )
    
    args = parser.parse_args()
    
    if args.safemode and args.model not in ("energy-rotating", "pd-energy"):
        parser.error("--safemode is currently supported only for energy-dependent models")

    logger.setLevel(logging.DEBUG if args.verbose else logging.INFO)

    
    # print banner at startup
    print(WELCOME_BANNER)

    ##### Getting the outputs from polarization_bg_radii.py
    r_max, r, evtq, evtu, evtq_bg, evtu_bg, weight, mu2, mu_bg, mu, mu0, nbg, nbg_wt, area_ratios, times, energy = setup()
    logger.debug(f"area_ratios={area_ratios}, nbg={nbg}")

    nsrc, qu_simple, qu_simple_err, qu, qu_err, poln, poln_err, evpa, evpa_err, qu_wt, qu_wt_err, poln_wt, poln_wt_err = polarization_bg_radii(
        r_max, r, evtq, evtu, weight, mu, mu0, nbg, nbg_wt, area_ratios
    )
    logger.debug(f"qu_simple={qu_simple}, qu_simple_err={qu_simple_err}")
    logger.debug(f"qu={qu}, qu_err={qu_err}")
    logger.debug(f"qu_wt={qu_wt}, qu_wt_err={qu_wt_err}")
    logger.debug(f"poln={poln}, poln_err={poln_err}")
    logger.debug(f"evpa={evpa}, evpa_err={evpa_err}")

    # Derive arrays used by model functions
    q0 = qu[0, 0]
    u0 = qu[1, 0]
    qu_delta = qu_err[0, 0] / 2
    qu_halfrange = qu_err[0, 0] * 5.0

    qmin = q0 - qu_halfrange
    qmax = q0 + qu_halfrange
    nq = int(np.floor((qmax - qmin) / qu_delta + 1 + 0.5))
    qval = np.arange(nq) * qu_delta + qmin

    umin = u0 - qu_halfrange
    umax = u0 + qu_halfrange
    nu = int(np.floor((umax - umin) / qu_delta + 1 + 0.5))
    uval = np.arange(nu) * qu_delta + umin

    src = np.where(r <= r_max[0])  # r_max is a single element
    evtqq = evtq[src]
    evtuu = evtu[src]
    mu1 = mu2[src]
    ttimes = times[src]
    energies = energy[src]

    logger.info(f'Running model: "{args.model}" …')
    # call the right function
    if args.model in ("constant-prior", "rotating-prior"):
        MODEL_FUNCS[args.model](
            rotating=(args.model == "rotating-prior"),
            psi0_deg=args.evpa_center,
            sigma_deg=args.evpa_sigma,
            rotrate_max=args.rotrate_max,
            nlive=args.nlive,
            outdir=args.outdir
        )

    elif args.model == "energy-rotating":
        MODEL_FUNCS[args.model](
            rotrate_max=args.energy_rotrate_max,
            safemode=args.safemode,
            nlive=args.nlive,
            outdir=args.outdir
        )

    elif args.model == "pd-energy":
        MODEL_FUNCS[args.model](
            p_rate_max=args.pd_rate_max,
            safemode=args.safemode,
            psi0_deg=args.evpa_center,
            sigma_deg=args.evpa_sigma,
            nlive=args.nlive,
            outdir=args.outdir
        )

    else:
        MODEL_FUNCS[args.model]()
        logger.info(f'Finished model: "{args.model}".')





