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
from utils_2 import PolarLikelihoodPDTime, PolarLikelihoodPDTimeCoordinates
import argparse
from polarization_priors import polarization_priors, stokes_from_polar, pd_energy_priors, pd_energy_slope
from polarization_priors import pd_time_priors, pd_time_slope
from phase_selection import phase_edges, run_phase_bins
from pathlib import Path
import json
import re

__version__ = "4.0"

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

import importlib.util
import logging
logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("queen-bee")

# Default data configuration
modfact = None
modfact_directory = None  # default: calibration files of the installed ixpeobssim
eventdir = None
source = None

emin = 2.0
emax = 8.0
x_center = 300.0
y_center = 300.0
reg = 60.0
r_innerbg = 150.0
r_outerbg = 300.0
mu_model = "calibrated"
use_bg_flag = False


def calibrated_mu(wt, mu0, mu1, pi, du, r, r_src, r_in, r_out):
    """
    Track-dependent modulation factors tied to the official calibration:
    mu = mu0 * (1 + beta * (W_MOM / mean W_MOM - 1)) at each energy.

    The average matches the unweighted curve (mu0), and beta is set so that the
    W_MOM-weighted average matches the weighted curve (mu1). Averages use
    background-subtracted source-region events, separately for each detector.
    """
    mu = np.empty(len(wt))
    ratio = r_src**2 / (r_out**2 - r_in**2)
    sign = np.where(r <= r_src, 1.0, np.where((r > r_in) & (r <= r_out), -ratio, 0.0))
    for d in (1, 2, 3):
        sel = du == d
        w, p, g = wt[sel].astype(float), pi[sel].astype(float), sign[sel]
        step = ((p - p.min()) // 5).astype(int)
        sums = np.array([np.bincount(step, g * v)
                         for v in (np.ones(len(p)), w, w**2, p, mu0[sel], mu1[sel])]).T
        # Energy steps of at least 5000 source events, or fewer for faint sources
        min_counts = np.clip(sums[:, 0].sum() / 10, 500, 5000)
        rows, total = [], np.zeros(6)
        for row in sums:
            total = total + row
            if total[0] >= min_counts:
                rows.append(total)
                total = np.zeros(6)
        if not rows:
            raise ValueError(f"DU{d} has fewer than 500 source events: use --mu-model curve.")
        rows[-1] = rows[-1] + total
        rows = np.array(rows)
        w_avg, w2_avg, p_avg, c0, c1 = (rows[:, 1:] / rows[:, :1]).T
        beta = (c1 / c0 - 1) / (w2_avg / w_avg**2 - 1)
        raw = mu0[sel] * (1 + np.interp(p, p_avg, beta) * (w / np.interp(p, p_avg, w_avg) - 1))
        mu[sel] = np.clip(raw, 0, 1)
        logger.info(f"Calibrated mu, DU{d}: energy (keV) {np.round(0.04 * p_avg[::4], 1)}, "
                    f"beta {np.round(beta[::4], 2)}, clipped {100 * np.mean(raw != mu[sel]):.2f}%")
    return mu


resume_run = False


def installed_modfact_directory():
    """
    Locate the modulation-factor files of the installed ixpeobssim package.
    """
    package = importlib.util.find_spec("ixpeobssim")
    if package is None or not package.submodule_search_locations:
        return None
    return Path(package.submodule_search_locations[0]) / "caldb/ixpe/gpd/cpf/modfact"


def resolve_modfact_path(filename, directory=None):
    """
    Resolve the modulation-factor calibration file path.
    """
    # Expand an eight-digit calibration date into the default filename
    filename = str(filename)

    if len(filename) == 8 and filename.isdigit():
        filename = f"ixpe_d1_obssim{filename}_mfact_v013.fits"

    calibration = Path(filename).expanduser()

    if directory is not None and not calibration.is_absolute():
        calibration = Path(directory).expanduser() / calibration

    return calibration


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
    - The radial parameter r is the squared polarization degree,
      used to constrain the Cartesian prior to the physical Stokes disk.
    '''
    p = parameters.copy()
    p['r'] = p['q']**2 + p['u']**2
    return p


def setup(tmin=None, tmax=None, return_phase=False):
    '''
    Load and preprocess IXPE event data with optional time and phase information.

    Parameters
    ----------
    tmin : float, optional
        Minimum time (relative to TSTART) for event selection. 
        Applied only when both tmin and tmax are specified.
    tmax : float, optional
        Maximum time (relative to TSTART) for event selection. 
        Applied only when both tmin and tmax are specified.

    return_phase : bool, optional
        Include the aligned PHASE column in the returned tuple.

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
            Event times in seconds relative to TSTART.
        - energy : ndarray
            Event energies in keV, aligned with the filtered event arrays.
        - phases : ndarray, optional
            Event phases, returned only when return_phase=True.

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
    if modfact is None or eventdir is None:
        raise ValueError("Modulation-factor file and event template are required.")

    calibration = resolve_modfact_path(modfact, modfact_directory)

    def calibration_curve(du, weighted):
        name = re.sub(r"_d[123]_", f"_d{du}_", calibration.name)
        name = name.replace("_alpha075", "")
        if weighted:
            name = name.replace("_mfact", "_alpha075_mfact")
        modf = fits.open(calibration.with_name(name))['SPECRESP'].data
        return 0.5 * (modf['ENERG_LO'] + modf['ENERG_HI']), modf['SPECRESP']

    eventfiles = np.array([eventdir.format(i) for i in range(1,4)])

    header = fits.open(eventfiles[0])[1].header
    tables = [fits.open(f)[1].data for f in eventfiles]
    events = np.concatenate(tables)
    du = np.repeat([1, 2, 3], [len(t) for t in tables])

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
    good = ~bad if use_bg_flag else np.ones(len(bad), dtype=bool)

    conditions = (events_energy >= emin) & (events_energy <= emax) & good & (np.isfinite(events['X'])) & (np.isfinite(events['Y']))
    
    times = events['TIME'][conditions] - t0

    # Apply time filtering if `tmin` and `tmax` are provided
    if tmin is not None and tmax is not None:
        time_mask = (times >= tmin) & (times <= tmax)
        times = times[time_mask]
    else:
        time_mask = np.ones_like(times, dtype=bool)  # Select all times if no filtering

    if return_phase:
        if "PHASE" not in events.dtype.names:
            raise ValueError("Phase-resolved analysis requires a PHASE column.")
        phases = np.asarray(events["PHASE"][conditions][time_mask], dtype=float)

    nevt = len(times)
    x = events['X'][conditions][time_mask]
    y = events['Y'][conditions][time_mask]
    energy = events_energy[conditions][time_mask]
    pi = events_pi[conditions][time_mask]
    evtq = 0.5 * events['Q'][conditions][time_mask]
    evtu = 0.5 * events['U'][conditions][time_mask]
    wt1 = events['W_MOM'][conditions][time_mask]

    alpha = wt1**(4/3)

    # Per-detector calibration: mu0 unweighted, mu1 weighted (alpha075)
    du = du[conditions][time_mask]
    mu0 = np.empty(nevt)
    mu1 = np.empty(nevt)
    for d in (1, 2, 3):
        sel = du == d
        mu0[sel] = np.interp(energy[sel], *calibration_curve(d, weighted=False))
        mu1[sel] = np.interp(energy[sel], *calibration_curve(d, weighted=True))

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

    # Optionally use the energy-dependent calibration curve instead
    if mu_model == "curve":
        mu2 = mu0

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
    if mu_model == "calibrated":
        mu2 = calibrated_mu(wt1, mu0, mu1, pi, du, r, reg, rmin_bg, rmax_bg)
    mu_bg = mu2[conditions_bg]

    count_bg = nbg 
    count_bg_wt = nbg_wt 

    r_max = np.array([reg]) #arcsec; default source region size
    area_source = np.pi * r_max**2

    data = (r_max, r, evtq, evtu, evtq_bg, evtu_bg, wt1, mu2, mu_bg,
            mu1, mu0, nbg, nbg_wt, area_source/area_bg, times, energy)

    return data + (phases,) if return_phase else data

def summarize_result(result, outdir, slope_params=(), tref=None,
                     eref=None, plot=False):
    """
    Save and summarize a polarized-model posterior.

    Parameters
    ----------
    result : bilby.core.result.Result
        Nested-sampling result.
    outdir : str
        Analysis output directory.
    slope_params : tuple of str, optional
        Physical slope parameters to include in the summary.
    tref : float, optional
        Reference time in seconds relative to the first file's TSTART.
    eref : float, optional
        Reference energy in keV.
    plot : bool, optional
        Generate and display a corner plot.
    """
    posterior = result.posterior

    if "p2" in posterior.columns and "psi_deg" in posterior.columns:
        posterior["q"], posterior["u"] = stokes_from_polar(
            posterior["p2"].to_numpy(),
            posterior["psi_deg"].to_numpy()
        )
        posterior["pd"] = np.sqrt(posterior["p2"])
        posterior["pa"] = (posterior["psi_deg"] + 90) % 180 - 90
    else:
        posterior["pd"] = np.hypot(posterior["q"], posterior["u"])
        posterior["pa"] = (
            0.5 * np.rad2deg(
                np.arctan2(posterior["u"], posterior["q"])
            ) + 90
        ) % 180 - 90

    posterior.to_csv(
        Path(outdir) / "posterior_stokes.csv", index=False
    )

    # Preserve the reference coordinate needed to interpret q and u.
    if tref is not None or eref is not None:
        metadata = {}
        if tref is not None:
            metadata["reference_time_seconds_since_tstart"] = float(tref)
        if eref is not None:
            metadata["reference_energy_keV"] = float(eref)

        with open(Path(outdir) / "reference_metadata.json", "w") as f:
            json.dump(metadata, f, indent=4)

    if tref is not None:
        print(f"Reference time: {tref:.3f} s relative to TSTART")
    if eref is not None:
        print(f"Reference energy: {eref:.3f} keV")

    print("Posterior summary (median and 90% credible interval):")
    parameters = ["q", "u", *slope_params]

    for param in parameters:
        lo, med, hi = posterior[param].quantile([0.05, 0.5, 0.95])
        print(f"{param} = {med:.6f} +{hi-med:.6f} -{med-lo:.6f}")

    print(f"Log-evidence: {result.log_evidence:.3f} "
          f"+/- {result.log_evidence_err:.3f}")

    if plot:
        result.plot_corner(parameters=parameters)
        plt.show()

    return result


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
    n_events = len(q_src)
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

    print("Posterior summary (fixed parameters):")
    print("q = 0.000000 (fixed)")
    print("u = 0.000000 (fixed)")
    print(f"Log-evidence: {log_evidence:.3f} +/- 0.000")

    return log_evidence

def scout_const(nlive=500, outdir=None, plot=False, safemode=False):
    """
    Perform Bayesian inference for constant polarization.

    Parameters
    ----------
    nlive : int, optional
        Number of live points used by the nested sampler.
    outdir : str, optional
        Output directory for the Bayesian analysis.
    plot : bool, optional
        Generate and display a corner plot.
    safemode : bool, optional
        Use the numerically safeguarded likelihood.

    Returns
    -------
    bilby.core.result.Result
        Nested-sampling results, including posterior samples
        and Bayesian evidence.

    Notes
    -----
    The Cartesian Stokes prior is uniform on the physical unit disk,
    defined by r = q**2 + u**2 <= 1.
    """
    uniform_circular_prior = PriorDict(
        dictionary=dict(q=Uniform(-1, 1), u=Uniform(-1, 1),
                        r=Constraint(0, 1)),
        conversion_function=convert_to_radial
    )

    likelihood = PolarLikelihoodBG(
        q_src, u_src, mu_src, area_ratios[0], nbg,
        safemode=safemode
    )

    if outdir is None:
        safe_tag = "_safe" if safemode else ""
        outdir = f"{source}_scout_const{safe_tag}_v{__version__}"

    if Path(outdir).exists() and not resume_run:
        raise FileExistsError(
            f"Output directory already exists: {outdir}"
        )

    result = bilby.run_sampler(
        likelihood, uniform_circular_prior,
        sampler="dynesty", nlive=nlive,
        outdir=outdir, resume=resume_run
    )

    return summarize_result(result, outdir, plot=plot)


def scout_rot(rotrate_max=200, nlive=500, outdir=None, plot=False, safemode=False):
    """
    Perform Bayesian inference for linearly time-dependent EVPA
    with constant polarization degree.

    Parameters
    ----------
    rotrate_max : float, optional
        Maximum absolute EVPA rotation rate in degrees per day.
    nlive : int, optional
        Number of live points used by the nested sampler.
    outdir : str, optional
        Output directory for the Bayesian analysis.
    plot : bool, optional
        Generate and display a corner plot.
    safemode : bool, optional
        Use the numerically safeguarded likelihood.

    Returns
    -------
    bilby.core.result.Result
        Nested-sampling results, including posterior samples
        and Bayesian evidence.

    Notes
    -----
    The Cartesian Stokes prior is uniform on the physical unit disk.
    The reference time is the midpoint of the observed source-event
    times, measured in seconds relative to TSTART.
    """
    if not np.isfinite(rotrate_max) or rotrate_max <= 0:
        raise ValueError("Rotation-rate limit must be positive.")

    tref = 0.5 * (np.min(time_src) + np.max(time_src))

    uniform_circular_prior = PriorDict(
        dictionary=dict(q=Uniform(-1, 1), u=Uniform(-1, 1),
                        r=Constraint(0, 1),
                        rotrate=Uniform(-rotrate_max, rotrate_max)),
        conversion_function=convert_to_radial
    )

    likelihood = PolarLikelihoodRotate(
        q_src, u_src, mu_src, time_src, tref, area_ratios[0], nbg,
        safemode=safemode
    )

    if outdir is None:
        rate_tag = "" if rotrate_max == 200 else f"_rotmax{rotrate_max:g}"
        safe_tag = "_safe" if safemode else ""
        outdir = f"{source}_scout_rot{safe_tag}{rate_tag}_v{__version__}"

    if Path(outdir).exists() and not resume_run:
        raise FileExistsError(
            f"Output directory already exists: {outdir}"
        )

    result = bilby.run_sampler(
        likelihood, uniform_circular_prior,
        sampler="dynesty", nlive=nlive,
        outdir=outdir, resume=resume_run
    )

    return summarize_result(
        result, outdir, slope_params=("rotrate",), tref=tref, plot=plot
    )


def scout_polar_prior(rotating=False, psi0_deg=None, sigma_deg=None,
                      rotrate_max=200, nlive=500, outdir=None,
                      plot=False, safemode=False):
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
    plot : bool, optional
        Generate and display a corner plot.
    safemode : bool, optional
        Use the numerically safeguarded likelihood.

    Returns
    -------
    bilby.core.result.Result
        Nested-sampling results, including posterior samples
        and Bayesian evidence.

    Notes
    -----
    The underlying event-level likelihood is shared with the
    constant and rotating models.

    Informative EVPA priors are incorporated directly into
    the sampling prior. For rotating models, the prior applies
    to the EVPA at the reference epoch.
    """
    tref = None
    if rotating:
        model = "rotating"
        tref = 0.5 * (np.min(time_src) + np.max(time_src))

        base_likelihood = PolarLikelihoodRotate(
            q_src, u_src, mu_src, time_src, tref,
            area_ratios[0], nbg, safemode=safemode
        )

        priors = polarization_priors(
            psi0_deg, sigma_deg, rotrate_max
        )

    else:
        model = "constant"

        base_likelihood = PolarLikelihoodBG(
            q_src, u_src, mu_src, area_ratios[0], nbg,
            safemode=safemode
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
        safe_tag = "_safe" if safemode else ""

        outdir = (
            f"{source}_scout_{model_tag}{safe_tag}_{prior_tag}_"
            f"v{__version__}"
        )

    if Path(outdir).exists() and not resume_run:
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
        resume=resume_run
    )

    return summarize_result(
        result, outdir,
        slope_params=("rotrate",) if rotating else (),
        tref=tref, plot=plot
    )


def scout_energy_rot(rotrate_max=200, safemode=False, nlive=500, outdir=None, plot=False):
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
    plot : bool, optional
        Generate and display a corner plot.

    Returns
    -------
    bilby.core.result.Result
        Nested-sampling results, including posterior samples
        and Bayesian evidence.
    """
    if not np.isfinite(rotrate_max) or rotrate_max <= 0:
        raise ValueError("Rotation-rate limit must be positive.")

    eref = 0.5 * (np.min(energy_src) + np.max(energy_src))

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
        q_src, u_src, mu_src, energy_src, eref,
        area_ratios[0], nbg, safemode=safemode
    )

    safe_tag = "_safe" if safemode else ""

    if outdir is None:
        outdir = (
            f"{source}_scout_energy_rot{safe_tag}_"
            f"rotmax{rotrate_max:g}_v{__version__}"
        )

    if Path(outdir).exists() and not resume_run:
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
        resume=resume_run
    )

    return summarize_result(
        result, outdir, slope_params=("rotrate_e",), eref=eref, plot=plot
    )


def scout_energy_evol(p_rate_max=np.inf, safemode=False, psi0_deg=None, sigma_deg=None, nlive=500, outdir=None, plot=False):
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
    plot : bool, optional
        Generate and display a corner plot.

    Returns
    -------
    bilby.core.result.Result
        Nested-sampling results, including posterior samples
        and Bayesian evidence.
    """
    if np.isnan(p_rate_max) or p_rate_max <= 0:
        raise ValueError("PD slope limit must be positive.")

    eref = 0.5 * (emin + emax)
    energy_half_range = 0.5 * (emax - emin)

    priors = pd_energy_priors(psi0_deg, sigma_deg)

    base_likelihood = PolarLikelihoodPDEnergy(
        q_src, u_src, mu_src, energy_src, eref,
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
            f"{source}_scout_energy_evol{safe_tag}_{prior_tag}_"
            f"pmax{p_rate_max:g}_v{__version__}"
        )

    if Path(outdir).exists() and not resume_run:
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
        resume=resume_run
    )

    posterior = result.posterior

    posterior["p_rate_e"] = pd_energy_slope(
        posterior["p2"].to_numpy(),
        posterior["p_rate_fraction"].to_numpy(),
        energy_half_range,
        p_rate_max
    )

    return summarize_result(
        result, outdir, slope_params=("p_rate_e",), eref=eref, plot=plot
    )

# Backward-compatible function name
scout_pd_energy = scout_energy_evol


def scout_evol(p_rate_max=0.5, safemode=False, psi0_deg=None,
               sigma_deg=None, nlive=500, outdir=None, plot=False):
    """
    Perform Bayesian inference for linearly time-dependent
    polarization degree with constant EVPA.

    Parameters
    ----------
    p_rate_max : float, optional
        Maximum absolute PD slope in polarization fraction per day.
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
    plot : bool, optional
        Generate and display a corner plot.

    Returns
    -------
    bilby.core.result.Result
        Nested-sampling results, including posterior samples
        and Bayesian evidence.
    """
    if not np.isfinite(p_rate_max) or p_rate_max <= 0:
        raise ValueError("PD slope limit must be positive.")

    if len(time_src) < 2:
        raise ValueError("Time-dependent PD requires a nonzero time interval.")

    tmin = np.min(time_src)
    tmax = np.max(time_src)

    tref = 0.5 * (tmin + tmax)
    time_half_range = (tmax - tmin) / (2 * 86400)

    if not np.isfinite(time_half_range) or time_half_range <= 0:
        raise ValueError("Observation time interval must be finite and positive.")

    priors = pd_time_priors(psi0_deg, sigma_deg)

    base_likelihood = PolarLikelihoodPDTime(
        q_src, u_src, mu_src, time_src, tref,
        area_ratios[0], nbg, safemode=safemode
    )

    likelihood = PolarLikelihoodPDTimeCoordinates(
        base_likelihood, time_half_range, p_rate_max
    )

    safe_tag = "_safe" if safemode else ""

    if psi0_deg is None:
        prior_tag = "agnostic"
    else:
        prior_tag = f"pa{psi0_deg:g}_sigma{sigma_deg:g}"

    if outdir is None:
        outdir = (
            f"{source}_scout_evol{safe_tag}_{prior_tag}_"
            f"pmax{p_rate_max:g}_v{__version__}"
        )

    if Path(outdir).exists() and not resume_run:
        raise FileExistsError(
            f"Output directory already exists: {outdir}"
        )

    result = bilby.run_sampler(
        likelihood=likelihood,
        priors=priors,
        sampler="dynesty",
        nlive=nlive,
        outdir=outdir,
        label="pd_time",
        resume=resume_run
    )

    posterior = result.posterior

    posterior["p_rate_t"] = pd_time_slope(
        posterior["p2"].to_numpy(),
        posterior["p_rate_fraction"].to_numpy(),
        time_half_range,
        p_rate_max
    )

    return summarize_result(
        result, outdir, slope_params=("p_rate_t",), tref=tref, plot=plot
    )


MODEL_FUNCS = {
    "unpolarized": scout_unpolar,
    "constant": scout_const,
    "rotating": scout_rot,
    "constant-prior": scout_polar_prior,
    "rotating-prior": scout_polar_prior,
    "energy-rotating": scout_energy_rot,
    "pd-energy": scout_energy_evol,
    "pd-time": scout_evol,
}


def run_selected_model(data, args, outdir, nlive, rotrate_max,
                       energy_rotrate_max, p_rate_max, pd_time_rate_max,
                       diagnostics=True):
    """
    Prepare aligned source event arrays and run the selected model.

    The same model-dispatch logic is used for both phase-averaged
    and phase-resolved analyses.
    """
    global q_src, u_src, mu_src, time_src, energy_src, nbg, area_ratios

    (
        r_max, r, evtq, evtu, evtq_bg, evtu_bg, weight, mu2,
        mu_bg, mu, mu0, nbg, nbg_wt, area_ratios, times, energy
    ) = data

    logger.debug(f"area_ratios={area_ratios}, nbg={nbg}")

    if diagnostics and args.verbose:
        nsrc, qu_simple, qu_simple_err, qu, qu_err, poln, poln_err, evpa, evpa_err, qu_wt, qu_wt_err, poln_wt, poln_wt_err = polarization_bg_radii(
            r_max, r, evtq, evtu, weight, mu, mu0,
            nbg, nbg_wt, area_ratios
        )
        logger.debug(f"qu_simple={qu_simple}, qu_simple_err={qu_simple_err}")
        logger.debug(f"qu={qu}, qu_err={qu_err}")
        logger.debug(f"qu_wt={qu_wt}, qu_wt_err={qu_wt_err}")
        logger.debug(f"poln={poln}, poln_err={poln_err}")
        logger.debug(f"evpa={evpa}, evpa_err={evpa_err}")

    src = np.where(r <= r_max[0])

    q_src = evtq[src]
    u_src = evtu[src]
    mu_src = mu2[src]
    time_src = times[src]
    energy_src = energy[src]

    logger.info(f'Running model: "{args.model}" …')
    # Call the selected model with the appropriate options.
    if args.model == "unpolarized":
        result = MODEL_FUNCS[args.model](outdir=outdir)

    elif args.model == "constant":
        result = MODEL_FUNCS[args.model](
            nlive=nlive, outdir=outdir, plot=args.plot,
            safemode=args.safemode
        )

    elif args.model == "rotating":
        result = MODEL_FUNCS[args.model](
            rotrate_max=rotrate_max, nlive=nlive,
            outdir=outdir, plot=args.plot,
            safemode=args.safemode
        )

    elif args.model in ("constant-prior", "rotating-prior"):
        result = MODEL_FUNCS[args.model](
            rotating=(args.model == "rotating-prior"),
            psi0_deg=args.evpa_center,
            sigma_deg=args.evpa_sigma,
            rotrate_max=rotrate_max,
            nlive=nlive,
            outdir=outdir,
            plot=args.plot,
            safemode=args.safemode
        )

    elif args.model == "energy-rotating":
        result = MODEL_FUNCS[args.model](
            rotrate_max=energy_rotrate_max,
            safemode=args.safemode,
            nlive=nlive,
            outdir=outdir,
            plot=args.plot
        )

    elif args.model == "pd-energy":
        result = MODEL_FUNCS[args.model](
            p_rate_max=p_rate_max,
            safemode=args.safemode,
            psi0_deg=args.evpa_center,
            sigma_deg=args.evpa_sigma,
            nlive=nlive,
            outdir=outdir,
            plot=args.plot
        )

    elif args.model == "pd-time":
        result = MODEL_FUNCS[args.model](
            p_rate_max=pd_time_rate_max,
            safemode=args.safemode,
            psi0_deg=args.evpa_center,
            sigma_deg=args.evpa_sigma,
            nlive=nlive,
            outdir=outdir,
            plot=args.plot
        )

    logger.info(f'Finished model: "{args.model}".')

    return result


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

    data_options = parser.add_argument_group("Data configuration")

    data_options.add_argument(
        "--modfact", required=True,
        help="Calibration date (YYYYMMDD), FITS filename, or path"
    )

    data_options.add_argument(
        "--modfact-dir", default=None,
        help="Directory of the calibration files (default: the installed ixpeobssim)"
    )

    data_options.add_argument(
        "--eventdir", required=True,
        help="Event-file path template, with {0} replaced by the DU number"
    )

    data_options.add_argument(
        "--resume", action="store_true",
        help="Continue an interrupted fit from its last checkpoint"
    )

    data_options.add_argument(
        "--source", required=True,
        help="Source or analysis label"
    )

    data_options.add_argument(
        "--emin", type=float, default=2.0,
        help="Minimum event energy in keV (default: 2.0)"
    )

    data_options.add_argument(
        "--emax", type=float, default=8.0,
        help="Maximum event energy in keV (default: 8.0)"
    )

    data_options.add_argument(
        "--x-center", type=float, default=300.0,
        help="Source centroid X in physical pixels (default: 300)"
    )

    data_options.add_argument(
        "--y-center", type=float, default=300.0,
        help="Source centroid Y in physical pixels (default: 300)"
    )

    data_options.add_argument(
        "--reg", type=float, default=60.0,
        help="Source extraction radius in arcsec (default: 60)"
    )

    data_options.add_argument(
        "--r-innerbg", type=float, default=150.0,
        help="Inner background radius in arcsec (default: 150)"
    )

    data_options.add_argument(
        "--r-outerbg", type=float, default=300.0,
        help="Outer background radius in arcsec (default: 300)"
    )

    data_options.add_argument(
        "--mu-model", choices=("event", "curve", "calibrated"), default="calibrated",
        help="Modulation factors: event-level formula, calibration curve, or track-dependent factors calibrated to the official curves (default: calibrated)"
    )

    data_options.add_argument(
        "--bg-flag", action="store_true",
        help="Apply the bg_flag event cut (not available with --mu-model calibrated)"
    )

    data_options.add_argument(
        "--no-bg-flag", action="store_true", help=argparse.SUPPRESS  # now the default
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
        "--rotrate-max", type=float, default=None,
        help="Maximum absolute time-dependent EVPA slope in degrees/day (default: 200)"
    )

    parser.add_argument(
        "--nlive", type=int, default=None,
        help="Number of live points for polarized models (default: 500)"
    )

    parser.add_argument(
        "--outdir", type=str, default=None,
        help="Model output directory or phase-analysis parent directory"
    )

    parser.add_argument(
        "--energy-rotrate-max", type=float, default=None,
        help="Maximum absolute energy-dependent EVPA slope in degrees/keV (default: 200)"
    )

    parser.add_argument(
        "--safemode", action="store_true",
        help="Use the numerically safeguarded likelihood"
    )

    parser.add_argument(
        "--pd-rate-max", type=float, default=None,
        help="Maximum absolute PD slope in polarization fraction/keV (default: limited only by 0 <= PD <= 1 across the band)"
    )
    
    parser.add_argument(
        "--pd-time-rate-max", type=float, default=None,
        help="Maximum absolute PD slope in polarization fraction/day (default: 0.5)"
    )

    parser.add_argument(
        "--plot", action="store_true",
        help="Generate and display a posterior corner plot"
    )

    phase_options = parser.add_mutually_exclusive_group()

    phase_options.add_argument(
        "--phase-bins", type=int, default=None,
        help="Number of equally spaced phase bins"
    )

    phase_options.add_argument(
        "--phase-edges", type=float, nargs="+", default=None,
        help="Custom phase-bin boundaries from 0 to 1"
    )

    args = parser.parse_args()

    modfact = args.modfact
    eventdir = str(Path(args.eventdir).expanduser())
    source = args.source.strip()

    emin, emax = args.emin, args.emax
    x_center, y_center = args.x_center, args.y_center
    reg = args.reg
    r_innerbg, r_outerbg = args.r_innerbg, args.r_outerbg

    if not source:
        parser.error("--source must not be empty")

    mu_model = args.mu_model
    resume_run = args.resume
    use_bg_flag = args.bg_flag and not args.no_bg_flag
    if mu_model == "calibrated" and use_bg_flag:
        parser.error("--bg-flag requires --mu-model curve or event")
    if mu_model != "event":
        source += "_mu" + mu_model
    if not use_bg_flag:
        source += "_nobgflag"

    if not np.all(np.isfinite([
        emin, emax, x_center, y_center, reg, r_innerbg, r_outerbg
    ])):
        parser.error("Data configuration values must be finite")

    if not (2 <= emin < emax):
        parser.error("Energy limits must satisfy 2 <= emin < emax")

    if not (0 < reg <= r_innerbg < r_outerbg):
        parser.error("Extraction radii must satisfy 0 < reg <= r-innerbg < r-outerbg")

    modfact_directory = args.modfact_dir or modfact_directory or installed_modfact_directory()
    calibration = resolve_modfact_path(modfact, modfact_directory)

    if not calibration.is_file():
        parser.error(f"Modulation-factor file not found: {calibration}. "
                     "Install ixpeobssim or set --modfact-dir.")

    try:
        event_paths = [Path(eventdir.format(i)) for i in range(1, 4)]
    except (IndexError, KeyError, ValueError) as error:
        parser.error(f"Invalid event-file template: {error}")

    if len(set(event_paths)) != 3:
        parser.error("--eventdir must generate three distinct DU file paths")

    for event_path in event_paths:
        if not event_path.is_file():
            parser.error(f"Event file not found: {event_path}")


    edges = None
    if args.phase_bins is not None or args.phase_edges is not None:
        try:
            edges = phase_edges(nbins=args.phase_bins, edges=args.phase_edges)
        except ValueError as error:
            parser.error(str(error))

    if args.safemode and args.model == "unpolarized":
        parser.error("--safemode is not used by the analytical unpolarized model")

    if (args.evpa_center is None) != (args.evpa_sigma is None):
        parser.error("--evpa-center and --evpa-sigma must be specified together")

    if args.evpa_center is not None:
        if args.model not in ("constant-prior", "rotating-prior", "pd-energy", "pd-time"):
            parser.error("EVPA prior options are not supported by this model")
        if not np.isfinite(args.evpa_center):
            parser.error("--evpa-center must be finite")
        if not np.isfinite(args.evpa_sigma) or args.evpa_sigma <= 0:
            parser.error("--evpa-sigma must be finite and positive")

    rate_options = (
        (args.rotrate_max, "--rotrate-max", ("rotating", "rotating-prior")),
        (args.energy_rotrate_max, "--energy-rotrate-max", ("energy-rotating",)),
        (args.pd_rate_max, "--pd-rate-max", ("pd-energy",)),
        (args.pd_time_rate_max, "--pd-time-rate-max", ("pd-time",))
    )

    for value, option, supported_models in rate_options:
        if value is not None:
            if args.model not in supported_models:
                parser.error(f"{option} is not supported by this model")
            if not np.isfinite(value) or value <= 0:
                parser.error(f"{option} must be finite and positive")

    if args.nlive is not None:
        if args.model == "unpolarized":
            parser.error("--nlive is not used by the analytical unpolarized model")
        if args.nlive <= 0:
            parser.error("--nlive must be positive")

    if args.plot and args.model == "unpolarized":
        parser.error("--plot is not used by the analytical unpolarized model")

    nlive = 500 if args.nlive is None else args.nlive
    rotrate_max = 200 if args.rotrate_max is None else args.rotrate_max
    energy_rotrate_max = (
        200 if args.energy_rotrate_max is None else args.energy_rotrate_max
    )
    p_rate_max = np.inf if args.pd_rate_max is None else args.pd_rate_max
    pd_time_rate_max = (
        0.5 if args.pd_time_rate_max is None else args.pd_time_rate_max
    )

    logger.setLevel(logging.DEBUG if args.verbose else logging.INFO)

    
    # print banner at startup
    print(WELCOME_BANNER)


    if edges is None:
        run_selected_model(
            setup(), args, args.outdir, nlive, rotrate_max,
            energy_rotrate_max, p_rate_max, pd_time_rate_max
        )

    else:
        full_data = setup(return_phase=True)
        data, phases = full_data[:-1], full_data[-1]

        model_tags = {
            "unpolarized": "unpolar",
            "constant": "const",
            "rotating": "rot",
            "constant-prior": "const",
            "rotating-prior": "rot",
            "energy-rotating": "energy_rot",
            "pd-energy": "energy_evol",
            "pd-time": "evol"
        }

        tag = model_tags[args.model]

        if args.safemode:
            tag += "_safe"

        if args.model in ("constant-prior", "rotating-prior", "pd-energy", "pd-time"):
            if args.evpa_center is None:
                tag += "_agnostic"
            else:
                tag += f"_pa{args.evpa_center:g}_sigma{args.evpa_sigma:g}"

        if args.model in ("rotating", "rotating-prior"):
            tag += f"_rotmax{rotrate_max:g}"
        elif args.model == "energy-rotating":
            tag += f"_rotmax{energy_rotrate_max:g}"
        elif args.model == "pd-energy":
            tag += f"_pmax{p_rate_max:g}"
        elif args.model == "pd-time":
            tag += f"_pmax{pd_time_rate_max:g}"

        phase_outdir = args.outdir

        if phase_outdir is None:
            phase_outdir = (
                f"{source}_scout_{tag}_phase{len(edges)-1}_v{__version__}"
            )

        def phase_runner(selected, outdir):
            return run_selected_model(
                selected, args, outdir, nlive, rotrate_max,
                energy_rotrate_max, p_rate_max, pd_time_rate_max,
                diagnostics=False
            )

        run_phase_bins(
            data, phases, edges, phase_runner, phase_outdir,
            r_innerbg, r_outerbg
        )

        print(f"Phase-resolved summary: {Path(phase_outdir) / 'phase_summary.csv'}")

