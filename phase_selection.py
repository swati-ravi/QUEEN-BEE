import numpy as np
import csv
import json
from pathlib import Path

def phase_edges(nbins=None, edges=None):
    """
    Construct phase-bin boundaries over one complete cycle.

    Parameters
    ----------
    nbins : int, optional
        Number of equally spaced phase bins.
    edges : array_like, optional
        Explicit phase-bin boundaries between zero and one.

    Returns
    -------
    numpy.ndarray
        Phase-bin boundaries.
    """
    if (nbins is None) == (edges is None):
        raise ValueError("Specify either nbins or edges.")

    if nbins is not None:
        if not isinstance(nbins, (int, np.integer)) or nbins <= 0:
            raise ValueError("Number of phase bins must be a positive integer.")

        return np.linspace(0, 1, nbins + 1)

    edges = np.asarray(edges, dtype=float)

    if (
        edges.ndim != 1
        or len(edges) < 2
        or not np.all(np.isfinite(edges))
        or edges[0] != 0
        or edges[-1] != 1
        or np.any(np.diff(edges) <= 0)
    ):
        raise ValueError("Phase boundaries must increase from 0 to 1.")

    return edges


def phase_bin_indices(phases, edges):
    """
    Assign events to nonoverlapping phase bins.

    Parameters
    ----------
    phases : array_like
        Event phases between zero and one.
    edges : array_like
        Phase-bin boundaries.

    Returns
    -------
    numpy.ndarray
        Zero-indexed phase-bin assignment for each event.

    Notes
    -----
    Phase intervals include their lower boundary and exclude
    their upper boundary. Phase 1 is equivalent to phase 0.
    """
    edges = phase_edges(edges=edges)
    phases = np.asarray(phases, dtype=float)

    if (
        phases.ndim != 1
        or np.any(~np.isfinite(phases))
        or np.any(phases < 0)
        or np.any(phases > 1)
    ):
        raise ValueError("Event phases must be finite and between 0 and 1.")

    phases = phases % 1.0

    return np.searchsorted(edges, phases, side="right") - 1

def select_phase_data(data, mask, r_innerbg, r_outerbg):
    """
    Select events belonging to a phase bin and recompute
    the corresponding background quantities.

    Parameters
    ----------
    data : tuple
        Standard 16-element output of QUEEN-BEE setup().
    mask : array_like
        Boolean mask identifying events in the selected phase bin.
    r_innerbg : float
        Inner background extraction radius in arcseconds.
    r_outerbg : float
        Outer background extraction radius in arcseconds.

    Returns
    -------
    tuple
        Phase-filtered data in the same format as setup().
    """
    (
        r_max, r, evtq, evtu, evtq_bg, evtu_bg,
        wt1, mu2, mu_bg, mu1, mu0,
        nbg, nbg_wt, area_ratios, times, energy
    ) = data

    mask = np.asarray(mask)

    if mask.dtype != bool or mask.shape != r.shape:
        raise ValueError("Phase mask must match the event arrays.")

    # Select aligned events
    r, evtq, evtu, wt1, mu2, mu1, mu0, times, energy = (
        arr[mask] for arr in
        (r, evtq, evtu, wt1, mu2, mu1, mu0, times, energy)
    )

    # Recalculate background quantities within the phase bin
    bg_mask = (r > r_innerbg) & (r <= r_outerbg)

    evtq_bg = evtq[bg_mask]
    evtu_bg = evtu[bg_mask]
    mu_bg = mu2[bg_mask]

    nbg = np.count_nonzero(bg_mask)
    nbg_wt = np.sum(wt1[bg_mask])

    return (
        r_max, r, evtq, evtu, evtq_bg, evtu_bg,
        wt1, mu2, mu_bg, mu1, mu0,
        nbg, nbg_wt, area_ratios, times, energy
    )

def phase_result_summary(result):
    """
    Extract Bayesian evidence and posterior summaries from
    an individual phase-bin analysis.

    Returns
    -------
    dict
        Posterior medians and asymmetric 90% credible intervals.
    """
    if np.isscalar(result):
        values = {
            "log_evidence": float(result),
            "log_evidence_err": 0.0
        }

        for name in ("q", "u", "pd"):
            values[name] = 0.0
            values[f"{name}_minus"] = 0.0
            values[f"{name}_plus"] = 0.0

        return values

    values = {
        "log_evidence": float(result.log_evidence),
        "log_evidence_err": float(result.log_evidence_err)
    }

    parameters = (
        "q", "u", "pd", "pa",
        "rotrate", "rotrate_e", "p_rate_e", "p_rate_t"
    )

    for name in parameters:

        if name not in result.posterior:
            continue

        samples = np.asarray(result.posterior[name], dtype=float)

        # Account for the 180-degree periodicity of EVPA
        if name == "pa":

            z = np.mean(np.exp(2j*np.deg2rad(samples)))

            if abs(z) < 1e-12:
                continue

            center = 0.5*np.rad2deg(np.angle(z))
            samples = center + (samples-center+90) % 180 - 90

        lo, med, hi = np.quantile(samples, [0.05, 0.5, 0.95])

        values[name] = float(
            (med+90) % 180 - 90 if name == "pa" else med
        )

        values[f"{name}_minus"] = float(med-lo)
        values[f"{name}_plus"] = float(hi-med)

    return values


def run_phase_bins(data, phases, edges, runner, outdir,
                   r_innerbg, r_outerbg):
    """
    Run a QUEEN-BEE model independently in each phase bin.

    Parameters
    ----------
    data : tuple
        Standard 16-element output of setup().
    phases : array_like
        Event phases aligned with the event arrays.
    edges : array_like
        Phase-bin boundaries.
    runner : callable
        Function that accepts selected event data and an output
        directory, and returns a model inference result.
    outdir : str or Path
        Parent output directory.
    r_innerbg, r_outerbg : float
        Background extraction radii in arcseconds.

    Returns
    -------
    list
        Summary records for the individual phase bins.
    """
    edges = phase_edges(edges=edges)
    indices = phase_bin_indices(phases, edges)

    if indices.shape != data[1].shape:
        raise ValueError("Phase and event arrays do not match.")

    root = Path(outdir)
    root.mkdir(parents=True, exist_ok=False)

    with (root / "phase_edges.json").open("w") as f:
        json.dump({
            "phase_edges": edges.tolist(),
            "credible_interval": 0.90,
            "pd_units": "fraction",
            "pa_units": "degrees",
            "phase_one_maps_to_zero": True
        }, f, indent=4)

    fields = [
        "phase_bin", "phase_min", "phase_max", "phase_center",
        "source_region_events", "background_region_events",
        "scaled_background", "status", "outdir",
        "log_evidence", "log_evidence_err"
    ]

    for name in (
        "q", "u", "pd", "pa",
        "rotrate", "rotrate_e", "p_rate_e", "p_rate_t"
    ):
        fields.extend([name, f"{name}_minus", f"{name}_plus"])

    rows = []

    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):

        selected = select_phase_data(
            data, indices == i, r_innerbg, r_outerbg
        )

        nsrc = int(np.count_nonzero(selected[1] <= selected[0][0]))
        nbg = int(selected[11])

        row = {
            "phase_bin": i+1,
            "phase_min": float(lo),
            "phase_max": float(hi),
            "phase_center": float((lo+hi)/2),
            "source_region_events": nsrc,
            "background_region_events": nbg,
            "scaled_background": float(selected[13][0]*nbg)
        }

        print(f"\nPhase bin {i+1}: {lo:.4f}-{hi:.4f}")
        print(f"Source-region events: {nsrc}")
        print(f"Background-region events: {nbg}")

        if nsrc == 0:
            row["status"] = "empty_source_region"

        else:
            bin_dir = str(root / f"phase_{i+1:03d}")

            try:
                result = runner(selected, bin_dir)
            except ValueError as error:
                print(f"Phase bin {i+1} failed: {error}")
                row["status"] = f"failed: {error}"
            else:
                row.update(phase_result_summary(result))
                row.update({
                    "status": "completed",
                    "outdir": bin_dir
                })

        rows.append(row)

        # Update the summary after each completed bin
        with (root / "phase_summary.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    return rows
