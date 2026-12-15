"""Integrator and phenotype extraction for the ORd virtual cardiomyocyte."""
from __future__ import annotations

import numpy as np
from numba import njit

from ord import rhs, initial_state, make_params, PARAM_DEFAULT, N_PARAMS


@njit(cache=True)
def integrate(state0, p, n_beats, cl_ms, dt, stimulus_ms, sample_dt):
    """Forward-Euler integration of ORd with periodic stimuli.

    p[16] = stimulus amplitude (uA/uF), p[17] = duration, p[18] = time offset.
    Returns (t, V, cai, cass, cajsr) sampled every `sample_dt` ms for the LAST beat.
    """
    beat_steps = int(round(cl_ms / dt))
    n_steps = n_beats * beat_steps
    sample_every = int(round(sample_dt / dt))
    n_samp = (beat_steps - 1) // sample_every + 1
    t_out = np.empty(n_samp)
    v_out = np.empty(n_samp)
    cai_out = np.empty(n_samp)
    cass_out = np.empty(n_samp)
    cajsr_out = np.empty(n_samp)
    x = state0.copy()
    p_local = p.copy()
    p_local[17] = stimulus_ms
    p_local[18] = 0.0
    k = 0
    beat_start_step = (n_beats - 1) * beat_steps
    for step in range(n_steps):
        pos = step % beat_steps
        dx = rhs(x, pos * dt, p_local)
        x = x + dt * dx
        if not np.isfinite(x[0]) or abs(x[0]) > 1e3 or not np.isfinite(x[5]) or x[5] < 0.0:
            for j in range(k, n_samp):
                t_out[j] = np.nan; v_out[j] = np.nan; cai_out[j] = np.nan
                cass_out[j] = np.nan; cajsr_out[j] = np.nan
            return t_out, v_out, cai_out, cass_out, cajsr_out
        if step >= beat_start_step and (step - beat_start_step) % sample_every == 0:
            t_out[k] = (step - beat_start_step) * dt
            v_out[k] = x[0]; cai_out[k] = x[5]; cass_out[k] = x[6]; cajsr_out[k] = x[8]
            k += 1
    if k < n_samp:
        t_out[k:] = np.nan; v_out[k:] = np.nan; cai_out[k:] = np.nan; cass_out[k:] = np.nan; cajsr_out[k:] = np.nan
    return t_out, v_out, cai_out, cass_out, cajsr_out


def run(model_params=None, n_beats=3, cl_ms=1000.0, dt=0.005, stimulus_ms=0.5, sample_dt=1.0,
        state0=None, stim_amp=-80.0):
    p = make_params() if model_params is None else model_params.copy()
    p[16] = stim_amp if p[16] == 0.0 else p[16]
    p[17] = stimulus_ms
    p[18] = 0.0
    s0 = initial_state() if state0 is None else state0
    t, V, cai, cass, cajsr = integrate(s0, p, n_beats, cl_ms, dt, stimulus_ms, sample_dt)
    return {"t": t, "V": V, "cai": cai, "cass": cass, "cajsr": cajsr}


# ----------------------------------------------------------------------------
# Phenotype extraction
# ----------------------------------------------------------------------------
def _rest(V):
    """Diastolic potential: median of the last 150 ms of the trace."""
    V = np.asarray(V, float)
    n = max(5, min(len(V) - 1, 150))
    return float(np.median(V[-n:]))


def apd_at(V, t, frac):
    """Action potential duration at `frac` repolarisation (e.g. 0.9)."""
    V = np.asarray(V, float)
    if not np.all(np.isfinite(V)):
        return np.nan
    vmax = float(np.max(V))
    rest = _rest(V)
    dv = np.diff(V)
    up = int(np.argmax(dv))
    if dv[up] < 5.0:
        return np.nan
    # AP onset: last sample before the upstroke below rest + 10% of amplitude
    start = up
    while start > 0 and V[start] > rest + 0.1 * (vmax - rest):
        start -= 1
    thr = vmax - frac * (vmax - rest)
    ipk = int(np.argmax(V))
    after = np.where(V[ipk:] <= thr)[0]
    if len(after) == 0:
        return np.nan
    end = ipk + int(after[0])
    return float(t[end] - t[start])


def apd90(V, t):
    return apd_at(V, t, 0.9)


def apd50(V, t):
    return apd_at(V, t, 0.5)


def resting_potential(V):
    V = np.asarray(V, float)
    if not np.all(np.isfinite(V)):
        return np.nan
    return _rest(V)


def peak_voltage(V):
    V = np.asarray(V, float)
    if not np.all(np.isfinite(V)):
        return np.nan
    return float(np.max(V))


def detect_eads(V, t, after_ms=100.0):
    """Detect early afterdepolarisations (EADs): secondary depolarising waves during
    phase 2/3 after the main upstroke.  An EAD is counted when V, after having
    repolarised by at least 5 mV from its peak, rises again by >= 2 mV while still
    depolarised (V > -60 mV).  Returns count and the largest EAD amplitude."""
    V = np.asarray(V, float)
    if not np.all(np.isfinite(V)):
        return {"n_ead": 0, "ead_amplitude": 0.0, "ead_vmax": float("nan")}
    dv = np.diff(V)
    up = int(np.argmax(dv))
    vmax = float(np.max(V))
    rest = _rest(V)
    dt = float(t[1] - t[0])
    i0 = min(up + int(after_ms / dt), max(0, len(V) - 3))
    seg = V[i0:]
    if len(seg) < 7:
        return {"n_ead": 0, "ead_amplitude": 0.0, "ead_vmax": float("nan")}
    n_ead = 0
    amp_total = 0.0
    ead_vmax = float("nan")
    trough = seg[0]
    trough_i = 0
    have_declined = False
    state = 0  # 0 = seeking trough, 1 = in rising wave
    for i in range(1, len(seg)):
        v = seg[i]
        if state == 0:
            if v < trough:
                trough = v; trough_i = i
            if trough < vmax - 5.0:
                have_declined = True
            if have_declined and v - trough >= 2.0 and trough > -60.0:
                state = 1
                peak = v
        else:
            if v > peak:
                peak = v
            if peak - v >= 0.5 or i == len(seg) - 1:
                amp = peak - trough
                if amp >= 2.0:
                    n_ead += 1
                    amp_total = max(amp_total, float(amp))
                    if not np.isfinite(ead_vmax) or peak > ead_vmax:
                        ead_vmax = float(peak)
                state = 0
                trough = v; trough_i = i
                have_declined = peak < vmax - 5.0
    return {"n_ead": int(n_ead), "ead_amplitude": float(amp_total), "ead_vmax": ead_vmax}


def ca_transient_amplitude(cai):
    cai = np.asarray(cai, float)
    if not np.all(np.isfinite(cai)):
        return np.nan
    n = max(5, min(len(cai) - 1, 150))
    rest = float(np.mean(cai[-n:]))
    return float(np.max(cai) - rest)


def triangulation(V, t):
    a90 = apd_at(V, t, 0.9)
    a30 = apd_at(V, t, 0.3)
    return float(a90 - a30) if np.isfinite(a90) and np.isfinite(a30) else np.nan


def phenotypes(V, t, cai=None, cajsr=None):
    V = np.asarray(V, float)
    p = {
        "apd90": apd90(V, t), "apd50": apd50(V, t), "apd30": apd_at(V, t, 0.3),
        "rmp": resting_potential(V), "vpeak": peak_voltage(V),
        "triangulation": triangulation(V, t),
    }
    p.update(detect_eads(V, t))
    if cai is not None:
        p["ca_amp"] = ca_transient_amplitude(cai)
    if cajsr is not None:
        cajsr = np.asarray(cajsr, float)
        p["sr_ca_max"] = float(np.nanmax(cajsr)) if len(cajsr) else np.nan
    return p
