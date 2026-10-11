"""Weekly reports -> trailing seven-day mean -> the existing S and I proxies."""
from __future__ import annotations
import numpy as np
import pandas as pd

DECAY = np.exp(-1/28.)


def reconstruct(dates, weekly_counts, previous_six_reports, initial, population, *, clip=True):
    dates = pd.DatetimeIndex(dates)
    reports = np.asarray(weekly_counts, dtype=float)
    report_days = np.flatnonzero(dates.dayofweek == 6)
    if reports.shape[-1] != len(report_days):
        raise ValueError("Provide one count for each Sunday in the future window.")
    if np.any(reports < 0):
        raise ValueError("Weekly case counts must be nonnegative.")
    raw = np.zeros((*reports.shape[:-1], len(dates)))
    raw[..., report_days] = reports
    previous = np.broadcast_to(previous_six_reports, (*reports.shape[:-1], 6))
    raw_with_history = np.concatenate([previous, raw], axis=-1)
    cumulative = np.concatenate([np.zeros((*raw.shape[:-1], 1)), np.cumsum(raw_with_history, axis=-1)], axis=-1)
    smoothed = np.round((cumulative[..., 7:]-cumulative[..., :-7])/7., 2)
    fraction = smoothed / population
    susceptible = initial[0]-np.cumsum(fraction, axis=-1)
    infected = np.empty_like(fraction)
    current = np.full(reports.shape[:-1], initial[1])
    for k in range(len(dates)):
        current = DECAY*current+fraction[..., k]
        infected[..., k] = current
    unclipped = np.stack([susceptible, infected], axis=-1)
    if not clip:
        return unclipped, smoothed
    return np.clip(unclipped, [1e-6, 1e-8], [1-1e-6, 1-1e-8]), smoothed


def linear_map(dates, population):
    """Map changes in rounded daily equivalents of weekly reports to S/I paths.

    A weekly count c has daily equivalent round(c/7, 2). With fixed history,
    reconstruction is affine in these equivalents until state clipping occurs.
    """
    dates = pd.DatetimeIndex(dates)
    report_days = np.flatnonzero(dates.dayofweek == 6)
    daily = np.zeros((len(dates), len(report_days)))
    for j, start in enumerate(report_days):
        end = report_days[j+1] if j+1 < len(report_days) else len(dates)
        daily[start:end, j] = 1.
    susceptible = -np.cumsum(daily, axis=0)/population
    infected = np.empty_like(daily)
    previous = np.zeros(len(report_days))
    for k in range(len(dates)):
        previous = DECAY*previous+daily[k]/population
        infected[k] = previous
    return np.stack([susceptible, infected], axis=1).reshape(2*len(dates), -1)
