"""Single calendar-day resampling schedule shared by Figures 3, 5, 9 and 10."""
from pathlib import Path
import csv
import hashlib
import numpy as np

ROOT = Path(__file__).resolve().parent
DATES = tuple(f"2024{month:02d}14" for month in range(1,13))
STARTS = tuple(day+hour for day in DATES for hour in ('00','14'))
SEED = 20261209
REPS = 10_000
SCHEDULE = ROOT/'metadata/date_draws.csv'
if hashlib.sha256(SCHEDULE.read_bytes()).hexdigest() != '5183e325bc6325bc3032f3988a466211c62231114f768a9ce3c52c8210fca5ca':
    raise ValueError('Invalid Figure 5 bootstrap index')
DRAWS = np.loadtxt(SCHEDULE, dtype=np.int64, delimiter=',', skiprows=1) - 1
np.testing.assert_array_equal(DRAWS, np.random.Generator(np.random.PCG64(SEED)).integers(0,12,size=(REPS,12)))
COUNTS = np.stack([np.bincount(row,minlength=12) for row in DRAWS])
START_DRAWS = (DRAWS[:,:,None]*2+np.array([0,1])).reshape(REPS,24)


def mean_ci(values, axis=0):
    """One score per date, or two equally weighted starts per date, sorted chronologically."""
    x=np.moveaxis(np.asarray(values,dtype=np.float64),axis,0)
    if x.shape[0] not in (12,24) or not np.isfinite(x).all():
        raise ValueError('Date sampling requires complete, finite records')
    date_means=x.reshape(12,-1,*x.shape[1:]).mean(axis=1)
    draws=(COUNTS @ date_means.reshape(12,-1)/12).reshape(REPS,*x.shape[1:])
    lo,hi=np.quantile(draws,[.025,.975],axis=0,method='linear')
    return x.mean(axis=0),lo,hi


def median_ci(values):
    """Median across the 24 starts. Both starts on a resampled date travel together."""
    x=np.asarray(values,dtype=np.float64)
    if len(x)!=24 or not np.isfinite(x).all():
        raise ValueError('Expected all 24 starts')
    samples=np.median(x[START_DRAWS],axis=1)
    lo,hi=np.quantile(samples,[.025,.975],axis=0,method='linear')
    return np.median(x,axis=0),lo,hi


def save_rows(path, rows):
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
