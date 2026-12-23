"""Lot sizes of the open data set (doi 10.5281/zenodo.18229759, CC BY 4.0) for the scenario bank. Usage: p8_sizes.py <Q.csv exported by export_open_data.ps1>"""
import sys, numpy as np, pandas as pd
from common import CACHE
(CACHE/'p8').mkdir(exist_ok=True); n = pd.read_csv(sys.argv[1]).Q.values.astype(np.int64); np.save(CACHE/'p8'/'sizes_bologna.npy', n); print(len(n), 'lots')
