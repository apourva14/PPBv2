#!/usr/bin/env python3
"""GNSS dropouts of a real field recording, as drive.py --gnss-off windows.

    field_gnss.py GPS.csv --start 300 --length 400

GPS.csv is the 2021-10-19 vineyard recording (10 Hz; first column: time in ns). Its gaps
are taken as lost GNSS: in 27 of the 28 the robot drove at full speed up to the last fix,
then stood still until fixes came back. The log has no fix-quality column, so whether the
receiver was float, single or silent is not known. --start is the second of the recording
that becomes simulated second 0.
"""
import argparse

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("csv"); ap.add_argument("--start", type=float, default=0.0)
ap.add_argument("--length", type=float, default=1e9); ap.add_argument("--min-gap", type=float, default=0.15)
a = ap.parse_args()
t = np.loadtxt(a.csv, delimiter=",", usecols=0)
t = (t - t[0]) * 1e-9 - a.start
k = np.flatnonzero(np.diff(t) > a.min_gap)
print(",".join(f"{t[i]:.1f}-{t[i + 1]:.1f}" for i in k if t[i] >= 0 and t[i] < a.length))
