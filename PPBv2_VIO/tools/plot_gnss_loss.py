#!/usr/bin/env python3
"""Graphs of localisation through GNSS loss: real vineyard recording and simulated drives.

    plot_gnss_loss.py --data DIR --out DIR

DIR holds <name>_fused.npz/json (field2021_fusion.py, names sift and orbslam3) and
vine_field_{gnss,live,nocam}.npz/json (PPBv2_Simulation/drive.py). Writes PNGs and a CSV.
"""
import argparse
import csv
import json
import pathlib

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK, SOFT, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
BLUE, ORANGE, AQUA, SHADE = '#257de0', '#f47230', '#00b894', '#f1f1f1'
plt.rcParams.update({'font.family': 'sans-serif', 'font.size': 11, 'text.color': INK, 'axes.labelcolor': SOFT, 'xtick.color': SOFT,
                     'ytick.color': SOFT, 'axes.edgecolor': AXIS, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': .8, 'axes.axisbelow': True, 'xtick.major.size': 0,
                     'ytick.major.size': 0, 'legend.frameon': False, 'figure.dpi': 160})
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--data', required=True); ap.add_argument('--out', required=True)
a = ap.parse_args()
D, O = pathlib.Path(a.data), pathlib.Path(a.out); O.mkdir(parents=True, exist_ok=True)


def title(fig, head, sub):
    fig.text(.015, .985, head, fontsize=14, fontweight='bold', va='top')
    fig.text(.015, .985 - .34 / fig.get_figheight(), sub, fontsize=10, color=SOFT, va='top', linespacing=1.4)


def shade(ax, windows, end):
    for s, e in windows:
        if s < end:
            ax.axvspan(s, min(e, end), color='#e2e2e2', lw=0, zorder=0)


# 1. Real recording: error against length of the GNSS loss
METHODS = (('sift', 'Simple frame-to-frame matcher', BLUE), ('orbslam3', 'ORB-SLAM3 (loses track: images 0.3 m apart)', ORANGE))
R = {n: json.loads((D / f'{n}_fused.json').read_text()) for n, _, _ in METHODS}
fig, ax = plt.subplots(figsize=(9, 5.4)); fig.subplots_adjust(top=.82, left=.1, right=.97, bottom=.12)
with open(O / 'real_vineyard_error_vs_loss.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['method', 'loss_s', 'median_m', 'p90_m', 'max_m', 'sideways_median_m', 'distance_m', 'tests'])
    for n, label, c in METHODS:
        h = R[n]['holdover']; T = np.array([int(k) for k in h]); med, p90 = (np.array([h[k][q] for k in h]) for q in ('median_m', 'p90_m'))
        ax.fill_between(T, med, p90, color=c, alpha=.15, lw=0)
        ax.plot(T, med, color=c, lw=2, marker='o', ms=7, mec='white', mew=1.5, label=label)
        for t, m in zip(T, med):
            if t in (3, 10, 30, 60):
                ax.annotate(f'{m * 100:.0f} cm' if m < 1 else f'{m:.1f} m', (t, m), xytext=(0, 9), textcoords='offset points', ha='center', fontsize=10)
        for k in h:
            w.writerow([n, k] + [round(float(h[k][q]), 4) for q in ('median_m', 'p90_m', 'max_m', 'lateral_median_m', 'distance_m')] + [h[k]['n']])
ax.set_yscale('log'); ax.set_xscale('log'); ax.set_ylim(.02, 20); ax.set_xlim(2.7, 70)
ax.set_xticks([3, 5, 10, 20, 30, 60], ['3 s', '5 s', '10 s', '20 s', '30 s', '60 s']); ax.minorticks_off()
ax.set_yticks([.03, .1, .3, 1, 3, 10], ['3 cm', '10 cm', '30 cm', '1 m', '3 m', '10 m'])
ax.set_xlabel('Length of GNSS loss'); ax.set_ylabel('Position error when GNSS returns'); ax.legend(loc='upper left')
title(fig, 'Real vineyard: cameras hold position while GNSS is lost',
      'GNSS was switched off in software at 318-339 (overlapping) points along rows 2-4 and compared with RTK.\n'
      'Line: median. Band: up to the 90th percentile. Stereo camera + GNSS in GTSAM, no IMU or wheels. Log axes.')
fig.savefig(O / 'real_vineyard_error_vs_loss.png'); plt.close(fig)

# 2. Real recording: repeated 60 s losses, map and error over time
z = np.load(D / 'sift_fused.npz'); t, est, p, cut, err = (z[k] for k in ('t', 'est', 'p', 'cut', 'err'))
m = (t >= 300) & (t <= 1207); lo = p[:, :2].min(0)
fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 8), height_ratios=[1.15, 1]); fig.subplots_adjust(top=.87, left=.09, right=.97, bottom=.07, hspace=.3)
a1.plot(*(p[m, :2] - lo).T, color=AXIS, lw=6, solid_capstyle='round', label='RTK track (reference)')
for on, c, lab in ((~cut, BLUE, 'Estimate, GNSS available'), (cut, ORANGE, 'Estimate, GNSS lost (cameras only)')):
    q = np.where((on & m)[:, None], est[:, :2] + 0, np.nan); a1.plot(*(q - lo).T, color=c, lw=2, label=lab)
a1.set_aspect('equal'); a1.set_xlabel('East (m)'); a1.set_ylabel('North (m)'); a1.legend(loc='lower left', fontsize=10)
a2.fill_between(t, 0, 1, where=cut & m, color='#e2e2e2', lw=0, step='mid', label='GNSS lost (60 s)')
a2.plot(t[m], err[m], color=BLUE, lw=2); a2.set_ylim(0, .8); a2.set_xlim(300, 1207)
a2.set_xlabel('Time in the recording (s)'); a2.set_ylabel('Position error (m)'); a2.legend(loc='upper right', fontsize=10)
o = R['sift']['outages']
title(fig, 'Real vineyard: ten 60 s GNSS losses in a row',
      f"Error stays below {np.ceil(err[cut & m].max() * 100) / 100:.2f} m (the worst is in a row-end turn), but the estimate jumps by up to "
      f"{max(o['jump_on_return_m']):.2f} m when GNSS\nreturns. GNSS switched off in software. Cameras + GNSS in GTSAM, simple matcher, past data only.")
fig.savefig(O / 'real_vineyard_60s_losses.png'); plt.close(fig)

# 3. Simulation with the recorded dropout pattern: does the robot keep driving?
fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 6.8), sharex=True); fig.subplots_adjust(top=.84, left=.09, right=.97, bottom=.08, hspace=.2)
off = json.loads((D / 'vine_field_gnss.json').read_text())['gnss_off']
for n, lab, c in (('gnss', 'GNSS only (today)', ORANGE), ('live', 'GTSAM fusion with cameras', BLUE)):
    L = np.load(D / f'vine_field_{n}.npz')['log']; v = np.hypot(np.gradient(L[:, 1], L[:, 0]), np.gradient(L[:, 2], L[:, 0]))
    a1.plot(L[:, 0], np.convolve(v, np.ones(9) / 9, 'same'), color=c, lw=2, label=lab)
shade(a1, off, 200); shade(a2, off, 200); a1.set_ylabel('Speed (m/s)'); a1.set_ylim(0, 1.45); a1.set_yticks([0, .5, 1]); a1.legend(loc='upper right', ncols=2, fontsize=10)
for n, lab, c in (('nocam', 'GTSAM fusion without cameras', AQUA), ('live', 'GTSAM fusion with cameras', BLUE)):
    q = np.load(D / f'vine_field_{n}.npz'); E, F = q['estimates'], q['log']
    a2.plot(E[:, 0], np.hypot(E[:, 1] - np.interp(E[:, 0], F[:, 0], F[:, 1]), E[:, 2] - np.interp(E[:, 0], F[:, 0], F[:, 2])) * 100, color=c, lw=1.6, label=lab)
a2.set_ylim(0, 16); a2.set_yticks([0, 5, 10, 15]); a2.set_xlim(0, 200); a2.set_xlabel('Time (s)'); a2.set_ylabel('Position error (cm)'); a2.legend(loc='upper right', ncols=2, fontsize=10)
title(fig, 'Simulated vineyard with the GNSS dropouts recorded in the field',
      'Grey: GNSS lost (timing from the 2021 recording). With GNSS only the robot stops each time; with fusion it drives on.\n'
      'Other stops are the turns at row ends. Simulated robot and sensors, assumed sensor noise.')
fig.savefig(O / 'simulated_field_dropouts.png'); plt.close(fig)
