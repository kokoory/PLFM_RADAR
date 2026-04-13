#!/usr/bin/env python3
"""
antenna_4x8_uav_pattern.py

Array pattern analysis for AERIS-10 UAV patch antenna array candidates.

Compares multiple array configurations to find the minimum array size
that achieves 2km+ detection range for UAV-mounted radar.

Generates:
  - Per-candidate: principal plane cuts, heatmap, beam steering
  - Comparison plots across all candidates
  - Radar range equation estimate for each

Usage:
  python3 antenna_4x8_uav_pattern.py
"""

import numpy as np
import matplotlib.pyplot as plt
import os

# === Physical Constants ===
c0 = 299_792_458.0
f0 = 10.5e9
lam0 = c0 / f0
k0 = 2 * np.pi / lam0

# Element spacing (lambda/2)
d_el = lam0 / 2  # 14.29 mm

# Output directory
output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'generated')
os.makedirs(output_dir, exist_ok=True)

# === Array Candidates ===
candidates = [
    {
        'name': '4x8 (32 el)',
        'M': 4, 'N': 8,
        'n_adtr': 4, 'n_adar': 1,
        'Pt_W': 4.0,
        'color': '#1f77b4',
    },
    {
        'name': '8x8 (64 el)',
        'M': 8, 'N': 8,
        'n_adtr': 8, 'n_adar': 2,
        'Pt_W': 8.0,
        'color': '#ff7f0e',
    },
    {
        'name': '4x16 (64 el)',
        'M': 4, 'N': 16,
        'n_adtr': 4, 'n_adar': 1,
        'Pt_W': 4.0,
        'color': '#2ca02c',
    },
    {
        'name': '8x16 AERIS-10N (128 el)',
        'M': 16, 'N': 8,
        'n_adtr': 16, 'n_adar': 4,
        'Pt_W': 16.0,
        'color': '#d62728',
    },
]


def element_factor(theta_rad, _phi_rad):
    return np.abs(np.cos(theta_rad))


def array_factor(theta_rad, phi_rad, y_pos, z_pos, wy, wz, theta0_rad, phi0_rad):
    ky = k0 * np.sin(theta_rad) * np.sin(phi_rad)
    kz = k0 * np.sin(theta_rad) * np.cos(phi_rad)
    ky0 = k0 * np.sin(theta0_rad) * np.sin(phi0_rad)
    kz0 = k0 * np.sin(theta0_rad) * np.cos(phi0_rad)
    Ay = np.sum(wy[:, None] * np.exp(1j * y_pos[:, None] * (ky[None, :] - ky0)), axis=0)
    Az = np.sum(wz[:, None] * np.exp(1j * z_pos[:, None] * (kz[None, :] - kz0)), axis=0)
    return Ay * Az


def make_pattern(M, N, theta0_deg=0.0, phi0_deg=0.0):
    m_idx = np.arange(M) - (M - 1) / 2
    n_idx = np.arange(N) - (N - 1) / 2
    y_pos = m_idx * d_el
    z_pos = n_idx * d_el
    wy = np.ones(M)
    wz = np.ones(N)
    th0 = np.deg2rad(theta0_deg)
    ph0 = np.deg2rad(phi0_deg)

    def cut(phi_deg, num_pts=721):
        th_deg = np.linspace(0, 90, num_pts)
        th = np.deg2rad(th_deg)
        ph = np.deg2rad(phi_deg) * np.ones_like(th)
        AF = array_factor(th, ph, y_pos, z_pos, wy, wz, th0, ph0)
        PAT = np.abs(AF) * element_factor(th, ph)
        mx = PAT.max()
        if mx > 0:
            PAT /= mx
        return th_deg, 20 * np.log10(PAT + 1e-15)

    return cut, y_pos, z_pos, wy, wz, th0, ph0


def hpbw(theta_deg, pat_db):
    p = np.argmax(pat_db)
    mask = pat_db >= (pat_db[p] - 3.0)
    idx = np.where(mask)[0]
    return float(theta_deg[idx[-1]] - theta_deg[idx[0]]) if len(idx) >= 2 else np.nan


def array_gain_dBi(M, N):
    """Realistic array gain: element gain + array factor.
    Patch element at 10.5 GHz on RO4350B: ~7 dBi (measured typ.)
    Array factor: 10*log10(M*N)
    Aperture efficiency: ~0.7 (-1.5 dB for feed network loss)
    """
    element_gain = 7.0  # dBi, single patch on RO4350B @ 10.5 GHz
    af_gain = 10 * np.log10(M * N)
    feed_loss = 1.5  # dB, corporate feed network loss
    return element_gain + af_gain - feed_loss


def radar_range(Pt_W, G_dBi, sigma_dBsm=0.0):
    Pt_dBm = 10 * np.log10(Pt_W * 1e3)
    lam_dB = 20 * np.log10(lam0)
    pulse_comp = 30.0    # LFM pulse compression gain
    coh_int = 15.0       # 32-pulse coherent integration
    num = Pt_dBm + 2 * G_dBi + sigma_dBsm + 2 * lam_dB + pulse_comp + coh_int
    den = 10 * np.log10((4 * np.pi) ** 3) + (-174) + 10 * np.log10(20e6) + 3.5 + 13
    R4_dB = num - den
    return 10 ** (R4_dB / 40)


# ========================================================================
# Analyze all candidates
# ========================================================================
print('=' * 70)
print('AERIS-10 UAV Antenna Array — Candidate Comparison')
print('=' * 70)
print(f'{"Config":<25} {"Elements":>8} {"Gain":>8} {"HPBW-E":>8} {"HPBW-H":>8} '
      f'{"Pt(W)":>7} {"Range":>8} {"ADAR":>5} {"ADTR":>5} {"PCB(mm)":>12}')
print('-' * 70)

results = []
for c in candidates:
    cut_fn, y, z, wy, wz, th0, ph0 = make_pattern(c['M'], c['N'])
    thE, patE = cut_fn(0.0)
    thH, patH = cut_fn(90.0)
    bwE = hpbw(thE, patE)
    bwH = hpbw(thH, patH)
    G = array_gain_dBi(c['M'], c['N'])
    R = radar_range(c['Pt_W'], G)
    pcb_w = c['M'] * d_el * 1e3
    pcb_l = c['N'] * d_el * 1e3

    results.append({
        **c, 'bwE': bwE, 'bwH': bwH, 'G_dBi': G, 'R_m': R,
        'thE': thE, 'patE': patE, 'thH': thH, 'patH': patH,
        'pcb_w': pcb_w, 'pcb_l': pcb_l,
    })

    tag = '>2km OK' if R >= 2000 else 'SHORT'
    print(f'{c["name"]:<25} {c["M"]*c["N"]:>8} {G:>7.1f}i {bwE:>7.1f}° {bwH:>7.1f}° '
          f'{c["Pt_W"]:>6.0f}W {R:>6.0f}m {c["n_adar"]:>5} {c["n_adtr"]:>5} '
          f'{pcb_w:.0f}x{pcb_l:.0f}')

print('-' * 70)

# ========================================================================
# Plot 1: All candidates — principal plane comparison
# ========================================================================
fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=130)

for r in results:
    axes[0].plot(r['thE'], r['patE'], linewidth=1.5, color=r['color'],
                 label=f'{r["name"]} (HPBW={r["bwE"]:.1f}°)')
    axes[1].plot(r['thH'], r['patH'], linewidth=1.5, color=r['color'],
                 label=f'{r["name"]} (HPBW={r["bwH"]:.1f}°)')

for ax, title in zip(axes, ['E-plane (phi=0)', 'H-plane (phi=90)']):
    ax.set_xlabel('Theta (deg)')
    ax.set_ylabel('Normalized Gain (dB)')
    ax.set_title(title)
    ax.set_ylim([-35, 2])
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.axhline(-3, color='gray', linestyle=':', alpha=0.5)
    ax.legend(fontsize=8)

plt.suptitle('UAV Antenna Array Candidates — Pattern Comparison', fontsize=13)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'uav_candidates_comparison.png'), bbox_inches='tight')
plt.close()

# ========================================================================
# Plot 2: Range vs array size bar chart
# ========================================================================
fig, ax = plt.subplots(figsize=(10, 5), dpi=130)
names = [r['name'] for r in results]
ranges_km = [r['R_m'] / 1e3 for r in results]
colors = [r['color'] for r in results]

bars = ax.bar(names, ranges_km, color=colors, alpha=0.8, edgecolor='black')
ax.axhline(2.0, color='red', linestyle='--', linewidth=2, label='2 km requirement')
ax.set_ylabel('Max Detection Range (km)')
ax.set_title('AERIS-10 UAV — Detection Range by Array Configuration (σ=1m²)')
ax.legend()
ax.grid(axis='y', linestyle='--', alpha=0.5)

for bar, r in zip(bars, results):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
            f'{r["R_m"]/1e3:.1f}km\n{r["G_dBi"]:.0f}dBi\n{r["n_adtr"]}xADTR',
            ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'uav_range_comparison.png'), bbox_inches='tight')
plt.close()

# ========================================================================
# Plot 3: Recommended config (8x8) — detailed analysis
# ========================================================================
rec = results[1]  # 8x8
cut_rec, y_rec, z_rec, wy_rec, wz_rec, _, _ = make_pattern(rec['M'], rec['N'])

# Heatmap
theta_grid = np.linspace(0.0, 90.0, 181)
phi_grid = np.linspace(-90.0, 90.0, 181)
TH, PH = np.meshgrid(theta_grid, phi_grid, indexing='xy')
PAT_db = np.empty_like(TH, dtype=float)

for i in range(TH.shape[0]):
    th = np.deg2rad(TH[i, :])
    ph = np.deg2rad(PH[i, :])
    AF = array_factor(th, ph, y_rec, z_rec, wy_rec, wz_rec,
                      np.deg2rad(0), np.deg2rad(0))
    EF = element_factor(th, ph)
    pat = np.abs(AF) * EF
    mx = pat.max() if pat.max() > 0 else 1.0
    PAT_db[i, :] = 20 * np.log10(pat / mx + 1e-15)

fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=130)

axes[0].imshow(PAT_db, origin='lower',
               extent=[theta_grid[0], theta_grid[-1], phi_grid[0], phi_grid[-1]],
               aspect='auto', vmin=-30, vmax=0, cmap='jet')
axes[0].set_xlabel('Theta (deg)')
axes[0].set_ylabel('Phi (deg)')
axes[0].set_title(f'8x8 Array Pattern Heatmap — {rec["G_dBi"]:.1f} dBi')

# Beam steering
scan_angles = [0, 15, 30, 45]
for sa in scan_angles:
    cut_s, _, _, _, _, _, _ = make_pattern(rec['M'], rec['N'], sa, 90.0)
    th_s, pat_s = cut_s(90.0)
    bw_s = hpbw(th_s, pat_s)
    axes[1].plot(th_s, pat_s, linewidth=1.5, label=f'Scan={sa}° (BW={bw_s:.1f}°)')

axes[1].set_xlabel('Theta (deg)')
axes[1].set_ylabel('Normalized Gain (dB)')
axes[1].set_title('8x8 Beam Steering (H-plane, ADAR1000)')
axes[1].set_ylim([-30, 2])
axes[1].grid(True, linestyle='--', alpha=0.5)
axes[1].legend(fontsize=8)

plt.suptitle(f'Recommended: 8x8 Array — Range {rec["R_m"]/1e3:.1f}km, '
             f'{rec["n_adar"]}x ADAR1000, {rec["n_adtr"]}x ADTR1107', fontsize=13)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, '8x8_recommended_detail.png'), bbox_inches='tight')
plt.close()

# ========================================================================
# Summary
# ========================================================================
print()
print('=== RECOMMENDATION ===')
best = [r for r in results if r['R_m'] >= 2000]
if best:
    b = min(best, key=lambda x: x['M'] * x['N'])
    print(f'Minimum array for 2km+: {b["name"]}')
    print(f'  Array gain:    {b["G_dBi"]:.1f} dBi')
    print(f'  TX power:      {b["Pt_W"]:.0f}W ({b["n_adtr"]}x ADTR1107)')
    print(f'  Beam control:  {b["n_adar"]}x ADAR1000')
    print(f'  Max range:     {b["R_m"]:.0f}m ({b["R_m"]/1e3:.1f}km)')
    print(f'  PCB size:      {b["pcb_w"]:.0f} x {b["pcb_l"]:.0f} mm')
    print(f'  HPBW E-plane:  {b["bwE"]:.1f}°')
    print(f'  HPBW H-plane:  {b["bwH"]:.1f}°')
    # Weight and size estimate
    pcb_area_cm2 = b['pcb_w'] * b['pcb_l'] / 100  # mm^2 -> cm^2
    pcb_weight_g = pcb_area_cm2 * 0.508 * 2.1 * 0.1  # RO4350B: 2.1 g/cm^3, 0.508mm thick + copper
    smp_weight_g = b['n_adtr'] * 2.5  # SMP connectors ~2.5g each
    print(f'\n  --- Physical Estimate ---')
    print(f'  Antenna PCB weight: ~{pcb_weight_g + smp_weight_g:.0f}g')
    print(f'  Main board (est):   ~120g (100x80mm, 6-layer)')
    print(f'  Heatsink+enclosure: ~80g')
    print(f'  Cables/connectors:  ~20g')
    print(f'  TOTAL SYSTEM:       ~{pcb_weight_g + smp_weight_g + 120 + 80 + 20:.0f}g')
    print(f'  System envelope:    {max(b["pcb_w"], 100):.0f} x {max(b["pcb_l"], 80):.0f} x 30 mm')
else:
    print('No candidate meets 2km requirement with σ=1m².')
    print('Options: add external PA, increase integration, or accept for σ>1m² targets.')
    # Show range for different target RCS
    print('\n  Range by target RCS (8x8 config):')
    r8x8 = results[1]
    for sigma_label, sigma_db in [('Drone 0.1m²', -10), ('Person 1m²', 0),
                                   ('Car 10m²', 10), ('Building 100m²', 20)]:
        R = radar_range(r8x8['Pt_W'], r8x8['G_dBi'], sigma_db)
        tag = ' <<< OK' if R >= 2000 else ''
        print(f'    {sigma_label:<18}: {R:.0f}m ({R/1e3:.1f}km){tag}')
print()

print(f'Plots saved to {output_dir}/')
print('  uav_candidates_comparison.png  — all candidates pattern overlay')
print('  uav_range_comparison.png       — range bar chart')
print('  8x8_recommended_detail.png     — 8x8 heatmap + beam steering')
