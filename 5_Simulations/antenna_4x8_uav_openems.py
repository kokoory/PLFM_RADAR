#!/usr/bin/env python3
"""
antenna_4x8_uav_openems.py

Full-wave electromagnetic simulation of the AERIS-10 UAV 4x8 patch antenna
using OpenEMS (open-source FDTD solver).

Based on:
  - 5_Simulations/Antenna/openems_quartz_slotted_wg_10p5GHz.py (OpenEMS reference)
  - 5_Simulations/Matlab/Antenna16_8.m (patch dimensions)
  - PCBWay_Impedance_Note_RO4350B_h0p102mm.pdf (substrate specs)

Prerequisites:
  pip install CSXCAD openEMS

Usage:
  python3 antenna_4x8_uav_openems.py

Generates:
  - S11 return loss plot
  - Far-field radiation pattern
  - Input impedance (Z11)
  - VSWR plot
"""

import os
import sys
import numpy as np

try:
    import CSXCAD
    from CSXCAD import ContinuousStructure
    from openEMS import openEMS
    from openEMS.physical_constants import C0, EPS0, MUE0
except ImportError:
    print('ERROR: OpenEMS/CSXCAD not installed.')
    print('Install with: pip install CSXCAD openEMS')
    print('Or: conda install -c conda-forge openems csxcad')
    sys.exit(1)

# === Output directory ===
sim_path = os.path.join(os.path.dirname(__file__), 'generated', 'sim_4x8_uav')
os.makedirs(sim_path, exist_ok=True)

# ==========================================================================
# Design Parameters (from AERIS-10 validated design)
# ==========================================================================
f0 = 10.5e9                    # Center frequency [Hz]
fc = 2.0e9                     # Bandwidth for simulation [Hz]
lam0 = C0 / f0                 # Wavelength = 28.57 mm

# Patch dimensions (from Antenna16_8.m, validated at 10.5 GHz on RO4350B)
patch_W = 8.76e-3              # Patch width [m] (radiating edge)
patch_L = 9.545e-3             # Patch length [m] (resonant dimension)
feed_w = 0.94e-3               # Feed stub width [m]
feed_inset = 2.5e-3            # Feed inset depth for 50 Ohm match [m]

# Substrate: RO4350B
sub_h = 0.508e-3               # Substrate thickness [m]
sub_er = 3.48                  # Dielectric constant
sub_tand = 0.003               # Loss tangent at 10 GHz
cu_t = 35e-6                   # Copper thickness [m]

# Array configuration
n_cols = 4                     # Azimuth (phase-shifted)
n_rows = 8                     # Elevation (series-fed)
dx = lam0 / 2                  # Element spacing [m] = 14.29 mm
dy = lam0 / 2                  # Element spacing [m] = 14.29 mm

# Derived dimensions
array_W = n_cols * dx           # Array width  = 57.1 mm
array_L = n_rows * dy           # Array length = 114.3 mm
gnd_margin = 5e-3              # Ground plane margin beyond array
sub_W = array_W + 2 * gnd_margin
sub_L = array_L + 2 * gnd_margin

# Simulation domain
sim_margin = lam0 / 4          # PML margin
mesh_res = lam0 / 20           # Mesh resolution (~1.4 mm)
mesh_res_sub = sub_h / 4       # Fine mesh in substrate

print('=== AERIS-10 UAV 4x8 Patch Array — OpenEMS Simulation ===')
print(f'Frequency:       {f0/1e9:.1f} GHz')
print(f'Patch:           {patch_W*1e3:.2f} x {patch_L*1e3:.3f} mm')
print(f'Substrate:       RO4350B, Er={sub_er}, h={sub_h*1e3:.3f} mm')
print(f'Array:           {n_cols} x {n_rows} = {n_cols*n_rows} elements')
print(f'Array size:      {array_W*1e3:.1f} x {array_L*1e3:.1f} mm')
print(f'Substrate size:  {sub_W*1e3:.1f} x {sub_L*1e3:.1f} mm')
print(f'Mesh resolution: {mesh_res*1e3:.2f} mm')
print(f'Sim directory:   {sim_path}')
print()

# ==========================================================================
# Setup FDTD simulation
# ==========================================================================
FDTD = openEMS(NrTS=60000, EndCriteria=1e-5)
FDTD.SetGaussExcite(f0, fc)
FDTD.SetBoundaryCond(['PML_8'] * 6)

CSX = ContinuousStructure()
FDTD.SetCSX(CSX)

# ==========================================================================
# Materials
# ==========================================================================
copper = CSX.AddMetal('copper')
substrate = CSX.AddMaterial('RO4350B', epsilon=sub_er, kappa=sub_tand * 2 * np.pi * f0 * EPS0 * sub_er)

# ==========================================================================
# Ground plane
# ==========================================================================
gnd_start = [-sub_W/2, -sub_L/2, 0]
gnd_stop = [sub_W/2, sub_L/2, 0]
copper.AddBox(gnd_start, gnd_stop, priority=1)

# ==========================================================================
# Substrate
# ==========================================================================
sub_start = [-sub_W/2, -sub_L/2, 0]
sub_stop = [sub_W/2, sub_L/2, sub_h]
substrate.AddBox(sub_start, sub_stop, priority=0)

# ==========================================================================
# Patch elements (4 columns x 8 rows)
# ==========================================================================
feed_ports = []
port_idx = 0

for col in range(n_cols):
    for row in range(n_rows):
        # Patch center position
        cx = (col - (n_cols - 1) / 2) * dx
        cy = (row - (n_rows - 1) / 2) * dy

        # Patch rectangle on top of substrate
        p_start = [cx - patch_W/2, cy - patch_L/2, sub_h]
        p_stop = [cx + patch_W/2, cy + patch_L/2, sub_h]
        copper.AddBox(p_start, p_stop, priority=10)

        # Feed stub (microstrip line from edge)
        f_start = [cx - feed_w/2, cy - patch_L/2 - feed_inset, sub_h]
        f_stop = [cx + feed_w/2, cy - patch_L/2, sub_h]
        copper.AddBox(f_start, f_stop, priority=10)

    # Add excitation port at the first row of each column
    # (probe feed from ground to patch through substrate)
    cx = (col - (n_cols - 1) / 2) * dx
    cy = (0 - (n_rows - 1) / 2) * dy  # Row 0

    port_start = [cx, cy - patch_L/2 + feed_inset, 0]
    port_stop = [cx, cy - patch_L/2 + feed_inset, sub_h]

    port = FDTD.AddLumpedPort(port_idx + 1, 50.0, port_start, port_stop,
                               'z', excite=1.0 if col == 0 else 0.0)
    feed_ports.append(port)
    port_idx += 1

print(f'Created {n_cols * n_rows} patch elements')
print(f'Created {len(feed_ports)} excitation ports')

# ==========================================================================
# NF2FF box for far-field calculation
# ==========================================================================
nf2ff = FDTD.CreateNF2FFBox()

# ==========================================================================
# Mesh generation
# ==========================================================================
mesh = CSX.GetGrid()
mesh.SetDeltaUnit(1e-3)  # All mesh in mm

# Automatic mesh with substrate refinement
mesh.SmoothMeshLines('x', mesh_res * 1e3)
mesh.SmoothMeshLines('y', mesh_res * 1e3)

# Z-direction: fine mesh in substrate, coarser in air
z_lines = [0, sub_h * 1e3 / 4, sub_h * 1e3 / 2, 3 * sub_h * 1e3 / 4, sub_h * 1e3]
for z in z_lines:
    mesh.AddLine('z', z)
mesh.SmoothMeshLines('z', mesh_res * 1e3)

# Simulation boundary
sim_box = [sub_W/2 + sim_margin, sub_L/2 + sim_margin, sub_h + sim_margin]
mesh.AddLine('x', [-sim_box[0] * 1e3, sim_box[0] * 1e3])
mesh.AddLine('y', [-sim_box[1] * 1e3, sim_box[1] * 1e3])
mesh.AddLine('z', [-sim_margin * 1e3, sim_box[2] * 1e3])
mesh.SmoothMeshLines('x', mesh_res * 1e3)
mesh.SmoothMeshLines('y', mesh_res * 1e3)
mesh.SmoothMeshLines('z', mesh_res * 1e3)

# ==========================================================================
# Write and run simulation
# ==========================================================================
CSX.Write2XML(os.path.join(sim_path, 'antenna_4x8.xml'))

print('\nSimulation setup complete.')
print(f'XML written to: {sim_path}/antenna_4x8.xml')
print()
print('To run the simulation:')
print(f'  cd {sim_path}')
print(f'  openEMS antenna_4x8.xml')
print()
print('Or run from Python:')
print(f'  FDTD.Run(sim_path, verbose=3)')
print()

# Uncomment to run simulation directly:
# FDTD.Run(sim_path, verbose=3)

# ==========================================================================
# Post-processing (run after simulation completes)
# ==========================================================================
print('=== Post-processing Script ===')
print('After simulation completes, uncomment the post-processing section')
print('to generate S11, impedance, VSWR, and far-field plots.')
print()

post_script = '''
# === Post-processing (uncomment after simulation) ===
import matplotlib.pyplot as plt

f = np.linspace(max(1e6, f0-fc), f0+fc, 501)

# S-parameters
for i, port in enumerate(feed_ports):
    port.CalcPort(sim_path, f)

# S11 of port 1
s11 = feed_ports[0].uf_ref / feed_ports[0].uf_inc
s11_dB = 20 * np.log10(np.abs(s11))

fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=130)

# S11
axes[0,0].plot(f/1e9, s11_dB, linewidth=1.5)
axes[0,0].set_xlabel('Frequency (GHz)')
axes[0,0].set_ylabel('|S11| (dB)')
axes[0,0].set_title('Return Loss')
axes[0,0].set_ylim([-30, 0])
axes[0,0].grid(True, linestyle='--', alpha=0.5)
axes[0,0].axhline(-10, color='r', linestyle=':', alpha=0.5, label='-10 dB')
axes[0,0].legend()

# Impedance
Zin = feed_ports[0].uf_tot / feed_ports[0].if_tot
axes[0,1].plot(f/1e9, np.real(Zin), linewidth=1.5, label='Re(Z)')
axes[0,1].plot(f/1e9, np.imag(Zin), linewidth=1.5, label='Im(Z)')
axes[0,1].set_xlabel('Frequency (GHz)')
axes[0,1].set_ylabel('Impedance (Ohm)')
axes[0,1].set_title('Input Impedance')
axes[0,1].grid(True, linestyle='--', alpha=0.5)
axes[0,1].axhline(50, color='r', linestyle=':', alpha=0.5)
axes[0,1].legend()

# VSWR
gamma = np.abs(s11)
vswr = (1 + gamma) / (1 - gamma + 1e-15)
axes[1,0].plot(f/1e9, vswr, linewidth=1.5)
axes[1,0].set_xlabel('Frequency (GHz)')
axes[1,0].set_ylabel('VSWR')
axes[1,0].set_title('VSWR')
axes[1,0].set_ylim([1, 5])
axes[1,0].grid(True, linestyle='--', alpha=0.5)
axes[1,0].axhline(2.0, color='r', linestyle=':', alpha=0.5, label='VSWR=2')
axes[1,0].legend()

# Far-field at f0
nf2ff_res = nf2ff.CalcNF2FF(sim_path, f0, theta=np.arange(-90, 91, 1), phi=[0, 90])
axes[1,1].plot(np.arange(-90, 91, 1),
               10*np.log10(nf2ff_res.Dmax * nf2ff_res.E_norm[0]/nf2ff_res.E_norm[0].max() + 1e-15),
               linewidth=1.5, label='E-plane')
axes[1,1].set_xlabel('Theta (deg)')
axes[1,1].set_ylabel('Directivity (dBi)')
axes[1,1].set_title(f'Far-field Pattern @ {f0/1e9:.1f} GHz')
axes[1,1].grid(True, linestyle='--', alpha=0.5)
axes[1,1].legend()

plt.suptitle('AERIS-10 UAV 4x8 Patch Array — OpenEMS Results', fontsize=13)
plt.tight_layout()
plt.savefig(os.path.join(sim_path, '4x8_uav_openems_results.png'), bbox_inches='tight')
plt.show()

print(f'Max directivity: {10*np.log10(nf2ff_res.Dmax):.1f} dBi')
'''

# Write post-processing script
with open(os.path.join(sim_path, 'post_process.py'), 'w') as fout:
    fout.write('#!/usr/bin/env python3\n')
    fout.write('# Auto-generated post-processing for 4x8 UAV antenna\n')
    fout.write(f'# Run after OpenEMS simulation completes in {sim_path}\n\n')
    fout.write('import numpy as np\n')
    fout.write(f'f0 = {f0}\n')
    fout.write(f'fc = {fc}\n')
    fout.write(f'sim_path = "{sim_path}"\n')
    fout.write(post_script)

print(f'Post-processing script written to: {sim_path}/post_process.py')
