% Antenna4_8_UAV.m
% 4x8 Patch Antenna Array for UAV-mounted AERIS-10 Radar
%
% Based on Antenna16_8.m (8x16 array) — scaled down to 4 columns x 8 rows
% for airborne platform with 2km+ range requirement.
%
% Design parameters identical to AERIS-10N:
%   Frequency:  10.5 GHz
%   Substrate:  RO4350B (Er=3.48, h=0.508mm)
%   Patch size: 8.76mm x 9.545mm
%   Spacing:    lambda/2 = 14.29mm
%
% Array configurations analyzed:
%   4x8  (32 el):  0.6km range — insufficient for 2km requirement
%   8x8  (64 el):  1.1km (σ=1m²), 1.9km (σ=10m²) — RECOMMENDED
%   4x16 (64 el):  0.9km — insufficient TX power
%   8x16 (128 el): 1.8km — original AERIS-10N
%
% This file implements the 8x8 recommended configuration:
%   8 columns (azimuth, 2x ADAR1000) x 8 rows (elevation, corporate feed)
%   Total elements: 64
%   PCB size: ~114mm x 114mm

%% Physical constants and parameters
f = 10.5e9;                     % Operating frequency [Hz]
c = 3e8;                        % Speed of light [m/s]
lambda = c / f;                 % Wavelength = 28.57mm
dist_patch = lambda / 2;        % Element spacing = 14.29mm

% Patch dimensions (from AERIS-10N design, validated at 10.5 GHz)
Width_patch  = 8.76e-3;         % Patch width [m]
Length_patch  = 9.545e-3;        % Patch length [m]
feeder_width = dist_patch - Width_patch;  % Feed line width
feeder_length = 0.94e-3;        % Feed stub length [m]

% Array size — 8x8 recommended for UAV (2km range with σ>=10m²)
n_cols = 8;                     % Columns (azimuth direction, 2x ADAR1000)
n_rows = 8;                     % Rows (elevation direction, corporate feed)

% Phase increment for beam steering
delta_phy = 15;                 % Phase difference between adjacent columns [deg]

%% Substrate definition
pcbThickness = 0.508e-3;        % RO4350B thickness [m]
pcbMaterial = 'RO4350B';
pcbEpsilonR = 3.48;
pcbLossTangent = 0.003;         % Loss tangent at 10 GHz

d = dielectric(Name=pcbMaterial, EpsilonR=pcbEpsilonR, ...
               LossTangent=pcbLossTangent, Thickness=pcbThickness);

%% PCB board dimensions
% Width: 4 columns of patches with spacing
pcbWidth = 0.5*feeder_width + (feeder_width + Width_patch) * n_cols;
% Length: 8 rows of patches with spacing
pcbLength = dist_patch * n_rows;

fprintf('=== AERIS-10 UAV 4x8 Antenna Array ===\n');
fprintf('Frequency:      %.2f GHz\n', f/1e9);
fprintf('Wavelength:     %.2f mm\n', lambda*1e3);
fprintf('Element spacing: %.2f mm (lambda/2)\n', dist_patch*1e3);
fprintf('Patch size:     %.2f x %.2f mm\n', Width_patch*1e3, Length_patch*1e3);
fprintf('Array config:   %d x %d = %d elements\n', n_cols, n_rows, n_cols*n_rows);
fprintf('PCB size:       %.1f x %.1f mm\n', pcbWidth*1e3, pcbLength*1e3);
fprintf('=====================================\n');

%% Create antenna geometry
GndPlane = antenna.Rectangle('Length', pcbLength, 'Width', pcbWidth, 'Center', [0, 0]);

% First element (feeder + patch)
Rec1 = antenna.Rectangle('Length', feeder_length, 'Width', feeder_width, ...
    'Center', [-(pcbLength/2) + 0.5*dist_patch, -pcbWidth/2 + feeder_width/2]);
Rec2 = antenna.Rectangle('Length', Length_patch, 'Width', Width_patch, ...
    'Center', [-(pcbLength/2) + 0.5*dist_patch, -pcbWidth/2 + feeder_width + Width_patch/2]);

% Build array: 4 columns x 8 rows
for j = 1:n_rows
    for i = 1:n_cols
        if (i ~= 1) || (j ~= 1)
            x_pos = (j-1)*dist_patch - (pcbLength/2) + 0.5*dist_patch;
            y_pos_feed = -pcbWidth/2 + feeder_width/2 + (i-1)*dist_patch;
            y_pos_patch = -pcbWidth/2 + feeder_width + Width_patch/2 + (i-1)*dist_patch;

            Rec1 = Rec1 + antenna.Rectangle('Length', feeder_length, 'Width', feeder_width, ...
                'Center', [x_pos, y_pos_feed]);
            Rec2 = Rec2 + antenna.Rectangle('Length', Length_patch, 'Width', Width_patch, ...
                'Center', [x_pos, y_pos_patch]);
        end
    end
end

AntennaPlane = Rec1 + Rec2;

%% Create PCB stack
p = pcbStack;
p.Name = 'AERIS-10 UAV 4x8 Patch Array';
p.BoardShape = GndPlane;
p.BoardThickness = pcbThickness;
p.Layers = {AntennaPlane, d, GndPlane};

% Feed locations: 4 columns (one feed per column, at row 1)
% Each column feeds 8 series-connected patches
p.FeedDiameter = feeder_length / 4;
feedLocs = zeros(n_cols, 4);
for i = 1:n_cols
    feedLocs(i, :) = [-(pcbLength/2) + 0.5*dist_patch, ...
                      -pcbWidth/2 + feeder_length/1.4 + (i-1)*dist_patch, ...
                      1, 3];
end
p.FeedLocations = feedLocs;

% Phase progression for beam steering (per column)
p.FeedPhase = (0:n_cols-1) * delta_phy;

%% Visualization
figure(1);
show(p);
title('AERIS-10 UAV 4x8 Patch Array (10.5 GHz)');

%% Radiation pattern
fprintf('Computing radiation pattern (this may take a while)...\n');
figure(2);
pattern(p, f);
title('3D Radiation Pattern — 4x8 Array @ 10.5 GHz');

%% S-parameters (return loss)
fprintf('Computing S-parameters...\n');
freq = linspace(0.9*f, 1.1*f, 41);  % 9.45 - 11.55 GHz
figure(3);
s = sparameters(p, freq, 50);
rfplot(s);
title('S11 — 4x8 Array');
xlabel('Frequency (GHz)');
ylabel('|S11| (dB)');
grid on;

%% Impedance
figure(4);
impedance(p, freq);
title('Input Impedance — 4x8 Array');

%% E-plane and H-plane cuts
figure(5);
patternElevation(p, f, 0, 'Elevation', -90:1:90);
title('E-plane Cut (phi=0)');

figure(6);
patternAzimuth(p, f, 0, 'Azimuth', -180:1:180);
title('H-plane Cut (theta=0)');

%% Gain estimate
fprintf('\n=== Expected Performance ===\n');
fprintf('Array gain (ideal):  ~%.1f dBi\n', 10*log10(n_cols * n_rows) + 5);
fprintf('HPBW azimuth (est):  ~%.1f deg\n', 0.886 * lambda / (n_cols * dist_patch) * 180/pi);
fprintf('HPBW elevation (est): ~%.1f deg\n', 0.886 * lambda / (n_rows * dist_patch) * 180/pi);
fprintf('Beam steering:       +/- 45 deg (ADAR1000)\n');
fprintf('================================\n');
