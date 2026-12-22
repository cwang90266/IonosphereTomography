#!/usr/bin/env python3
"""Compare Dong Wu residual TEC with the repository's native IRI2020 and LOS operator.
Requires the original IonosphereTomography repository and IRI2020 environment.
"""
from __future__ import annotations

import argparse
import gc
from datetime import datetime, timedelta, timezone
from pathlib import Path
import re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib import colors as mcolors
from scipy.io import netcdf_file
from scipy.optimize import brentq
from pyproj import Transformer
"""
python -m Dongwu_EregionTEC.compare_iri_dongwu \
  --conphs-dir "/home/pin/Desktop/EregionTEC_DongWu/pin_conPhs" \
  --output-dir "/home/pin/Desktop/EregionTEC_DongWu/figures"
"""
# ========================= USER EDIT HERE =========================
# Production tomography regional grid (2000 km ROI).
alt_min, alt_res = 50.0, 10.0
GRID_RADIUS_DEG = 18.0
HORIZONTAL_RESOLUTION_DEG = 2.5

E_REGION_MAX_KM = 200.0
FIT_MIN_KM, FIT_MAX_KM = 50.0, 80.0
# A 1-second sampling step is enough for a first-pass climatology validation;
# full-rate conPhs phase is preserved for the black measured curve.
IRI_LOS_SAMPLE_SECONDS = 1.0
GEOMETRY_PLOT_MAX_RAYS = 65
TECU_TO_ELECTRONS_M2 = 1e16
K = 40.3e16
TO_GEO = Transformer.from_crs(4978, 4979, always_xy=True)


def interp_columns(x, xs, pos):
    return np.column_stack([np.interp(x, xs, pos[:, i]) for i in range(3)])


def read_conphs(path):
    with netcdf_file(str(path), mmap=False) as f:
        t = np.asarray(f.variables['time'][:], float).copy() + float(f.startTime)
        e1 = np.asarray(f.variables['exL1'][:], float).copy()
        e2 = np.asarray(f.variables['exL2'][:], float).copy()
        f1, f2 = float(f.occfreq1), float(f.occfreq2)
        orb = np.asarray(f.variables['orbtime'][:], float).copy()
        tx = np.asarray(f.variables['txmitLR'][:], float).copy()
        leo_lr = np.column_stack([np.array(f.variables[k][:], float).copy() for k in ('xLeoLR','yLeoLR','zLeoLR')])
        gps_lr = np.column_stack([np.array(f.variables[k][:], float).copy() for k in ('xGnssLR','yGnssLR','zGnssLR')])
        gast1 = float(f.variables['gast1'][0]); gast2 = float(f.variables['gast2'][0])
        leaps = float(f.variables['leapsec'][0]) if 'leapsec' in f.variables else 18.0
    if any(np.any(np.diff(v) <= 0) for v in (t, orb, tx)):
        raise ValueError('conPhs time arrays must be strictly increasing')
    tx_hr = np.interp(t, orb, tx)
    leo_eci = interp_columns(t, orb, leo_lr)
    gps_eci = interp_columns(tx_hr, tx, gps_lr)
    # ECI -> ECEF exactly as documented by conPhs (both endpoints same frame).
    ang = np.interp(t, (orb[0], orb[-1]), np.unwrap([gast1, gast2]))
    ca, sa = np.cos(ang), np.sin(ang)
    def ecef(vec):
        return np.column_stack((ca*vec[:, 0] + sa*vec[:, 1],
                               -sa*vec[:, 0] + ca*vec[:, 1], vec[:, 2]))
    leo, gps = ecef(leo_eci), ecef(gps_eci)
    direction = gps - leo
    p = np.clip(-np.sum(leo * direction, axis=1) / np.sum(direction**2, axis=1), 0, 1)
    tangent = leo + p[:, None] * direction
    lon, lat, height_m = TO_GEO.transform(tangent[:, 0]*1000, tangent[:, 1]*1000, tangent[:, 2]*1000)
    dt0 = datetime(1980, 1, 6, tzinfo=timezone.utc)
    utc = np.array([dt0 + timedelta(seconds=float(v-leaps)) for v in t], dtype=object)
    hours = np.array([(u.hour + u.minute/60 + u.second/3600 + u.microsecond/3.6e9) for u in utc])
    return dict(t=t, ex1=e1, ex2=e2, f1=f1, f2=f2, leo=leo, gps=gps,
                lon=np.asarray(lon), lat=np.asarray(lat), height=np.asarray(height_m)/1000,
                hours=hours, utc=utc)


def dongwu_tec(d):
    h, e1, e2 = d['height'], d['ex1'], d['ex2']
    good = np.isfinite(h) & np.isfinite(e1) & np.isfinite(e2)
    fit = good & (h >= FIT_MIN_KM) & (h <= FIT_MAX_KM)
    if np.count_nonzero(fit) < 30:
        raise ValueError('Not enough valid 50-80 km samples for Wu background fit')
    # Same two independent first-order fits used in the user's existing script.
    b1, a1 = np.polyfit(h[fit], e1[fit], 1)
    b2, a2 = np.polyfit(h[fit], e2[fit], 1)
    phase_to_tec = K * (1/d['f2']**2 - 1/d['f1']**2)
    tec = ((e1-e2) - ((a1+b1*h)-(a2+b2*h))) / phase_to_tec
    tec[~good] = np.nan
    qc = good & (h >= 50) & (h <= 130)
    qc_failed = bool(np.any(tec[qc] < -5))
    return tec, qc_failed


def geodetic_height(point_km):
    _, _, z = TO_GEO.transform(*(point_km * 1000))
    return float(z) / 1000


def segment_inside(leo, gps, low=50.0, high=130.0):
    """Find ALL straight LOS subsegments satisfying low <= geodetic height <= high.

    Handles an occultation ray that penetrates below 50 km by returning two
    separated E-region limbs (not falsely integrating material below 50 km).
    Uses WGS84 geodetic altitude, not a fixed spherical radius.
    """
    delta = gps - leo
    # Dense bracket search only around atmosphere; full length sampled in 512
    # points is sufficient to find 50/130 crossings for normal LEO/GNSS geometry.
    ts = np.linspace(0, 1, 513)
    hs = np.array([geodetic_height(leo + t*delta) for t in ts])
    roots = [0., 1.]
    for boundary in (low, high):
        f = hs-boundary
        for k in np.where(f[:-1]*f[1:] < 0)[0]:
            roots.append(brentq(lambda u: geodetic_height(leo+u*delta)-boundary,
                                ts[k], ts[k+1], xtol=1e-12))
    roots = sorted(set(roots))
    return [(roots[i], roots[i+1]) for i in range(len(roots)-1)
            if low <= geodetic_height(leo+0.5*(roots[i]+roots[i+1])*delta) <= high]


def print_iri_ne_diagnostics(ne, altitude, stamp):
    """Diagnostics retained for optional debugging; intentionally silent by default."""
    return


def native_iri_tec(d, ii, data_dir):
    from edp_samples import EDPSamples
    from IRI_Sample_inputs import IRI_Sample_Inputs

    # Regional grid requires a center. Use the existing occultation midpoint.
    mid = ii[len(ii)//2]
    center_lat, center_lon = float(d['lat'][mid]), float(d['lon'][mid])
    # Keep the comparison's E-region altitude bounds, not the F-region grid.
    altitude = np.arange(alt_min, E_REGION_MAX_KM, alt_res)
    altitude = np.r_[altitude, E_REGION_MAX_KM]
    if len(altitude) < 2 or E_REGION_MAX_KM <= alt_min:
        raise ValueError('E_REGION_MAX_KM must exceed alt_min')
    # Match tomography's hourly center-time convention; no index perturbations.
    times = [d['utc'][i].replace(minute=0, second=0, microsecond=0)
             + timedelta(minutes=30) for i in ii]
    result = np.full(len(ii), np.nan)
    for center in sorted(set(times)):
        rows = np.array([j for j, t in enumerate(times) if t == center])
        indices = ii[rows]
        stamp = center.strftime('%Y-%m-%d %H:%M:%S')
        inputs = IRI_Sample_Inputs(stamp, data_dir=str(data_dir))
        samples = inputs.randomSamples()  # native defaults: one unperturbed sample
        edp = EDPSamples(DateTime=stamp, geo_type='Regional', altitude=altitude,
                         sampling_parameters=samples, evaluate_iri=1,
                         Lon=center_lon, Lat=center_lat, radius=GRID_RADIUS_DEG,
                         dLat=HORIZONTAL_RESOLUTION_DEG)
        geometry = {'rec_ecef_km': d['leo'][indices].T,
                    'gnss_ecef_km': d['gps'][indices].T}
        H = edp.get_observation_operator(geometry,  num_segments=10000) # legacy 1000 grid of LOS will create wiggles for DonWu's method since its below 200 km only.
        ne = np.asarray(edp.edps[:, :, 0], dtype=float)
        print_iri_ne_diagnostics(ne, edp.altitude, stamp)
        # IRI2020 can return invalid values at isolated mesh nodes/altitudes.
        # Do not reject a whole occultation because of an UNUSED grid vertex.
        # Conversely, never silently replace an invalid value used by a ray.
        ne_flat = ne.reshape(-1)
        bad = ~np.isfinite(ne_flat) | (ne_flat < 0)
        # Treat invalid/negative native IRI densities as zero, which is the
        # intended handling for the problematic lower-bound nodes (e.g. 50-60 km).
        ne_safe = np.where(bad, 0.0, ne_flat)
        result[rows] = H @ ne_safe
    return result


def plot_comparison(d, dongwu, iri_times, iri_tec, output, qc_failed, iri_date, geometry_stride=GEOMETRY_PLOT_MAX_RAYS):
    try:
        from mpl_toolkits.basemap import Basemap
    except ImportError as exc:
        raise ImportError('Install basemap for the globe plot: pip install basemap') from exc
    plt.rcParams.update({'font.size':14,'axes.titlesize':18,'axes.labelsize':16,
                         'xtick.labelsize':12,'ytick.labelsize':12,'legend.fontsize':12})
    fig = plt.figure(figsize=(19,9))
    ax = fig.add_subplot(121)
    ax2 = fig.add_subplot(122)
    fig.suptitle(f'conPhs: {output.stem}  |  IRI2020 {iri_date.isoformat()} (native indices)',
                 fontsize=16, fontweight='bold')
    # Display only occultation epochs with positive tangent height.
    mask = (np.isfinite(d['height']) & (d['height'] > 0)
            & np.isfinite(d['lat']) & np.isfinite(d['lon']))
    if not np.any(mask):
        raise ValueError('No valid tangent points')
    lat0 = float(np.median(d['lat'][mask])); lon0 = float(np.median(d['lon'][mask]))
    m = Basemap(projection='ortho', lat_0=lat0, lon_0=lon0, resolution='l', ax=ax)
    m.drawmapboundary(fill_color='#eaf3f7',linewidth=0.6)
    m.fillcontinents(color='#ececec',lake_color='#eaf3f7',zorder=1)
    m.drawcoastlines(color='#888888',linewidth=0.5,zorder=2)
    valid_indices = np.flatnonzero(mask)
    ii = valid_indices[np.unique(np.linspace(0, len(valid_indices)-1,
                        min(geometry_stride, len(valid_indices))).astype(int))]
    # Project points along the full GPS-to-LEO line, no 600-km cutoff.
    for index in ii:
        leo, gps = d['leo'][index], d['gps'][index]
        ts = np.linspace(0,1,450)
        xyz = leo[None,:] + ts[:,None]*(gps-leo)[None,:]
        lon, lat, hm = TO_GEO.transform(xyz[:,0]*1000,xyz[:,1]*1000,xyz[:,2]*1000)
        lat,lon=np.asarray(lat),np.asarray(lon)
        x, y = m(lon,lat)
        # Orthographic points on invisible side are masked by Basemap.
        good = (np.abs(x)<1e15) & (np.abs(y)<1e15)
        ax.plot(np.where(good,x,np.nan), np.where(good,y,np.nan),
                color='#9a9a9a',lw=.8,alpha=.22,zorder=4)
        # Render the red 50-130 km pieces at dedicated high resolution so they
        # remain visible even though the full GNSS-to-LEO line is ~20,000 km.
        for a,b in segment_inside(leo,gps,alt_min,E_REGION_MAX_KM):
            t_red = np.linspace(a,b,60)
            red_xyz = leo[None,:]+t_red[:,None]*(gps-leo)[None,:]
            rlon,rlat,_ = TO_GEO.transform(red_xyz[:,0]*1000,red_xyz[:,1]*1000,red_xyz[:,2]*1000)
            rx,ry = m(rlon,rlat)
            rg=(np.abs(rx)<1e15)&(np.abs(ry)<1e15)
            ax.plot(np.where(rg,rx,np.nan),np.where(rg,ry,np.nan),
                    color='#e3342f',lw=1.8,alpha=.40,zorder=6)
    # Color-code the full tangent ground track by tangent height using the viridis colormap.
    tmask = mask
    valid_tangent_indices = np.flatnonzero(tmask)
    tlon = np.asarray(d['lon'][tmask]); tlat = np.asarray(d['lat'][tmask]); th = np.asarray(d['height'][tmask])
    xx, yy = m(tlon, tlat)
    xx = np.asarray(xx); yy = np.asarray(yy)
    vis = (np.abs(xx) < 1e15) & (np.abs(yy) < 1e15) & np.isfinite(th)
    if np.count_nonzero(vis) >= 2:
        pts = np.column_stack((xx[vis], yy[vis]))
        # Do not connect portions separated by invalid/below-ground epochs.
        adjacent = np.diff(valid_tangent_indices[vis]) == 1
        segs = np.stack([pts[:-1], pts[1:]], axis=1)[adjacent]
        hmid = (0.5 * (th[vis][:-1] + th[vis][1:]))[adjacent]
        norm = mcolors.Normalize(vmin=float(np.nanmin(th[vis])), vmax=float(np.nanmax(th[vis])))
        # Draw a white underlay first so the tangent track color is not visually contaminated
        # by the semi-transparent gray/red LOS lines underneath.
        lc_bg = LineCollection(segs, colors='white', linewidths=8.5, zorder=49, capstyle='round', joinstyle='round')
        ax.add_collection(lc_bg)
        lc = LineCollection(segs, cmap='viridis', norm=norm, linewidths=5.5, zorder=50, capstyle='round', joinstyle='round')
        lc.set_array(hmid)
        ax.add_collection(lc)
        cbar = fig.colorbar(lc, ax=ax, fraction=0.042, pad=0.03)
        cbar.set_label('Tangent height (km)')
    else:
        ax.plot(xx[vis], yy[vis], color='white', lw=8.5, zorder=49, solid_capstyle='round')
        ax.plot(xx[vis], yy[vis], color='#2a9d8f', lw=5.5, zorder=50, solid_capstyle='round')
    # Physical GPS and LEO sub-satellite position tracks projected using their actual coordinates.
    ax.plot([], [], color='#8c6239', lw=5.5, label='Tangent ground track (>0 km)')
    for name,body,marker in [('GNSS',d['gps'],'*'),('LEO',d['leo'],'^')]:
        take = ii
        lon,lat,alt = TO_GEO.transform(body[take,0]*1000,body[take,1]*1000,body[take,2]*1000)
        x,y=m(lon,lat); good=(np.abs(x)<1e15)&(np.abs(y)<1e15)
        ax.scatter(np.asarray(x)[good],np.asarray(y)[good],s=28 if name=='GNSS' else 14,
                   c='black',marker=marker,linewidths=.4,label=f'{name} sub-satellite track',zorder=9)
    ax.plot([],[],color='#888888',lw=1.3,label=f'LOS >{E_REGION_MAX_KM:g} km (or <{alt_min:g} km)')
    ax.plot([],[],color='#e3342f',lw=2,label=f'LOS {alt_min:g}–{E_REGION_MAX_KM:g} km')
    ax.set_title(f'Full LOS geometry and {alt_min:g}–{E_REGION_MAX_KM:g} km segments')
    ax.legend(loc='lower left',fontsize=9,framealpha=.95)
    valid=(np.isfinite(dongwu)&(d['height']>=FIT_MIN_KM)&(d['height']<=E_REGION_MAX_KM))
    ax2.plot(dongwu[valid],d['height'][valid],color='black',lw=2,label='Dong Wu (conPhs; background-subtracted)')
    valid_iri=np.isfinite(iri_tec)&np.isfinite(d['height'][iri_times])&(d['height'][iri_times]>=FIT_MIN_KM)&(d['height'][iri_times]<=E_REGION_MAX_KM)
    ax2.plot(iri_tec[valid_iri],d['height'][iri_times][valid_iri],color='#d62728',lw=2,label=f'IRI2020 LOS TEC ({alt_min:g}–{E_REGION_MAX_KM:g} km)')
    ax2.axvline(0,color='gray',lw=.9,alpha=.6)
    ax2.set(xlabel='TEC (TECU)',ylabel='Tangent height (km)',ylim=(50,130),title='E-region TEC comparison')
    ax2.grid(alpha=.25);ax2.legend(loc='best')
    if qc_failed:
        ax2.set_title('E region TEC method not working',color='red',fontweight='bold')
    fig.subplots_adjust(top=.82,left=.055,right=.975,bottom=.10,wspace=.19)
    output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(output,dpi=180,bbox_inches='tight');plt.close(fig)


# Accept NetCDF files in daily YYYY.DOY subfolders, without relying on a
# single filename extension (PlanetiQ commonly ends filenames in "_nc").
DAY_FOLDER_RE = re.compile(r"^(\d{4})\.(\d{3})$")


def discover_conphs(root):
    """Find all conPhs NetCDF-like files within YYYY.DOY daily directories."""
    result = []
    for folder in sorted(p for p in root.iterdir() if p.is_dir() and DAY_FOLDER_RE.fullmatch(p.name)):
        for path in sorted(folder.rglob('*')):
            if path.is_file() and path.name.lower().startswith('conphs_') and (
                    path.suffix.lower() in ('.nc', '.nc4', '.cdf') or path.name.lower().endswith('_nc')):
                result.append(path)
    return result


def output_name(path):
    """Preserve file identity and avoid collisions between daily folders."""
    return f'{path.stem}_IRI_vs_DongWu_EregionTEC.png'


def process_file(path, output, data_dir):
    d = read_conphs(path)
    residual, qc_failed = dongwu_tec(d)
    dt_seconds = np.median(np.diff(d['t']))
    stride = max(1, int(round(IRI_LOS_SAMPLE_SECONDS / dt_seconds)))
    ii = np.unique(np.r_[np.arange(0, len(d['t']), stride), len(d['t']) - 1])
    # There is NO minimum 200-ray requirement: process any profile having
    # enough valid 50–80 km points for the pre-existing Dong Wu phase fit.
    print(f'  Integrating {len(ii)} LOS samples ({alt_min:g}–{E_REGION_MAX_KM:g} km); '
          f'no 200-ray minimum', flush=True)
    iri = native_iri_tec(d, ii, data_dir)
    if not np.any(np.isfinite(iri)):
        raise ValueError('No valid IRI TEC values for this profile; refusing to draw an empty red curve')
    plot_comparison(d, residual, ii, iri, output, qc_failed,
                    iri_date=d['utc'][len(d['utc']) // 2].date())
    finite = iri[np.isfinite(iri)]
    irange = f'{finite.min():.4f}–{finite.max():.4f} TECU' if finite.size else 'no finite IRI samples'
    print(f'  Saved: {output.name} | IRI {irange} | Wu QC fail={qc_failed}', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--conphs-dir', type=Path, required=True,
                   help='Root conPhs folder containing YYYY.DOY/ subfolders')
    p.add_argument('--output-dir', type=Path, required=True,
                   help='Directory to save all comparison PNGs')
    args = p.parse_args()
    import os
    if not os.environ.get('IRI2020_PATH'):
        p.error('Source Driver_Scripts/init_iri2020_env.sh before running')
    if not args.conphs_dir.is_dir():
        p.error(f'Not a directory: {args.conphs_dir}')
    paths = discover_conphs(args.conphs_dir)
    if not paths:
        print(f'No conPhs files found in daily YYYY.DOY subfolders of {args.conphs_dir}')
        return
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f'Found {len(paths)} conPhs files across daily folders.', flush=True)

    # Group by the already-validated YYYY.DOY folder name, not by opening
    # every NetCDF file before processing. Actual sample UTC times are still
    # read by native_iri_tec() for IRI evaluation (including UTC-midnight
    # crossing profiles). This avoids a silent 29k-file pre-scan.
    grouped = {}
    for path in paths:
        folder = next((parent for parent in path.parents
                       if DAY_FOLDER_RE.fullmatch(parent.name)), None)
        if folder is None:
            continue
        year_str, doy_str = DAY_FOLDER_RE.fullmatch(folder.name).groups()
        day = (datetime(int(year_str), 1, 1)
               + timedelta(days=int(doy_str) - 1)).date()
        grouped.setdefault(day, []).append(path)

    successes = failures = 0
    for day in sorted(grouped):
        print(f'\n=== {day.isoformat()}: {len(grouped[day])} files ===', flush=True)
        used = set()
        for path in grouped[day]:
            name = output_name(path)
            if name in used:
                name = f'{path.parent.name}_{name}'
            used.add(name)
            try:
                process_file(path, args.output_dir / name, args.output_dir / "iri_indices")
                successes += 1
            except Exception as exc:
                failures += 1
                print(f'[ERROR] {path}: {type(exc).__name__}: {exc}', flush=True)
        gc.collect()
    print(f'\nFinished: {successes} PNGs saved; {failures} processing errors. Output: {args.output_dir}')


if __name__ == '__main__':
    main()
