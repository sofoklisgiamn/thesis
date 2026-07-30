# -*- coding: utf-8 -*-
"""Euclid VIS x DECam -- build one true super-resolution pair, real LR imagery.

Downloads, for one bright galaxy in Euclid Deep Field Fornax (EDF-F):
  input  = DECam g, r, i, z, pulled directly from the DESI Legacy Survey DR10
           cutout service at DECam's real native pixel scale (0.262"/px) --
           low-res, ground-based, ~0.9-1.1" PSF
  target = Euclid VIS cutout at its native 0.1"/px             -- high-res,
           space-based, ~0.2" PSF

Both cover the *same sky footprint*, at *different pixel counts*
(~2.63x fewer pixels per side on the input) -- a real resolution-increasing
SR pair, not a same-grid deblurring pair.

Why Legacy Survey and not Euclid's own copy of DECam: Euclid's MER pipeline
resamples DECam onto its own fine 0.1"/px tile grid via interpolation before
serving it -- interpolation can't add information, so an earlier version of
this script downsampled that MER-resampled DECam image back toward native
scale as an approximation. This version instead pulls genuinely independent
low-resolution imagery: the Legacy Survey DR10 cutout service
(https://www.legacysurvey.org/viewer/cutout.fits) serves DECam-sourced grz/i
coadds at whatever pixel scale you request, so requesting DECam's real pixel
scale (0.262") returns an image that was never resampled through Euclid's
grid at all.

Caveats to know about before training on this:
  - Legacy Survey pixel values are in nanomaggies (mag = 22.5 - 2.5*log10(f)),
    not Euclid's uJy. Converted here via 1 nanomaggy = 3.631 uJy (both are
    AB-based), but the two surveys are NOT jointly photometrically
    calibrated -- treat this as approximate cross-survey flux harmonization,
    not a precise joint calibration.
  - This is still a coadd/pipeline product, not raw unresampled CCD frames.
    If that level of rigor is needed, pull raw DES DR2 exposures from
    NOIRLab's archive instead and reproject them onto this cutout's WCS by
    hand -- substantially more work, not implemented here.
  - Legacy Survey's footprint over EDF-F is real DECam data (confirmed at
    runtime: SURVEY='LegacySurvey', VERSION='DR10', BANDS='griz'), but
    coverage should be checked per-object if this is generalized to a loop --
    it's not guaranteed to have deep DES-quality depth everywhere the way
    Euclid's own EXT ingestion would.

See EUCLID_TASK.md for the full original spec. Notable things discovered at
runtime that the task listed as unknown:

  1. `catalogue.mer_catalogue` has no `tile_index` column. The tile for a
     given sky position is found instead via `q1.mosaic_product`, which has
     ra/dec/tile_index/file_path/file_name columns directly queryable by
     ADQL cone search.
  2. `get_product_list(tile_index=..., product_type='DpdMerBksMosaic')`
     returns `file_name` (bare filename), NOT a full path. Querying
     `q1.mosaic_product` by ADQL instead returns `file_path` (directory
     only) *and* `file_name` separately -- `get_cutout` needs them joined.
     Passing the bare directory as `file_path` to `get_cutout` returns
     HTTP 200 with an empty body (no error raised) -- silent failure.
  3. `get_cutout`'s `instrument` docstring says only 'VIS' or 'NISP' are
     accepted, but internally it's passed straight through as the
     `COLLECTION` query param -- DECam bands work fine too (moot now that
     DECam comes from Legacy Survey instead, but left documented since
     nothing else in this archive tells you that).
"""

import time
from pathlib import Path

import numpy as np
import requests
import matplotlib.pyplot as plt
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.visualization import AsinhStretch, ZScaleInterval, ImageNormalize
import astropy.units as u
from astroquery.esa.euclid import EuclidClass

CACHE_DIR = Path("cache")
CACHE_DIR.mkdir(exist_ok=True)

EDF_F = SkyCoord(ra=52.932 * u.deg, dec=-28.088 * u.deg)
MER_TABLE = "catalogue.mer_catalogue"
VIS_BAND = "VIS"
DECAM_BANDS = ["DECAM_g", "DECAM_r", "DECAM_i", "DECAM_z"]
CUTOUT_RADIUS = 10 * u.arcsec  # ~200 px across at 0.1"/px, for the Euclid VIS fetch

HR_PIXEL_SCALE = 0.1     # arcsec/px -- Euclid MER tile grid (VIS's native scale)
LR_PIXEL_SCALE = 0.262   # arcsec/px -- DECam's native CCD pixel scale
DOWNSAMPLE_FACTOR = LR_PIXEL_SCALE / HR_PIXEL_SCALE  # ~2.63x
HR_SIZE = 128  # HR crop size in pixels (12.8" a side)
LR_SIZE = round(HR_SIZE * HR_PIXEL_SCALE / LR_PIXEL_SCALE)  # matching LR footprint, ~49 px

LEGACY_SURVEY_CUTOUT_URL = "https://www.legacysurvey.org/viewer/cutout.fits"
LEGACY_SURVEY_LAYER = "ls-dr10"
LEGACY_SURVEY_BAND_LETTERS = {"DECAM_g": "g", "DECAM_r": "r", "DECAM_i": "i", "DECAM_z": "z"}
NANOMAGGY_TO_UJY = 3.631  # both AB-based: 1 nanomaggy == AB mag 22.5 == 3.631 uJy

# Walmsley et al. Q1 morphology cut: I_E < 20.5 OR area >= 700 px.
# flux_vis_2fwhm_aper is in uJy with the standard AB zero point 23.9,
# so I_E < 20.5  <=>  flux_vis_2fwhm_aper > 10**((23.9-20.5)/2.5) uJy.
VIS_ZEROPOINT = 23.9
MAG_CUT = 20.5
FLUX_CUT_UJY = 10 ** ((VIS_ZEROPOINT - MAG_CUT) / 2.5)
AREA_CUT_PIX = 700


def discover_mer_tables(euclid):
    print("\n== step 1: tables matching 'mer' ==")
    for t in euclid.load_tables(only_names=True):
        name = t.get_qualified_name()
        if "mer" in name.lower():
            print(" ", name)


def discover_mer_columns(euclid):
    print(f"\n== step 2: columns of {MER_TABLE} ==")
    tbl = euclid.load_table(MER_TABLE)
    for c in tbl.columns:
        print(f"  {c.name:35s} unit={str(c.unit):6s} {str(c.description)[:70]}")


def pick_bright_galaxy(euclid):
    print("\n== step 3-4: pick one bright, extended galaxy in EDF-F ==")
    # NB: `ORDER BY flux_vis_2fwhm_aper DESC` corrupts this column server-side
    # (comes back as masked int64 garbage instead of real float64 values) --
    # a live-archive quirk, not a client bug. Fetch unordered, sort in Python.
    #
    # NB: `point_like_flag` is NULL (not 0) for saturated stars -- the
    # detection-quality flag it depends on never resolves for them. Filtering
    # on "flag IS NULL OR flag != 1" therefore *admits* saturated stars
    # instead of excluding them (confirmed: the single brightest object in
    # this cone was a saturated star with diffraction spikes). `point_like_prob`
    # is populated even when the flag isn't, so filter on that instead.
    adql = f"""
    SELECT TOP 500 object_id, right_ascension, declination,
           flux_vis_2fwhm_aper, segmentation_area
    FROM {MER_TABLE}
    WHERE 1 = CONTAINS(
        POINT('ICRS', right_ascension, declination),
        CIRCLE('ICRS', {EDF_F.ra.deg}, {EDF_F.dec.deg}, 0.2))
      AND vis_det = 1
      AND (spurious_flag IS NULL OR spurious_flag != 1)
      AND point_like_prob < 0.2
      AND flux_vis_2fwhm_aper > 0
      AND (flux_vis_2fwhm_aper > {FLUX_CUT_UJY} OR segmentation_area >= {AREA_CUT_PIX})
    """
    job = euclid.launch_job(adql)
    res = job.get_results()
    print(f"  {len(res)} candidates; colnames={res.colnames}")
    if len(res) == 0:
        raise RuntimeError("no candidate galaxies found -- widen the cone or relax the cut")

    res = res[np.argsort(-np.asarray(res["flux_vis_2fwhm_aper"], dtype=float))]
    src = res[0]
    object_id = str(src["object_id"])
    ra = float(src["right_ascension"])
    dec = float(src["declination"])
    print(f"  picked object_id={object_id}  RA={ra:.6f}  Dec={dec:.6f}  "
          f"flux_vis_2fwhm_aper={float(src['flux_vis_2fwhm_aper']):.2f} uJy  "
          f"area={float(src['segmentation_area']):.0f} px")
    return object_id, SkyCoord(ra=ra * u.deg, dec=dec * u.deg)


def find_vis_product(euclid, target):
    print("\n== step 5: find the MER tile + VIS product covering this position ==")
    # q1.mosaic_product's ra/dec is a single reference point per tile (not a
    # footprint polygon), and a MER tile is 32'x32' -- so a source can sit up
    # to ~0.27 deg (half-diagonal) from that point. Cast a wide net, then keep
    # only the closest tile.
    adql = f"""
    SELECT tile_index, filter_name, file_path, file_name, ra, dec
    FROM q1.mosaic_product
    WHERE product_type = 'DpdMerBksMosaic'
      AND filter_name = '{VIS_BAND}'
      AND 1 = CONTAINS(
        POINT('ICRS', ra, dec),
        CIRCLE('ICRS', {target.ra.deg}, {target.dec.deg}, 0.4))
    """
    job = euclid.launch_job(adql)
    prods = job.get_results()
    if len(prods) == 0:
        raise RuntimeError("no VIS DpdMerBksMosaic product found for this position")

    tile_coord = SkyCoord(ra=np.asarray(prods["ra"]) * u.deg, dec=np.asarray(prods["dec"]) * u.deg)
    row = prods[np.argmin(target.separation(tile_coord))]
    tile_index = str(row["tile_index"])
    print(f"  tile_index={tile_index}  file={row['file_name']}")
    return tile_index, row


def download_vis_cutout(euclid, object_id, target, tile_index, row):
    print("\n== step 6: download the VIS cutout (cached to disk) ==")
    cache_path = CACHE_DIR / f"{object_id}_{VIS_BAND}.fits"
    if cache_path.exists():
        print(f"  cached {VIS_BAND}")
        return cache_path

    full_path = f"{row['file_path']}/{row['file_name']}"
    out = euclid.get_cutout(
        file_path=full_path, instrument=VIS_BAND, id=tile_index,
        coordinate=target, radius=CUTOUT_RADIUS,
    )
    downloaded = out[0] if isinstance(out, list) else out
    if downloaded is None or Path(downloaded).stat().st_size == 0:
        raise RuntimeError("empty response from Euclid cutout service for VIS")
    downloaded = Path(downloaded)
    downloaded.rename(cache_path)
    try:
        downloaded.parent.rmdir()  # get_cutout leaves an empty temp_<timestamp>/ dir behind
    except OSError:
        pass
    print(f"  ok     {VIS_BAND}")
    return cache_path


def fetch_legacy_survey_lr(object_id, target):
    """Real, independently-sourced DECam g/r/i/z cutouts at native pixel scale."""
    print("\n== step 6b: fetch real low-res DECam imagery from DESI Legacy Survey DR10 ==")
    cache_path = CACHE_DIR / f"{object_id}_LS_griz.fits"
    if cache_path.exists():
        print(f"  cached griz cube ({cache_path.name})")
        with fits.open(cache_path) as hdul:
            data = hdul[0].data.astype(np.float32)
            bands = hdul[0].header["BANDS"]
    else:
        params = {
            "ra": target.ra.deg, "dec": target.dec.deg,
            "layer": LEGACY_SURVEY_LAYER, "pixscale": LR_PIXEL_SCALE,
            "bands": "griz", "size": LR_SIZE,
        }
        try:
            r = requests.get(
                LEGACY_SURVEY_CUTOUT_URL,
                params=params,
                timeout=(10, 60),  # 10 s to connect; 60 s to download
            )
            r.raise_for_status()
        except requests.exceptions.RequestException as exc:
            raise RuntimeError(
                "Cannot reach www.legacysurvey.org from this network. "
                "Connect through a network/VPN that allows access to NERSC, "
                "then rerun to download the DECam cutout."
            ) from exc

        tmp_path = cache_path.with_suffix(".fits.part")
        with open(tmp_path, "wb") as f:
            f.write(r.content)
        tmp_path.replace(cache_path)
        with fits.open(cache_path) as hdul:
            data = hdul[0].data.astype(np.float32)
            bands = hdul[0].header["BANDS"]
            survey, version = hdul[0].header.get("SURVEY"), hdul[0].header.get("VERSION")
        print(f"  ok     {survey} {version}  bands={bands}  shape={data.shape}")

    band_index = {b: i for i, b in enumerate(bands)}
    arrays = {}
    for name, letter in LEGACY_SURVEY_BAND_LETTERS.items():
        if letter not in band_index:
            raise RuntimeError(f"Legacy Survey response is missing band '{letter}' (has: {bands})")
        plane = data[band_index[letter]] * NANOMAGGY_TO_UJY  # nanomaggy -> uJy
        if not np.isfinite(plane).any() or np.allclose(plane, 0):
            raise RuntimeError(f"band '{letter}' has no coverage at this position -- pick another object")
        arrays[name] = plane
    return arrays


def load_fits(path):
    with fits.open(path) as hdul:
        for h in hdul:
            if h.data is not None and getattr(h.data, "ndim", 0) == 2:
                return h.data.astype(np.float32)
    raise ValueError(f"no 2-D image in {path}")


def show_bands(hr_vis, lr_decam, out_path="preview.png"):
    def norm_show(ax, img, title):
        norm = ImageNormalize(img, interval=ZScaleInterval(), stretch=AsinhStretch(a=0.1))
        ax.imshow(img, origin="lower", cmap="gray", norm=norm, interpolation="nearest")
        ax.set_title(title, fontsize=9)
        ax.axis("off")

    n = len(DECAM_BANDS) + 1
    fig, axes = plt.subplots(1, n, figsize=(3.0 * n, 3.6))

    norm_show(axes[0], hr_vis, f"VIS target\n{hr_vis.shape[0]}x{hr_vis.shape[1]} @ {HR_PIXEL_SCALE}\"/px")
    for i, b in enumerate(DECAM_BANDS, start=1):
        lr = lr_decam[b]
        norm_show(axes[i], lr, f"{b} input (real LR)\n{lr.shape[0]}x{lr.shape[1]} @ {LR_PIXEL_SCALE}\"/px")

    fig.suptitle("True pixel counts as read -- no interpolation or resampling applied", fontsize=9)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"\n== step 8: saved preview to {out_path} ==")


def crop(a, n=HR_SIZE):
    cy, cx = a.shape[0] // 2, a.shape[1] // 2
    return a[cy - n // 2:cy + n // 2, cx - n // 2:cx + n // 2]


def main():
    euclid = EuclidClass(environment="PDR")
    print("connected")

    discover_mer_tables(euclid)
    discover_mer_columns(euclid)

    object_id, target = pick_bright_galaxy(euclid)
    tile_index, vis_row = find_vis_product(euclid, target)
    vis_path = download_vis_cutout(euclid, object_id, target, tile_index, vis_row)
    lr_decam = fetch_legacy_survey_lr(object_id, target)

    print("\n== step 7: load VIS FITS, crop to HR footprint ==")
    vis_array = load_fits(vis_path)
    print(f"  VIS shape={vis_array.shape}  min={np.nanmin(vis_array):+.4g}  max={np.nanmax(vis_array):+.4g}")
    y = crop(vis_array, HR_SIZE)
    for b, a in lr_decam.items():
        print(f"  {b:10s} shape={a.shape}  min={np.nanmin(a):+.4g}  max={np.nanmax(a):+.4g} uJy")

    print("\n== step 9: stack, save ==")
    x = np.stack([lr_decam[b] for b in DECAM_BANDS])          # (4, ~49, ~49) real LR input
    y = y[None]                                                 # (1, 128, 128) HR target
    out_file = "sample_0000.npz"
    np.savez_compressed(
        out_file, x=x, y=y,
        bands_in=DECAM_BANDS, band_out=VIS_BAND,
        hr_pixel_scale_arcsec=HR_PIXEL_SCALE, lr_pixel_scale_arcsec=LR_PIXEL_SCALE,
        scale_factor=DOWNSAMPLE_FACTOR, lr_source="LegacySurvey DR10 (real DECam imagery)",
        object_id=object_id, ra=target.ra.deg, dec=target.dec.deg, tile=tile_index,
    )
    print(f"input (LR) {x.shape} @ {LR_PIXEL_SCALE}\"/px  "
          f"target (HR) {y.shape} @ {HR_PIXEL_SCALE}\"/px  -> {out_file}")

    show_bands(y[0], lr_decam)
    print("\ninspect preview.png -- VIS should look visibly sharper than the real DECam bands")


if __name__ == "__main__":
    main()
