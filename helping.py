"""Reusable helpers for the Euclid VIS x China-VO DECam project.

The notebooks should contain configuration and calls to these functions, not
their implementations.  This module covers:

* Euclid catalogue queries and VIS cutouts
* China-VO Legacy Survey DR10 brick lookup and DECam cutouts
* parallel generation of the single flat HDF5 dataset
* HDF5 inspection, sample plotting, and quality review
* a lazy PyTorch dataset plus small training-loop utilities
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import io
import multiprocessing as mp
import os
from pathlib import Path
import random
import re
import time
from typing import Callable, Iterable, Sequence

import astropy.units as u
import h5py
import matplotlib.pyplot as plt
import numpy as np
import requests
import torch
import torch.nn.functional as F
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.nddata import Cutout2D
from astropy.visualization import AsinhStretch, ImageNormalize, ZScaleInterval
from astropy.wcs import WCS
from scipy import ndimage
from torch.utils.data import DataLoader, Dataset, random_split
try:
    from tqdm.auto import tqdm
except ImportError:  # Keep training usable in minimal notebook environments.
    tqdm = None


DECAM_BANDS = ("DECAM_g", "DECAM_r", "DECAM_i", "DECAM_z")
FLAT_DATASETS = ("lr_input", "hr_output", "ra", "dec", "obj_id")
CHINAVO_DR10_BASE_URL = "https://casdc.china-vo.org/mirror/DESI-DR10"
LEGACY_SURVEY_CUTOUT_URL = "https://www.legacysurvey.org/viewer/cutout.fits"


# ---------------------------------------------------------------------------
# Dataset configuration and catalogue query
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SurveyConfig:
    """All adjustable dataset-generation settings in one place."""

    project_dir: Path = field(default_factory=lambda: Path.cwd().resolve())
    ra_center: float = 52.932
    dec_center: float = -28.088
    search_radius_deg: float = 2.1
    area_cut_pixels: int = 700
    vis_zeropoint: float = 23.9
    magnitude_cut: float = 20.5
    mer_table: str = "catalogue.mer_catalogue"
    vis_band: str = "VIS"
    cutout_radius_arcsec: float = 10.0
    hr_pixel_scale: float = 0.1
    lr_pixel_scale: float = 0.262
    hr_size: int = 128
    nanomaggy_to_ujy: float = 3.631
    decam_source: str = "chinavo"
    legacy_survey_layer: str = "ls-dr10"
    parallel_workers: int = 4
    max_samples: int | None = 3000
    max_retries: int = 5
    final_h5_name: str = "euclid_chinavo_dr10_flat.h5"

    def __post_init__(self) -> None:
        object.__setattr__(self, "project_dir", Path(self.project_dir).resolve())
        if self.parallel_workers < 1:
            raise ValueError("parallel_workers must be at least 1")
        if self.max_retries < 1:
            raise ValueError("max_retries must be at least 1")
        if self.decam_source not in {"chinavo", "legacy"}:
            raise ValueError("decam_source must be 'chinavo' or 'legacy'")

    @property
    def lr_size(self) -> int:
        return round(self.hr_size * self.hr_pixel_scale / self.lr_pixel_scale)

    @property
    def flux_cut_ujy(self) -> float:
        return 10 ** ((self.vis_zeropoint - self.magnitude_cut) / 2.5)

    @property
    def center(self) -> SkyCoord:
        return SkyCoord(ra=self.ra_center * u.deg, dec=self.dec_center * u.deg)

    @property
    def cache_dir(self) -> Path:
        return self.project_dir / "cache"

    @property
    def brick_cache_dir(self) -> Path:
        return self.cache_dir / "chinavo_dr10_bricks"

    @property
    def worker_root(self) -> Path:
        return self.project_dir / "parallel_runs" / "chinavo_worker_downloads"

    @property
    def final_dataset_path(self) -> Path:
        return self.project_dir / self.final_h5_name


def create_euclid_client():
    """Create a fresh Euclid PDR TAP/cutout client."""
    from astroquery.esa.euclid import EuclidClass

    return EuclidClass(environment="PDR")


def query_galaxies(euclid, config: SurveyConfig):
    """Return all eligible extended galaxies, sorted by decreasing VIS flux."""
    adql = f"""SELECT object_id, right_ascension, declination,
       flux_vis_2fwhm_aper, segmentation_area
FROM {config.mer_table}
WHERE 1 = CONTAINS(
    POINT('ICRS', right_ascension, declination),
    CIRCLE('ICRS', {config.ra_center}, {config.dec_center}, {config.search_radius_deg}))
  AND vis_det = 1
  AND (spurious_flag IS NULL OR spurious_flag != 1)
  AND point_like_prob < 0.2
  AND flux_vis_2fwhm_aper IS NOT NULL
  AND flux_vis_2fwhm_aper > 0
  AND (flux_vis_2fwhm_aper > {config.flux_cut_ujy}
       OR segmentation_area >= {config.area_cut_pixels})"""
    job = euclid.launch_job_async(adql)
    if job is None:
        raise RuntimeError("Euclid catalogue query did not start")
    result = job.get_results()
    order = np.argsort(-np.asarray(result["flux_vis_2fwhm_aper"], dtype=float))
    return result[order]


def find_vis_product(euclid, target: SkyCoord, config: SurveyConfig):
    adql = f"""SELECT tile_index, filter_name, file_path, file_name, ra, dec
FROM q1.mosaic_product
WHERE product_type = 'DpdMerBksMosaic'
  AND filter_name = '{config.vis_band}'
  AND 1 = CONTAINS(POINT('ICRS', ra, dec),
      CIRCLE('ICRS', {target.ra.deg}, {target.dec.deg}, 0.4))"""
    job = euclid.launch_job(adql)
    if job is None:
        raise RuntimeError("Euclid VIS product query did not start")
    products = job.get_results()
    if len(products) == 0:
        raise RuntimeError("No Euclid VIS product covers this position")
    coordinates = SkyCoord(
        ra=np.asarray(products["ra"], dtype=float) * u.deg,
        dec=np.asarray(products["dec"], dtype=float) * u.deg,
    )
    row = products[np.argmin(target.separation(coordinates))]
    return str(row["tile_index"]), row


def download_vis_cutout(
    euclid,
    object_id: int | str,
    target: SkyCoord,
    tile_index: str,
    row,
    config: SurveyConfig,
) -> Path:
    config.cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = config.cache_dir / f"{object_id}_{config.vis_band}.fits"
    if cache_path.exists() and cache_path.stat().st_size > 0:
        return cache_path
    full_path = f"{row['file_path']}/{row['file_name']}"
    result = euclid.get_cutout(
        file_path=full_path,
        instrument=config.vis_band,
        id=tile_index,
        coordinate=target,
        radius=config.cutout_radius_arcsec * u.arcsec,
    )
    downloaded = Path(result[0] if isinstance(result, list) else result)
    if not downloaded.exists() or downloaded.stat().st_size == 0:
        raise RuntimeError("Empty Euclid VIS response")
    downloaded.replace(cache_path)
    try:
        downloaded.parent.rmdir()
    except OSError:
        pass
    return cache_path


def load_fits(path: str | Path) -> np.ndarray:
    with fits.open(path, memmap=False) as hdul:
        for hdu in hdul:
            if hdu.data is not None and getattr(hdu.data, "ndim", 0) == 2:
                return np.asarray(hdu.data, dtype=np.float32)
    raise ValueError(f"No 2-D image found in {path}")


def center_crop(image: np.ndarray, size: int) -> np.ndarray:
    cy, cx = np.asarray(image.shape) // 2
    half = size // 2
    return image[cy - half : cy - half + size, cx - half : cx - half + size]


def invalid_image(image: np.ndarray, expected_shape: tuple[int, ...]) -> bool:
    return (
        image.shape != expected_shape
        or not np.isfinite(image).all()
        or np.allclose(image, 0)
    )


# ---------------------------------------------------------------------------
# Euclid and China-VO cutout retrieval
# ---------------------------------------------------------------------------


def download_file(url: str, destination: Path) -> Path:
    if destination.exists() and destination.stat().st_size > 0:
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".part")
    try:
        with requests.get(url, stream=True, timeout=(15, 120)) as response:
            response.raise_for_status()
            with open(temporary, "wb") as output:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        output.write(chunk)
        temporary.replace(destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return destination


def candidate_bricks(target: SkyCoord, config: SurveyConfig) -> list[str]:
    names: list[str] = []
    for number in range(int(target.ra.deg) - 1, int(target.ra.deg) + 2):
        prefix = f"{number % 360:03d}"
        listing = config.cache_dir / f"chinavo-coadd-{prefix}.html"
        try:
            download_file(
                f"{CHINAVO_DR10_BASE_URL}/south/coadd/{prefix}/", listing
            )
        except requests.RequestException:
            continue
        names.extend(
            re.findall(r'href="([0-9]{4}[pm][0-9]{3})/"', listing.read_text())
        )

    selected = []
    for brick in sorted(set(names)):
        ra_guess = int(brick[:4]) / 10
        dec_guess = int(brick[5:]) / 10 * (-1 if brick[4] == "m" else 1)
        dra = abs((ra_guess - target.ra.deg + 180) % 360 - 180)
        if dra < 0.6 and abs(dec_guess - target.dec.deg) < 0.6:
            selected.append(brick)
    return selected


def band_url(brick: str, letter: str, config: SurveyConfig) -> tuple[str, Path]:
    filename = f"legacysurvey-{brick}-image-{letter}.fits.fz"
    url = (
        f"{CHINAVO_DR10_BASE_URL}/south/coadd/{brick[:3]}/{brick}/{filename}"
    )
    return url, config.brick_cache_dir / filename


def brick_contains_target(
    brick: str,
    target: SkyCoord,
    config: SurveyConfig,
    wcs_cache: dict[str, WCS | None],
) -> bool:
    if brick not in wcs_cache:
        url, cached = band_url(brick, "g", config)
        try:
            if cached.exists():
                with fits.open(cached, memmap=False) as hdul:
                    header = next(
                        hdu.header
                        for hdu in hdul
                        if hdu.data is not None and hdu.data.ndim == 2
                    )
            else:
                with requests.get(
                    url, headers={"Range": "bytes=0-20479"}, timeout=(15, 60)
                ) as response:
                    if response.status_code != 206:
                        wcs_cache[brick] = None
                        return False
                    stream = io.BytesIO(response.content)
                stream.seek(2880)
                header = fits.Header.fromfile(stream, endcard=True, padding=True)
            wcs_cache[brick] = WCS(header)
        except Exception:
            wcs_cache[brick] = None

    wcs = wcs_cache[brick]
    if wcs is None:
        return False
    x, y = wcs.world_to_pixel_values(target.ra.deg, target.dec.deg)
    half = config.lr_size // 2
    return half <= x < 3600 - half and half <= y < 3600 - half


def read_chinavo_cutout(
    brick: str, letter: str, target: SkyCoord, config: SurveyConfig
) -> np.ndarray:
    url, path = band_url(brick, letter, config)
    download_file(url, path)
    with fits.open(path, memmap=False) as hdul:
        image_hdu = next(
            hdu for hdu in hdul if hdu.data is not None and hdu.data.ndim == 2
        )
        image = np.asarray(image_hdu.data, dtype=np.float32)
        wcs = WCS(image_hdu.header)
        x, y = wcs.world_to_pixel_values(target.ra.deg, target.dec.deg)
        cutout = Cutout2D(
            image,
            position=(x, y),
            size=(config.lr_size, config.lr_size),
            wcs=wcs,
            mode="strict",
        )
    return np.asarray(cutout.data, dtype=np.float32) * config.nanomaggy_to_ujy


def fetch_chinavo_decam(
    target: SkyCoord,
    config: SurveyConfig,
    wcs_cache: dict[str, WCS | None] | None = None,
) -> dict[str, np.ndarray]:
    """Retrieve centered g/r/i/z DECam cutouts from one China-VO DR10 brick."""
    if wcs_cache is None:
        wcs_cache = {}
    brick = next(
        (
            name
            for name in candidate_bricks(target, config)
            if brick_contains_target(name, target, config, wcs_cache)
        ),
        None,
    )
    if brick is None:
        raise RuntimeError("No China-VO DR10 brick contains this target")
    letters = {"DECAM_g": "g", "DECAM_r": "r", "DECAM_i": "i", "DECAM_z": "z"}
    return {
        band: read_chinavo_cutout(brick, letter, target, config)
        for band, letter in letters.items()
    }


def fetch_legacy_decam(
    object_id: int | str,
    target: SkyCoord,
    config: SurveyConfig,
) -> dict[str, np.ndarray]:
    """Retrieve a native-scale g/r/i/z cube from the Legacy Survey cutout API."""
    config.cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = config.cache_dir / f"{object_id}_LS_griz.fits"
    if not cache_path.exists() or cache_path.stat().st_size == 0:
        parameters = {
            "ra": target.ra.deg,
            "dec": target.dec.deg,
            "layer": config.legacy_survey_layer,
            "pixscale": config.lr_pixel_scale,
            "bands": "griz",
            "size": config.lr_size,
        }
        temporary = cache_path.with_name(cache_path.name + ".part")
        try:
            with requests.get(
                LEGACY_SURVEY_CUTOUT_URL,
                params=parameters,
                stream=True,
                timeout=(15, 120),
            ) as response:
                response.raise_for_status()
                with open(temporary, "wb") as output:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            output.write(chunk)
            if temporary.stat().st_size == 0:
                raise RuntimeError("Legacy Survey returned an empty cutout")
            temporary.replace(cache_path)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise

    with fits.open(cache_path, memmap=False) as hdul:
        image_hdu = next(
            hdu
            for hdu in hdul
            if hdu.data is not None and getattr(hdu.data, "ndim", 0) == 3
        )
        cube = np.asarray(image_hdu.data, dtype=np.float32)
        bands = str(image_hdu.header.get("BANDS", "")).strip().lower()

    if not bands:
        if cube.shape[0] == 4:
            bands = "griz"
        else:
            raise RuntimeError("Legacy Survey response has no BANDS metadata")
    band_index = {letter: index for index, letter in enumerate(bands)}
    output = {}
    for name, letter in zip(DECAM_BANDS, "griz"):
        if letter not in band_index:
            raise RuntimeError(
                f"Legacy Survey response is missing band '{letter}' (has '{bands}')"
            )
        plane = cube[band_index[letter]] * config.nanomaggy_to_ujy
        if invalid_image(plane, (config.lr_size, config.lr_size)):
            raise RuntimeError(f"Legacy Survey band '{letter}' is invalid or uncovered")
        output[name] = plane.astype(np.float32, copy=False)
    return output


def check_legacy_survey_service(
    config: SurveyConfig,
    *,
    timeout_seconds: int = 15,
) -> dict[str, object]:
    """Test the direct Legacy cutout endpoint with one tiny EDF-F FITS request."""
    parameters = {
        "ra": config.ra_center,
        "dec": config.dec_center,
        "layer": config.legacy_survey_layer,
        "pixscale": config.lr_pixel_scale,
        "bands": "g",
        "size": 5,
    }
    try:
        response = requests.get(
            LEGACY_SURVEY_CUTOUT_URL,
            params=parameters,
            timeout=(timeout_seconds, timeout_seconds),
        )
        response.raise_for_status()
        with fits.open(io.BytesIO(response.content), memmap=False) as hdul:
            shape = next(
                tuple(hdu.data.shape)
                for hdu in hdul
                if hdu.data is not None
            )
        return {"ok": True, "http_status": response.status_code, "shape": shape}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def create_or_validate_flat_h5(
    handle: h5py.File,
    config: SurveyConfig | None = None,
    *,
    require_appendable: bool = True,
) -> None:
    """Create the five root datasets, or validate an existing flat file."""
    config_was_provided = config is not None
    if config is None:
        config = SurveyConfig(project_dir=Path(handle.filename).resolve().parent)
    source_label = (
        "Legacy Surveys DR10 direct cutout service"
        if config.decam_source == "legacy"
        else "Legacy Surveys DR10 via China-VO mirror"
    )
    if not handle.keys():
        specs = {
            "lr_input": ((0, 4, config.lr_size, config.lr_size), (None, 4, config.lr_size, config.lr_size), np.float32),
            "hr_output": ((0, 1, config.hr_size, config.hr_size), (None, 1, config.hr_size, config.hr_size), np.float32),
            "ra": ((0,), (None,), np.float64),
            "dec": ((0,), (None,), np.float64),
            "obj_id": ((0,), (None,), np.int64),
        }
        for name, (shape, maxshape, dtype) in specs.items():
            handle.create_dataset(
                name,
                shape=shape,
                maxshape=maxshape,
                dtype=dtype,
                chunks=True,
            )
        handle.attrs["bands_in"] = ",".join(DECAM_BANDS)
        handle.attrs["band_out"] = config.vis_band
        handle.attrs["lr_source"] = source_label
        return

    existing = tuple(sorted(handle.keys()))
    expected = tuple(sorted(FLAT_DATASETS))
    if existing != expected:
        raise ValueError(f"Unexpected HDF5 layout: {existing}; expected {expected}")
    stored_source = str(handle.attrs.get("lr_source", ""))
    if config_was_provided and stored_source and stored_source != source_label:
        raise ValueError(
            f"HDF5 source is '{stored_source}', but this run uses '{source_label}'"
        )
    if handle["lr_input"].shape[1:] != (4, config.lr_size, config.lr_size):
        raise ValueError("Unexpected lr_input shape")
    if handle["hr_output"].shape[1:] != (1, config.hr_size, config.hr_size):
        raise ValueError("Unexpected hr_output shape")
    lengths = {handle[name].shape[0] for name in FLAT_DATASETS}
    if len(lengths) != 1:
        raise ValueError("The flat HDF5 datasets have different sample counts")
    if require_appendable and any(
        handle[name].maxshape[0] is not None for name in FLAT_DATASETS
    ):
        raise ValueError("Existing HDF5 datasets are not appendable")


def append_flat_sample(handle: h5py.File, sample: dict) -> int:
    """Append one sample and return its new index."""
    index = handle["obj_id"].shape[0]
    for name in FLAT_DATASETS:
        handle[name].resize(index + 1, axis=0)
    handle["lr_input"][index] = sample["lr_input"]
    handle["hr_output"][index] = sample["hr_output"]
    handle["ra"][index] = sample["ra"]
    handle["dec"][index] = sample["dec"]
    handle["obj_id"][index] = sample["obj_id"]
    handle.flush()
    return index


# ---------------------------------------------------------------------------
# Parallel generation (workers download; the parent alone writes HDF5)
# ---------------------------------------------------------------------------


_WORKER_CONFIG: SurveyConfig | None = None
_WORKER_EUCLID = None
_WORKER_WCS_CACHE: dict[str, WCS | None] = {}


def _initialize_worker(config: SurveyConfig) -> None:
    global _WORKER_CONFIG, _WORKER_EUCLID, _WORKER_WCS_CACHE
    worker_dir = config.worker_root / f"worker_{os.getpid()}"
    worker_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(worker_dir)
    _WORKER_CONFIG = replace(config, project_dir=worker_dir)
    _WORKER_CONFIG.brick_cache_dir.mkdir(parents=True, exist_ok=True)
    _WORKER_WCS_CACHE = {}
    _WORKER_EUCLID = create_euclid_client()


def _is_network_error(exc: Exception) -> bool:
    text = str(exc).lower()
    return any(
        marker in text
        for marker in (
            "timeout",
            "connection",
            "temporary failure",
            "service unavailable",
            "http",
            "502",
            "503",
            "504",
        )
    )


def _download_one_sample(task: tuple[int, float, float]) -> dict:
    if _WORKER_CONFIG is None or _WORKER_EUCLID is None:
        raise RuntimeError("Worker was not initialized")
    obj_id, ra, dec = task
    config = _WORKER_CONFIG
    target = SkyCoord(ra=ra * u.deg, dec=dec * u.deg)
    vis_cache = config.cache_dir / f"{obj_id}_{config.vis_band}.fits"
    legacy_cache = config.cache_dir / f"{obj_id}_LS_griz.fits"

    for attempt in range(1, config.max_retries + 1):
        try:
            tile_index, row = find_vis_product(_WORKER_EUCLID, target, config)
            vis_path = download_vis_cutout(
                _WORKER_EUCLID, obj_id, target, tile_index, row, config
            )
            vis = center_crop(load_fits(vis_path), config.hr_size)
            if invalid_image(vis, (config.hr_size, config.hr_size)):
                raise RuntimeError("Invalid or cut-off Euclid VIS image")

            if config.decam_source == "legacy":
                decam = fetch_legacy_decam(obj_id, target, config)
            else:
                decam = fetch_chinavo_decam(target, config, _WORKER_WCS_CACHE)
            lr_input = np.stack([decam[name] for name in DECAM_BANDS]).astype(np.float32)
            if invalid_image(
                lr_input, (4, config.lr_size, config.lr_size)
            ):
                raise RuntimeError("Invalid DECam input")

            vis_cache.unlink(missing_ok=True)
            legacy_cache.unlink(missing_ok=True)
            return {
                "ok": True,
                "lr_input": lr_input,
                "hr_output": vis[None].astype(np.float32),
                "ra": ra,
                "dec": dec,
                "obj_id": obj_id,
            }
        except Exception as exc:
            vis_cache.unlink(missing_ok=True)
            legacy_cache.unlink(missing_ok=True)
            if _is_network_error(exc) and attempt < config.max_retries:
                time.sleep(15 * attempt)
                continue
            return {
                "ok": False,
                "obj_id": obj_id,
                "error": str(exc),
                "attempts": attempt,
            }
    raise AssertionError("Retry loop ended unexpectedly")


def _print_progress(completed: int, total: int, saved: int, failed: int, started: float) -> None:
    elapsed = max(time.time() - started, 1.0)
    rate = completed / elapsed
    eta_seconds = int((total - completed) / rate) if rate else 0
    days, remainder = divmod(eta_seconds, 86400)
    hours, remainder = divmod(remainder, 3600)
    minutes, seconds = divmod(remainder, 60)
    eta = f"{days}d {hours:02d}:{minutes:02d}:{seconds:02d}" if rate else "waiting"
    print(f"Progress: {completed:,}/{total:,} | saved={saved:,} | failed={failed:,}")
    print(f"Rate: {rate * 3600:.1f} objects/hour | ETA: {eta}")


def generate_dataset(
    sources,
    config: SurveyConfig,
    *,
    progress_every: int = 1,
) -> dict:
    """Download missing samples in parallel and append them to one flat HDF5."""
    config.project_dir.mkdir(parents=True, exist_ok=True)
    print(f"DECam source: {config.decam_source}")
    print(f"Dataset: {config.final_dataset_path}")
    candidate_sources = sources if config.max_samples is None else sources[: config.max_samples]
    with h5py.File(config.final_dataset_path, "a") as handle:
        create_or_validate_flat_h5(handle, config)
        existing_ids = set(map(int, handle["obj_id"][:]))

    tasks = [
        (
            int(row["object_id"]),
            float(row["right_ascension"]),
            float(row["declination"]),
        )
        for row in candidate_sources
        if int(row["object_id"]) not in existing_ids
    ]
    tasks.sort(key=lambda item: item[1])
    print(f"Already stored: {len(candidate_sources) - len(tasks):,}")
    print(f"New objects: {len(tasks):,}")
    if not tasks:
        return {"saved": 0, "failed": [], "total": 0}

    config.worker_root.mkdir(parents=True, exist_ok=True)
    started = time.time()
    completed = saved = 0
    failures: list[dict] = []
    context = mp.get_context("fork")
    pool = context.Pool(
        processes=config.parallel_workers,
        initializer=_initialize_worker,
        initargs=(config,),
    )
    try:
        results = pool.imap_unordered(_download_one_sample, tasks, chunksize=1)
        with h5py.File(config.final_dataset_path, "a") as handle:
            create_or_validate_flat_h5(handle, config)
            stored_ids = set(map(int, handle["obj_id"][:]))
            for result in results:
                completed += 1
                if result["ok"]:
                    if result["obj_id"] not in stored_ids:
                        append_flat_sample(handle, result)
                        stored_ids.add(result["obj_id"])
                        saved += 1
                else:
                    failures.append(result)
                if completed % progress_every == 0 or completed == len(tasks):
                    _print_progress(completed, len(tasks), saved, len(failures), started)
        pool.close()
    except BaseException:
        pool.terminate()
        raise
    finally:
        pool.join()

    return {"saved": saved, "failed": failures, "total": len(tasks)}


def inspect_flat_h5(path: str | Path) -> dict[str, tuple[int, ...]]:
    """Print and return the flat HDF5 shapes."""
    path = Path(path).expanduser().resolve()
    with h5py.File(path, "r") as handle:
        create_or_validate_flat_h5(handle, require_appendable=False)
        shapes = {name: handle[name].shape for name in FLAT_DATASETS}
        unique = len(np.unique(handle["obj_id"][:]))
    print(f"File: {path}")
    for name, shape in shapes.items():
        print(f"{name}: {shape}")
    print(f"Unique object IDs: {unique:,}/{shapes['obj_id'][0]:,}")
    return shapes


# ---------------------------------------------------------------------------
# HDF5 inspection and astronomy image display
# ---------------------------------------------------------------------------


def read_flat_sample(path: str | Path, index: int) -> dict:
    with h5py.File(Path(path).expanduser().resolve(), "r") as handle:
        size = handle["obj_id"].shape[0]
        if index < 0:
            index += size
        if index < 0 or index >= size:
            raise IndexError(f"Sample index {index} outside dataset length {size}")
        return {
            "lr_input": np.asarray(handle["lr_input"][index], dtype=np.float32),
            "hr_output": np.asarray(handle["hr_output"][index], dtype=np.float32),
            "ra": float(handle["ra"][index]),
            "dec": float(handle["dec"][index]),
            "obj_id": int(handle["obj_id"][index]),
        }


def plot_astro_bands(
    vis_image: np.ndarray,
    decam_bands: dict[str, np.ndarray] | np.ndarray,
    target_id: int | str = "",
    ra: float | None = None,
    dec: float | None = None,
):
    """Show Euclid VIS and the four DECam bands with independent scaling."""
    if isinstance(decam_bands, np.ndarray):
        decam_bands = dict(zip(DECAM_BANDS, decam_bands))
    fig, axes = plt.subplots(1, 5, figsize=(18, 4))
    images = [("Euclid VIS", np.squeeze(vis_image), "magma")]
    images.extend((band, decam_bands[band], "gray") for band in DECAM_BANDS)
    for axis, (name, image, cmap) in zip(axes, images):
        norm = ImageNormalize(
            image, interval=ZScaleInterval(), stretch=AsinhStretch(a=0.1)
        )
        axis.imshow(image, origin="lower", cmap=cmap, norm=norm)
        axis.set_title(name)
        axis.axis("off")
    title = f"Object ID: {target_id}"
    if ra is not None and dec is not None:
        title += f" | RA: {float(ra):.8f} deg | Dec: {float(dec):.8f} deg"
    fig.suptitle(title)
    plt.tight_layout()
    plt.show()
    return fig


def show_h5_samples(
    path: str | Path,
    indices: Iterable[int] | None = None,
    *,
    count: int = 10,
    start: int = 0,
) -> None:
    """Display selected samples directly from a flat HDF5 file."""
    if indices is None:
        indices = range(start, start + count)
    with h5py.File(Path(path).expanduser().resolve(), "r") as handle:
        size = handle["obj_id"].shape[0]
        for index in indices:
            if index < 0 or index >= size:
                continue
            plot_astro_bands(
                handle["hr_output"][index, 0],
                handle["lr_input"][index],
                int(handle["obj_id"][index]),
                float(handle["ra"][index]),
                float(handle["dec"][index]),
            )


# ---------------------------------------------------------------------------
# PyTorch data loading and training
# ---------------------------------------------------------------------------


def upscale_tensor(images: torch.Tensor, method: str = "bicubic") -> torch.Tensor:
    """Resize (..., C, 49, 49) tensors to (..., C, 128, 128)."""
    if method not in {"nearest", "bilinear", "bicubic"}:
        raise ValueError(f"Unsupported interpolation method: {method}")
    single = images.ndim == 3
    batch = images.unsqueeze(0) if single else images
    kwargs = {} if method == "nearest" else {"align_corners": False}
    result = F.interpolate(batch, size=(128, 128), mode=method, **kwargs)
    return result.squeeze(0) if single else result


class EuclidDecamDataset(Dataset):
    """Lazy, process-safe PyTorch reader for the flat HDF5 format."""

    def __init__(
        self,
        h5_file_path: str | Path,
        *,
        resize_input_to: int | None = None,
    ):
        self.h5_file_path = str(Path(h5_file_path).expanduser().resolve())
        self.resize_input_to = resize_input_to
        self._h5_file: h5py.File | None = None
        self._process_id: int | None = None
        with h5py.File(self.h5_file_path, "r") as handle:
            create_or_validate_flat_h5(handle, require_appendable=False)
            self.length = handle["obj_id"].shape[0]

    def __len__(self) -> int:
        return self.length

    def _handle(self) -> h5py.File:
        pid = os.getpid()
        if self._h5_file is None or self._process_id != pid:
            self.close()
            self._h5_file = h5py.File(self.h5_file_path, "r")
            self._process_id = pid
        return self._h5_file

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        if index < 0:
            index += self.length
        if index < 0 or index >= self.length:
            raise IndexError(index)
        handle = self._handle()
        input_tensor = torch.from_numpy(
            np.asarray(handle["lr_input"][index], dtype=np.float32)
        )
        if self.resize_input_to is not None:
            input_tensor = F.interpolate(
                input_tensor.unsqueeze(0),
                size=(self.resize_input_to, self.resize_input_to),
                mode="bicubic",
                align_corners=False,
            ).squeeze(0)
        return {
            "input": input_tensor,
            "target": torch.from_numpy(
                np.asarray(handle["hr_output"][index], dtype=np.float32)
            ),
            "obj_id": torch.tensor(int(handle["obj_id"][index]), dtype=torch.int64),
            "ra": torch.tensor(float(handle["ra"][index]), dtype=torch.float64),
            "dec": torch.tensor(float(handle["dec"][index]), dtype=torch.float64),
        }

    def close(self) -> None:
        if self._h5_file is not None:
            self._h5_file.close()
            self._h5_file = None
            self._process_id = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_h5_file"] = None
        state["_process_id"] = None
        return state

    def __del__(self):
        self.close()


class EuclidGroupedDataset(Dataset):
    """Read the grouped ``obj_<id>/{lr_input, hr_target}`` HDF5 layout lazily."""

    def __init__(
        self,
        h5_file_path: str | Path,
        *,
        resize_input_to: int | None = None,
    ):
        self.h5_file_path = str(Path(h5_file_path).expanduser().resolve())
        self.resize_input_to = resize_input_to
        self._h5_file: h5py.File | None = None
        self._process_id: int | None = None

        with h5py.File(self.h5_file_path, "r") as handle:
            self.object_keys = sorted(
                key
                for key in handle.keys()
                if key.startswith("obj_") and isinstance(handle[key], h5py.Group)
            )
            if not self.object_keys:
                raise ValueError("No obj_<id> groups were found in the HDF5 file")

            example = handle[self.object_keys[0]]
            missing = {"lr_input", "hr_target"} - set(example.keys())
            if missing:
                raise ValueError(
                    f"Grouped HDF5 sample is missing datasets: {sorted(missing)}"
                )
            if example["lr_input"].shape != (4, 49, 49):
                raise ValueError(
                    "Expected grouped lr_input shape (4, 49, 49), "
                    f"found {example['lr_input'].shape}"
                )
            if example["hr_target"].shape != (1, 128, 128):
                raise ValueError(
                    "Expected grouped hr_target shape (1, 128, 128), "
                    f"found {example['hr_target'].shape}"
                )
            missing_attrs = {"ra", "dec"} - set(example.attrs.keys())
            if missing_attrs:
                raise ValueError(
                    f"Grouped HDF5 sample is missing attributes: {sorted(missing_attrs)}"
                )

    def __len__(self) -> int:
        return len(self.object_keys)

    def _handle(self) -> h5py.File:
        pid = os.getpid()
        if self._h5_file is None or self._process_id != pid:
            self.close()
            self._h5_file = h5py.File(self.h5_file_path, "r")
            self._process_id = pid
        return self._h5_file

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)

        object_key = self.object_keys[index]
        group = self._handle()[object_key]
        input_tensor = torch.from_numpy(
            np.asarray(group["lr_input"], dtype=np.float32)
        )
        if self.resize_input_to is not None:
            input_tensor = F.interpolate(
                input_tensor.unsqueeze(0),
                size=(self.resize_input_to, self.resize_input_to),
                mode="bicubic",
                align_corners=False,
            ).squeeze(0)

        return {
            "input": input_tensor,
            "target": torch.from_numpy(
                np.asarray(group["hr_target"], dtype=np.float32)
            ),
            "obj_id": torch.tensor(
                int(object_key.removeprefix("obj_")), dtype=torch.int64
            ),
            "ra": torch.tensor(float(group.attrs["ra"]), dtype=torch.float64),
            "dec": torch.tensor(float(group.attrs["dec"]), dtype=torch.float64),
        }

    def close(self) -> None:
        if self._h5_file is not None:
            self._h5_file.close()
            self._h5_file = None
            self._process_id = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_h5_file"] = None
        state["_process_id"] = None
        return state

    def __del__(self):
        self.close()


def create_dataloaders(
    h5_path: str | Path,
    *,
    batch_size: int = 16,
    validation_fraction: float = 0.2,
    seed: int = 42,
    num_workers: int = 0,
    resize_input_to: int | None = 128,
) -> tuple[DataLoader, DataLoader]:
    """Create reproducible training and validation loaders."""
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    dataset = EuclidDecamDataset(h5_path, resize_input_to=resize_input_to)
    validation_size = max(1, round(len(dataset) * validation_fraction))
    training_size = len(dataset) - validation_size
    if training_size < 1:
        raise ValueError("Dataset is too small for a train/validation split")
    generator = torch.Generator().manual_seed(seed)
    training, validation = random_split(
        dataset, [training_size, validation_size], generator=generator
    )
    common = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": num_workers > 0,
    }
    return (
        DataLoader(training, shuffle=True, **common),
        DataLoader(validation, shuffle=False, **common),
    )


def create_grouped_dataloaders(
    h5_path: str | Path,
    *,
    batch_size: int = 16,
    validation_fraction: float = 0.2,
    seed: int = 42,
    num_workers: int = 0,
    resize_input_to: int | None = 128,
) -> tuple[DataLoader, DataLoader]:
    """Create train/validation loaders for grouped ``obj_<id>`` HDF5 files."""
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")

    dataset = EuclidGroupedDataset(h5_path, resize_input_to=resize_input_to)
    validation_size = max(1, round(len(dataset) * validation_fraction))
    training_size = len(dataset) - validation_size
    if training_size < 1:
        raise ValueError("Dataset is too small for a train/validation split")

    generator = torch.Generator().manual_seed(seed)
    training, validation = random_split(
        dataset, [training_size, validation_size], generator=generator
    )
    common = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": num_workers > 0,
    }
    return (
        DataLoader(training, shuffle=True, **common),
        DataLoader(validation, shuffle=False, **common),
    )


def set_random_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train_one_epoch(
    model, loader, optimizer, loss_function, device, *, epoch=None, epochs=None
) -> float:
    model.train()
    total_loss = 0.0
    total_samples = 0
    description = "Training" if epoch is None else f"Epoch {epoch}/{epochs} - training"
    progress = (
        loader
        if tqdm is None
        else tqdm(loader, desc=description, unit="batch", leave=False)
    )
    for batch_number, batch in enumerate(progress, start=1):
        inputs = batch["input"].to(device, non_blocking=True)
        targets = batch["target"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        predictions = model(inputs)
        loss = loss_function(predictions, targets)
        loss.backward()
        optimizer.step()
        size = inputs.shape[0]
        total_loss += float(loss.detach()) * size
        total_samples += size
        running_loss = total_loss / total_samples
        if tqdm is None:
            print(
                f"\r{description}: batch {batch_number}/{len(loader)}, "
                f"loss={running_loss:.6g}",
                end="",
                flush=True,
            )
        else:
            progress.set_postfix(loss=f"{running_loss:.6g}")
    if tqdm is None:
        print()
    return total_loss / max(total_samples, 1)


@torch.no_grad()
def evaluate_one_epoch(
    model, loader, loss_function, device, *, epoch=None, epochs=None
) -> float:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    description = "Validation" if epoch is None else f"Epoch {epoch}/{epochs} - validation"
    progress = (
        loader
        if tqdm is None
        else tqdm(loader, desc=description, unit="batch", leave=False)
    )
    for batch_number, batch in enumerate(progress, start=1):
        inputs = batch["input"].to(device, non_blocking=True)
        targets = batch["target"].to(device, non_blocking=True)
        loss = loss_function(model(inputs), targets)
        size = inputs.shape[0]
        total_loss += float(loss) * size
        total_samples += size
        running_loss = total_loss / total_samples
        if tqdm is None:
            print(
                f"\r{description}: batch {batch_number}/{len(loader)}, "
                f"loss={running_loss:.6g}",
                end="",
                flush=True,
            )
        else:
            progress.set_postfix(loss=f"{running_loss:.6g}")
    if tqdm is None:
        print()
    return total_loss / max(total_samples, 1)


def fit_model(
    model,
    training_loader,
    validation_loader,
    optimizer,
    loss_function,
    *,
    epochs: int,
    device: torch.device | None = None,
    checkpoint_path: str | Path | None = None,
) -> dict[str, list[float]]:
    """Run a complete train/validation loop and optionally save the best model."""
    if epochs < 1:
        raise ValueError("epochs must be at least 1")
    device = select_device() if device is None else torch.device(device)
    model.to(device)
    history = {"train_loss": [], "validation_loss": []}
    best_validation = float("inf")

    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(
            model,
            training_loader,
            optimizer,
            loss_function,
            device,
            epoch=epoch,
            epochs=epochs,
        )
        validation_loss = evaluate_one_epoch(
            model,
            validation_loader,
            loss_function,
            device,
            epoch=epoch,
            epochs=epochs,
        )
        history["train_loss"].append(train_loss)
        history["validation_loss"].append(validation_loss)
        print(
            f"Epoch {epoch:03d}/{epochs:03d} | "
            f"train={train_loss:.6g} | validation={validation_loss:.6g}"
        )

        if checkpoint_path is not None and validation_loss < best_validation:
            best_validation = validation_loss
            checkpoint_path = Path(checkpoint_path).expanduser().resolve()
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "validation_loss": validation_loss,
                    "history": history,
                },
                checkpoint_path,
            )
    return history


def plot_training_history(history: dict[str, Sequence[float]]) -> None:
    """Plot training and validation loss returned by :func:`fit_model`."""
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    plt.figure(figsize=(7, 4))
    plt.plot(epochs, history["train_loss"], label="Training")
    plt.plot(epochs, history["validation_loss"], label="Validation")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.show()


def show_training_batch(batch: dict[str, torch.Tensor], index: int = 0) -> None:
    """Display one item from a PyTorch batch using the astronomy plotter."""
    batch_size = batch["input"].shape[0]
    if not 0 <= index < batch_size:
        raise IndexError(f"Batch index {index} is outside 0..{batch_size - 1}")
    plot_astro_bands(
        batch["target"][index, 0].detach().cpu().numpy(),
        batch["input"][index].detach().cpu().numpy(),
        int(batch["obj_id"][index]),
        float(batch["ra"][index]),
        float(batch["dec"][index]),
    )


def robust_snr_image(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image, dtype=np.float64)
    finite = np.isfinite(image)
    if not finite.any():
        return np.full(image.shape, np.nan)
    values = image[finite]
    background = np.median(values)
    noise = 1.4826 * np.median(np.abs(values - background))
    if not np.isfinite(noise) or noise <= 0:
        noise = np.std(values)
    if not np.isfinite(noise) or noise <= 0:
        noise = 1e-12
    clean = image.copy()
    clean[~finite] = background
    return (clean - background) / noise


# ---------------------------------------------------------------------------
# Optional dataset quality review and subset creation
# ---------------------------------------------------------------------------


def make_decam_detection(lr_input: np.ndarray):
    snr_bands = np.stack(
        [np.nan_to_num(robust_snr_image(band)) for band in lr_input]
    )
    positive = np.clip(snr_bands, 0, None)
    combined = np.sort(positive, axis=0)[-2]
    support = np.sum(snr_bands >= 3.0, axis=0)
    return combined, support, snr_bands


def find_centered_source(
    snr_image: np.ndarray,
    detection_sigma: float = 5.0,
    search_radius_norm: float = 0.20,
) -> dict:
    clean = np.nan_to_num(np.asarray(snr_image, dtype=float))
    height, width = clean.shape
    yy, xx = np.indices(clean.shape)
    x_norm = xx / max(width - 1, 1)
    y_norm = yy / max(height - 1, 1)
    distance = np.hypot(x_norm - 0.5, y_norm - 0.5)
    size = max(3, int(round(min(height, width) * 0.05)))
    size += 1 - size % 2
    maxima = ndimage.maximum_filter(clean, size=size, mode="nearest")
    mask = (clean == maxima) & (clean >= detection_sigma) & (distance <= search_radius_norm)
    labels, count = ndimage.label(mask)
    candidates = []
    for label in range(1, count + 1):
        coordinates = np.argwhere(labels == label)
        if len(coordinates):
            y, x = coordinates[np.argmax(clean[labels == label])]
            xn, yn = x / max(width - 1, 1), y / max(height - 1, 1)
            candidates.append((np.hypot(xn - 0.5, yn - 0.5), -clean[y, x], xn, yn))
    if not candidates:
        return {"detected": False, "peak_snr": float(np.max(clean)), "x": np.nan, "y": np.nan}
    _, negative_peak, x, y = min(candidates)
    return {"detected": True, "peak_snr": float(-negative_peak), "x": float(x), "y": float(y)}


def compare_sample(lr_input: np.ndarray, hr_output: np.ndarray) -> dict:
    """Return conservative detection/alignment metrics for one pair."""
    lr_input = np.asarray(lr_input)
    hr_output = np.squeeze(np.asarray(hr_output))
    decam_detection, support, snr_bands = make_decam_detection(lr_input)
    decam = find_centered_source(decam_detection)
    euclid = find_centered_source(robust_snr_image(hr_output))
    separation = (
        float(np.hypot(decam["x"] - euclid["x"], decam["y"] - euclid["y"]))
        if decam["detected"] and euclid["detected"]
        else np.nan
    )
    band_peaks = sorted(
        [float(np.nanmax(band)) for band in snr_bands], reverse=True
    )
    return {
        "decam_detected": decam["detected"],
        "euclid_detected": euclid["detected"],
        "decam_peak_snr": decam["peak_snr"],
        "euclid_peak_snr": euclid["peak_snr"],
        "peak_separation_norm": separation,
        "decam_band_support": int(np.max(support)),
        "strongest_band_snr": band_peaks[0],
        "second_band_snr": band_peaks[1],
        "finite": bool(np.isfinite(lr_input).all() and np.isfinite(hr_output).all()),
    }


def scan_dataset_quality(path: str | Path) -> list[dict]:
    """Calculate review metrics for every sample without modifying the file."""
    records = []
    with h5py.File(Path(path).expanduser().resolve(), "r") as handle:
        for index in range(handle["obj_id"].shape[0]):
            metrics = compare_sample(
                handle["lr_input"][index], handle["hr_output"][index, 0]
            )
            metrics.update(
                index=index,
                obj_id=int(handle["obj_id"][index]),
                ra=float(handle["ra"][index]),
                dec=float(handle["dec"][index]),
            )
            records.append(metrics)
    return records


def write_flat_subset(source_path: str | Path, output_path: str | Path, indices: Sequence[int]) -> None:
    """Copy selected sample indices to a new flat, appendable HDF5 file."""
    source_path = Path(source_path).expanduser().resolve()
    output_path = Path(output_path).expanduser().resolve()
    if output_path.exists():
        raise FileExistsError(output_path)
    indices_array = np.asarray(sorted(set(map(int, indices))), dtype=np.int64)
    with h5py.File(source_path, "r") as source, h5py.File(output_path, "x") as output:
        size = source["obj_id"].shape[0]
        if np.any(indices_array < 0) or np.any(indices_array >= size):
            raise IndexError("Subset contains indices outside the source dataset")
        for name in FLAT_DATASETS:
            source_dataset = source[name]
            shape = (len(indices_array), *source_dataset.shape[1:])
            maxshape = (None, *source_dataset.shape[1:])
            options = {"dtype": source_dataset.dtype, "maxshape": maxshape}
            if source_dataset.compression:
                options["compression"] = source_dataset.compression
            destination = output.create_dataset(name, shape=shape, **options)
            for start in range(0, len(indices_array), 256):
                stop = min(start + 256, len(indices_array))
                destination[start:stop] = source_dataset[indices_array[start:stop]]
        for key, value in source.attrs.items():
            output.attrs[key] = value


__all__ = [
    "DECAM_BANDS",
    "FLAT_DATASETS",
    "SurveyConfig",
    "EuclidDecamDataset",
    "EuclidGroupedDataset",
    "append_flat_sample",
    "compare_sample",
    "check_legacy_survey_service",
    "create_dataloaders",
    "create_grouped_dataloaders",
    "create_euclid_client",
    "create_or_validate_flat_h5",
    "evaluate_one_epoch",
    "fetch_legacy_decam",
    "fit_model",
    "generate_dataset",
    "inspect_flat_h5",
    "plot_astro_bands",
    "plot_training_history",
    "query_galaxies",
    "read_flat_sample",
    "robust_snr_image",
    "scan_dataset_quality",
    "select_device",
    "set_random_seed",
    "show_h5_samples",
    "show_training_batch",
    "train_one_epoch",
    "upscale_tensor",
    "write_flat_subset",
]
