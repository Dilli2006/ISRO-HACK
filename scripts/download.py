import ee
import numpy as np
import rasterio
from rasterio.transform import from_bounds
import os
import argparse
import logging
import time
import json

logger = logging.getLogger(__name__)

LANDSAT_COLLECTIONS = {
    'L9': 'LANDSAT/LC09/C02/T1_L2',
    'L8': 'LANDSAT/LC08/C02/T1_L2',
}

BAND_RENAME = {
    'SR_B2': 'B2', 'SR_B3': 'B3', 'SR_B4': 'B4', 'ST_B10': 'B10',
}


def download_band_geotiff(image, band_name, region, scale=30, max_retries=5):
    """Download a single band as uint16 GeoTIFF via getDownloadUrl."""
    import urllib.request

    band = image.select(band_name)
    outfile = f'temp_{band_name}.tif'

    for attempt in range(max_retries):
        try:
            url = band.getDownloadUrl({'region': region, 'scale': scale, 'format': 'GEO_TIFF'})
            resp = urllib.request.urlopen(url, timeout=120)
            raw = resp.read()
            with open(outfile, 'wb') as f:
                f.write(raw)
            src = rasterio.open(outfile)
            arr = src.read(1)
            src.close()
            os.remove(outfile)
            return arr
        except Exception as e:
            logger.warning(f'  Attempt {attempt+1}/{max_retries} failed for {band_name}: {e}')
            if attempt < max_retries - 1:
                time.sleep(3 * (attempt + 1))
    return None


def save_geotiff(arr, filepath, crs='EPSG:4326'):
    """Save a 2D numpy array as a GeoTIFF."""
    h, w = arr.shape
    transform = from_bounds(0, 0, w, h, w, h)
    profile = {
        'driver': 'GTiff', 'dtype': arr.dtype, 'width': w, 'height': h,
        'count': 1, 'crs': crs, 'transform': transform,
    }
    os.makedirs(os.path.dirname(filepath) or '.', exist_ok=True)
    with rasterio.open(filepath, 'w', **profile) as dst:
        dst.write(arr, 1)


def download_landsat_scene(product_id, start_date, end_date, output_path,
                            wrs_path, wrs_row, satellite='L9',
                            ee_project_id=None):
    """Download B2/B3/B4/B10 as proper uint16 GeoTIFFs."""
    if ee_project_id:
        ee.Initialize(project=ee_project_id)
    else:
        ee.Initialize()

    collection = ee.ImageCollection(LANDSAT_COLLECTIONS[satellite]) \
        .filterDate(start_date, end_date) \
        .filterMetadata('WRS_PATH', 'equals', int(wrs_path)) \
        .filterMetadata('WRS_ROW', 'equals', int(wrs_row))

    image = collection.first()
    if image is None:
        logger.warning(f'No image found for {product_id}')
        return False

    try:
        info = image.getInfo()
        if info is None:
            logger.warning(f'No image info for {product_id}')
            return False
        image_id = info['id'].split('/')[-1]
    except Exception as e:
        logger.warning(f'Failed to get image info for {product_id}: {e}')
        return False
    logger.info(f'Found: {image_id}')

    # Use actual image centroid for clipping region
    centroid = image.geometry().centroid().getInfo()['coordinates']
    region = ee.Geometry.Point(centroid).buffer(15000).bounds()
    logger.info(f'  Centroid: {centroid[0]:.4f}, {centroid[1]:.4f}')

    os.makedirs(output_path, exist_ok=True)

    for band_name in ['SR_B2', 'SR_B3', 'SR_B4', 'ST_B10']:
        out_name = BAND_RENAME[band_name]
        filepath = os.path.join(output_path, f'{product_id}_{out_name}.TIF')

        if os.path.exists(filepath) and os.path.getsize(filepath) > 1000:
            logger.info(f'  {out_name} exists ({os.path.getsize(filepath)//1024} KB), skipping')
            continue

        logger.info(f'  Downloading {band_name}...')
        arr = download_band_geotiff(image, band_name, region)
        if arr is None:
            logger.error(f'  Failed to download {band_name}')
            return False

        save_geotiff(arr, filepath)
        logger.info(f'  {out_name}.TIF ({os.path.getsize(filepath)//1024} KB) shape={arr.shape} dtype={arr.dtype} range=[{arr.min()},{arr.max()}]')

    return True


def download_bulk(config_path, ee_project_id=None):
    """Download multiple scenes from a JSON config."""
    with open(config_path) as f:
        scenes = json.load(f)

    if ee_project_id:
        ee.Initialize(project=ee_project_id)
    else:
        ee.Initialize()

    results = []
    for i, scene in enumerate(scenes):
        pid = scene['product_id']
        logger.info(f'\n[{i+1}/{len(scenes)}] {pid}')
        ok = download_landsat_scene(
            pid, scene['start_date'], scene['end_date'],
            os.path.join('input', pid),
            scene['wrs_path'], scene['wrs_row'],
            scene.get('satellite', 'L9'), ee_project_id,
        )
        results.append({'product_id': pid, 'success': ok})

    done = sum(1 for r in results if r['success'])
    failed = [r['product_id'] for r in results if not r['success']]
    logger.info(f'\nDone: {done}/{len(results)} downloaded')
    if failed:
        logger.info(f'Failed: {failed}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Download Landsat from GEE (uint16 GeoTIFF).')
    sub = parser.add_subparsers(dest='command')

    single = sub.add_parser('single')
    single.add_argument('product_id')
    single.add_argument('--start-date', required=True)
    single.add_argument('--end-date', required=True)
    single.add_argument('--output-path', required=True)
    single.add_argument('--wrs-path', type=int, required=True)
    single.add_argument('--wrs-row', type=int, required=True)
    single.add_argument('--satellite', default='L9', choices=['L8', 'L9'])
    single.add_argument('--ee-project-id', default=None)

    bulk = sub.add_parser('bulk')
    bulk.add_argument('config')
    bulk.add_argument('--ee-project-id', default=None)

    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')

    if args.command == 'single':
        download_landsat_scene(
            args.product_id, args.start_date, args.end_date,
            args.output_path, args.wrs_path, args.wrs_row,
            args.satellite, args.ee_project_id,
        )
    elif args.command == 'bulk':
        download_bulk(args.config, args.ee_project_id)
    else:
        parser.print_help()
