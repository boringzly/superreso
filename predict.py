from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import rasterio
import torch
from affine import Affine
from rasterio.enums import ColorInterp

from data import SCALE, normalize_lr
from degrid import suppress_periodic_grid
from model import make_model
from train import get_device, read_checkpoint


@torch.inference_mode()
def predict(checkpoint: Path, source: Path, output: Path, device_name: str, *, degrid: bool = False):
    if output.exists() or output.resolve() == source.resolve():
        raise FileExistsError(f'Choose a new output file: {output}')
    device = get_device(device_name)
    state = read_checkpoint(checkpoint, device)
    model = make_model(state['model_config']).to(device).eval()
    model.load_state_dict(state['model'])
    with rasterio.open(source) as src:
        if src.count != 4 or src.dtypes != ('uint16',) * 4:
            raise ValueError('Expected a prepared four-band uint16 LR GeoTIFF.')
        if not src.crs:
            raise ValueError('LR GeoTIFF has no CRS.')
        image = src.read()
        valid = np.any(image[:3] != 0, axis=0)
        world = src.transform * Affine.scale(1 / SCALE)
        crs = src.crs
    lr = normalize_lr(image, state['normalization']).unsqueeze(0).to(device)
    prediction = model(lr)
    if degrid:
        prediction = suppress_periodic_grid(prediction, torch.from_numpy(valid)[None, None].to(device))
    rgb = prediction[0].clamp(0, 1).mul(255).round().to(torch.uint8).cpu().numpy()
    mask = np.repeat(np.repeat(valid, SCALE, axis=0), SCALE, axis=1)
    rgb[:, ~mask] = 0
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix('.part.tif')
    with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True):
        with rasterio.open(temporary, 'w', driver='GTiff', height=rgb.shape[1], width=rgb.shape[2],
                           count=3, dtype='uint8', crs=crs, transform=world, compress='deflate') as dst:
            dst.write(rgb)
            dst.colorinterp = (ColorInterp.red, ColorInterp.green, ColorInterp.blue)
            dst.write_mask(mask.astype('uint8') * 255)
    temporary.replace(output)
    print(f'Wrote ×4 RGB GeoTIFF {output} ({rgb.shape[2]} × {rgb.shape[1]})')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Apply a Dongying ×4 checkpoint to one prepared LR chip.')
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--degrid', action='store_true', help='Suppress the ×4 periodic grid using flat image areas')
    args = parser.parse_args()
    predict(args.checkpoint, args.input, args.output, args.device, degrid=args.degrid)
