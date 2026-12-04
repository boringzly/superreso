from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from data import LR_SIZE, load_pairs, normalize_lr, read_normalization, read_pair


# LR coordinates with a margin for template search and filtering.
REGIONS = ((9, 9, 58, 58), (62, 9, 111, 58), (9, 62, 58, 111), (62, 62, 111, 111))
SEARCH = 4


def bandpass(image):
    return cv2.GaussianBlur(image, (0, 0), .8) - cv2.GaussianBlur(image, (0, 0), 2.6)


def aligned(reference, satellite, box):
    x0, y0, x1, y1 = box
    patch = reference[y0:y1, x0:x1]
    if patch.std() < .008:
        return False
    search = satellite[y0-SEARCH:y1+SEARCH, x0-SEARCH:x1+SEARCH]
    scores = cv2.matchTemplate(search, patch, cv2.TM_CCOEFF_NORMED)
    _, peak, _, (x, y) = cv2.minMaxLoc(scores)
    if peak < .45 or not (0 < x < 2 * SEARCH and 0 < y < 2 * SEARCH):
        return False
    alternatives = scores.copy()
    alternatives[max(0, y-2):y+3, max(0, x-2):x+3] = -1
    if peak - alternatives.max() < .055:
        return False

    def refine(a, b):
        curvature = a + b - 2 * peak
        return float(np.clip((a-b) / (2*curvature), -.5, .5)) if curvature < -1e-5 else 0

    dx = x - SEARCH + refine(scores[y, x-1], scores[y, x+1])
    dy = y - SEARCH + refine(scores[y-1, x], scores[y+1, x])
    return float(np.hypot(dx, dy)) <= .55


def run(data_root, output):
    cv2.setNumThreads(1)
    pairs, signature = load_pairs(data_root)
    norm = read_normalization(data_root)
    regions = {}
    for pair in pairs['train']:
        lr, hr = read_pair(pair)
        satellite = bandpass(normalize_lr(lr, norm).numpy()[:3].mean(axis=0))
        aerial = cv2.resize(hr.mean(axis=0, dtype=np.float32) / 255, (LR_SIZE, LR_SIZE),
                            interpolation=cv2.INTER_AREA)
        reference = bandpass(aerial)
        regions[pair.id] = [box for box in REGIONS if aligned(reference, satellite, box)]
    if not any(regions.values()):
        raise ValueError('No reliable edge regions found.')
    payload = {'version': 1, 'manifest_signature': signature, 'regions': regions}
    output.write_text(json.dumps(payload, separators=(',', ':')) + '\n', encoding='utf-8')
    print(f'{sum(bool(boxes) for boxes in regions.values())}/{len(regions)} training tiles with reliable edges; '
          f'{sum(map(len, regions.values()))} aligned regions')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Build training-only edge masks from local satellite/aerial matches.')
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.data_root, args.output)
