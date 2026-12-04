from __future__ import annotations

import csv
import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset

SCALE = 4
LR_SIZE = 120
HR_SIZE = LR_SIZE * SCALE
SPLITS = ('train', 'val', 'test')


@dataclass(frozen=True)
class Pair:
    id: str
    split: str
    lr: Path
    hr: Path


def data_path(root: Path, value: str) -> Path:
    path = (root / value).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f'Image path escapes dataset root: {value}')
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def load_pairs(root: Path) -> tuple[dict[str, list[Pair]], str]:
    root = root.resolve()
    splits: dict[str, list[Pair]] = {split: [] for split in SPLITS}
    ids = set()
    paths = set()
    blocks = {}
    digest = hashlib.sha256()
    with (root / 'manifest.csv').open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            if row['scale'] != str(SCALE):
                continue
            if row['split'] not in splits or row['id'] in ids:
                raise ValueError(f"Invalid split or repeated sample ID: {row['id']}")
            block = (row['block_x'], row['block_y'])
            if blocks.setdefault(block, row['split']) != row['split']:
                raise ValueError(f'Spatial block crosses dataset splits: {block}')
            lr, hr = (data_path(root, row[key]) for key in ('lr_path', 'hr_path'))
            if lr == hr or lr in paths or hr in paths:
                raise ValueError(f"Repeated image path in sample {row['id']}")
            ids.add(row['id'])
            paths.update((lr, hr))
            splits[row['split']].append(Pair(row['id'], row['split'], lr, hr))
            digest.update(json.dumps([row[k] for k in ('id', 'split', 'lr_path', 'hr_path')]).encode('utf-8'))
            digest.update(b'\n')
    if not all(splits.values()):
        raise ValueError('The ×4 manifest must contain nonempty train, val and test splits.')
    return splits, digest.hexdigest()


def read_normalization(root: Path) -> dict[str, list[float]]:
    info = json.loads((root / 'normalization.json').read_text(encoding='utf-8-sig'))['x4']
    low = np.array(info['lr_dn_p02'], dtype='float32')
    high = np.array(info['lr_dn_p98'], dtype='float32')
    if low.shape != (4,) or high.shape != (4,) or not np.isfinite([low, high]).all() or not (high > low).all():
        raise ValueError('Expected finite 4-band LR normalization with p98 > p02.')
    return {'low': low.tolist(), 'high': high.tolist()}


def registration_source_signature(root: Path, manifest_signature: str) -> str:
    provenance_path = root / 'registration_summary.json'
    if not provenance_path.is_file():
        raise ValueError('Original-weight initialization needs registration_summary.json in the registered dataset.')
    provenance = json.loads(provenance_path.read_text(encoding='utf-8-sig'))
    original = provenance.get('original_manifest_signature')
    if (provenance.get('scale') != SCALE or provenance.get('registered_manifest_signature') != manifest_signature
            or provenance.get('heldout_paths_match') is not True or not isinstance(original, str)
            or len(original) != 64 or original == manifest_signature):
        raise ValueError('Registration provenance does not match this dataset.')
    return original


def read_edge_regions(path, pairs, manifest_signature):
    raw = path.read_bytes()
    payload = json.loads(raw)
    regions = payload['regions']
    if (payload['version'] != 1 or payload['manifest_signature'] != manifest_signature
            or regions.keys() != {pair.id for pair in pairs}):
        raise ValueError('Edge regions must cover only the original ×4 training tiles.')
    for boxes in regions.values():
        for box in boxes:
            if len(box) != 4 or not all(type(value) is int for value in box):
                raise ValueError(f'Invalid LR edge region: {box}')
            left, top, right, bottom = box
            if not (0 <= left < right <= LR_SIZE and 0 <= top < bottom <= LR_SIZE):
                raise ValueError(f'LR edge region outside the tile: {box}')
    if not any(regions.values()):
        raise ValueError('Edge regions contain no aligned training area.')
    return regions, hashlib.sha256(raw).hexdigest()


def normalize_lr(dn: np.ndarray, normalization: dict[str, list[float]]) -> torch.Tensor:
    low = np.asarray(normalization['low'], dtype='float32')[:, None, None]
    high = np.asarray(normalization['high'], dtype='float32')[:, None, None]
    sr_input = (dn.astype('float32') - low) / (high - low)
    return torch.from_numpy(np.clip(sr_input, -1, 2))


def read_pair(pair: Pair) -> tuple[np.ndarray, np.ndarray]:
    with rasterio.open(pair.lr) as src:
        if src.count != 4 or src.shape != (LR_SIZE, LR_SIZE) or src.dtypes != ('uint16',) * 4:
            raise ValueError(f'Expected 4 × {LR_SIZE} × {LR_SIZE} uint16 LR: {pair.lr}')
        lr = src.read()
    with rasterio.open(pair.hr) as src:
        if src.count != 3 or src.shape != (HR_SIZE, HR_SIZE) or src.dtypes != ('uint8',) * 3:
            raise ValueError(f'Expected 3 × {HR_SIZE} × {HR_SIZE} uint8 HR: {pair.hr}')
        hr = src.read()
    return lr, hr


class PairedTiles(Dataset):
    def __init__(self, pairs, normalization, *, crop=0, repeats=1, seed=0, edge_regions=None):
        self.pairs = pairs
        self.normalization = normalization
        self.crop = crop
        self.repeats = repeats
        self.seed = seed
        self.edge_regions = edge_regions
        self.epoch = torch.zeros((), dtype=torch.int64).share_memory_()

    def set_epoch(self, epoch: int) -> None:
        self.epoch.fill_(epoch)

    def __len__(self) -> int:
        return len(self.pairs) * self.repeats

    def __getitem__(self, index: int):
        pair = self.pairs[index % len(self.pairs)]
        lr, hr = read_pair(pair)
        mask = None
        if self.edge_regions is not None:
            mask = np.zeros((LR_SIZE, LR_SIZE), dtype=np.uint8)
            for left, top, right, bottom in self.edge_regions[pair.id]:
                mask[top:bottom, left:right] = 1
        if self.crop:
            rng = random.Random(self.seed + int(self.epoch.item()) * 1_000_003 + index)
            y, x = (rng.randrange(LR_SIZE - self.crop + 1) for _ in range(2))
            lr = lr[:, y:y + self.crop, x:x + self.crop]
            hr = hr[:, y * SCALE:(y + self.crop) * SCALE, x * SCALE:(x + self.crop) * SCALE]
            rotation = rng.randrange(4)
            lr = np.rot90(lr, rotation, axes=(-2, -1))
            hr = np.rot90(hr, rotation, axes=(-2, -1))
            flip = rng.randrange(2)
            if flip:
                lr, hr = lr[:, :, ::-1], hr[:, :, ::-1]
            if mask is not None:
                mask = np.rot90(mask[y:y + self.crop, x:x + self.crop], rotation)
                if flip:
                    mask = mask[:, ::-1]
        sample = normalize_lr(lr, self.normalization), torch.from_numpy(hr.astype('float32') / 255), pair.id
        if mask is not None:
            return (*sample, torch.from_numpy(mask.copy()))
        return sample
