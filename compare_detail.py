from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

from data import PairedTiles, SCALE, load_pairs, read_normalization
from edge_metrics import StrongEdges
from model import bicubic_rgb, make_model
from train import batch_to_device, filter_window, get_device, make_loader, read_checkpoint, rgb_scores, set_runtime, subset


def calibrate_rgb(pairs, normalization, device, batch, workers):
    loader = make_loader(PairedTiles(pairs, normalization), batch=batch, workers=workers, device=device)
    gram = torch.zeros((5, 5), dtype=torch.float64, device=device)
    cross = torch.zeros((5, 3), dtype=torch.float64, device=device)
    for lr, hr, _ in loader:
        lr, hr = batch_to_device(lr, hr, device)
        aerial_at_lr = F.avg_pool2d(hr, SCALE)
        satellite = lr[:, :, 3::8, 3::8].permute(0, 2, 3, 1).reshape(-1, 4).double()
        aerial = aerial_at_lr[:, :, 3::8, 3::8].permute(0, 2, 3, 1).reshape(-1, 3).double()
        design = torch.cat((satellite, torch.ones_like(satellite[:, :1])), dim=1)
        gram += design.T @ design
        cross += design.T @ aerial
    # Solve the small system on CPU, where rank-deficient inputs are supported.
    return (torch.linalg.pinv(gram.cpu(), hermitian=True) @ cross.cpu()).to(device=device, dtype=torch.float32)


@torch.inference_mode()
def compare(args):
    set_runtime(args)
    device = get_device(args.device)
    pairs, signature = load_pairs(args.data_root)
    normalization = read_normalization(args.data_root)
    methods = [('bicubic', bicubic_rgb)]
    weights = calibrate_rgb(pairs['train'], normalization, device, args.eval_batch, args.workers)

    def calibrated(lr):
        rgb = F.conv2d(lr, weights[:4].T[:, :, None, None], weights[4]).clamp(0, 1)
        return F.interpolate(rgb, scale_factor=SCALE, mode='bicubic', align_corners=False)

    methods.append(('calibrated bicubic', calibrated))
    for path in args.checkpoints:
        state = read_checkpoint(path, torch.device('cpu'))
        if state['manifest_signature'] != signature or state['normalization'] != normalization:
            raise ValueError(f'Checkpoint and ×4 dataset differ: {path}')
        model = make_model(state['model_config'])
        model.load_state_dict(state['model'])
        methods.append((f'{path.parent.name}/{path.name} (epoch {state["epoch"]})', model.to(device).eval()))

    loader = make_loader(PairedTiles(subset(pairs[args.split], args.limit), normalization),
                         batch=args.eval_batch, workers=args.workers, device=device)
    window = filter_window(device)
    edges = StrongEdges(device)
    totals = torch.zeros((len(methods), 5), dtype=torch.float64, device=device)
    images = 0
    for lr, hr, _ in loader:
        lr, hr = batch_to_device(lr, hr, device)
        reference = edges.reference(hr)
        for index, (_, method) in enumerate(methods):
            pred = method(lr)
            totals[index, :2] += rgb_scores(pred, hr, window)
            totals[index, 2:] += edges.scores(pred, reference)
        images += lr.size(0)

    print(f'{args.split} count={images} · mean per tile · edge tolerance=2 HR pixels')
    print('PSNR (dB)    SSIM   Edge P   Edge R   Edge F1   Method')
    for (name, _), (psnr, ssim, precision, recall, f1) in zip(methods, (totals / images).tolist()):
        print(f'{psnr:9.3f}  {ssim:7.4f}  {precision:7.4f}  {recall:7.4f}  {f1:8.4f}   {name}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Compare ×4 checkpoints against aerial edges and bicubic baselines.')
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--split', choices=('val', 'test'), default='val')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--eval-batch', type=int, default=2)
    parser.add_argument('--limit', type=int, default=0, help='Limit evaluation tiles when testing the command')
    parser.add_argument('checkpoints', type=Path, nargs='+')
    compare(parser.parse_args())
