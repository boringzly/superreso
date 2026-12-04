from __future__ import annotations

import argparse
import csv
import math
import os
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path
from time import perf_counter

import torch
from torch import distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
from filelock import FileLock

from data import (LR_SIZE, SCALE, PairedTiles, load_pairs, read_edge_regions, read_normalization, read_pair,
                  registration_source_signature)
from edge_metrics import StrongEdges
from model import bicubic_rgb, make_model, robust_loss

DEFAULT_DATA = Path(__file__).resolve().parent / 'data'
DEFAULT_PRETRAINED = Path(__file__).resolve().parent / 'pretrained' / 'swinir_s_x4.pth'
RESUME_FIELDS = ('epochs', 'batch', 'crop', 'repeats', 'seed', 'lr', 'min_lr', 'edge_weight',
                 'limit_train', 'limit_val', 'width', 'blocks', 'model', 'adapter_rank')


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Dongying paired optical super-resolution ×4')
    commands = parser.add_subparsers(dest='command', required=True)
    check = commands.add_parser('check', help='Check the manifest, normalizer and image shapes')
    check.add_argument('--all', action='store_true', help='Read and validate all 890 image pairs')
    fit = commands.add_parser('fit', help='Train on train and select the best checkpoint on val')
    evaluate = commands.add_parser('eval', help='Evaluate a checkpoint and the bicubic baseline')
    for command in (check, fit, evaluate):
        command.add_argument('--data-root', type=Path, default=DEFAULT_DATA)
    for command in (fit, evaluate):
        command.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
        command.add_argument('--workers', type=int, default=4)
        command.add_argument('--threads', type=int, default=2)
        command.add_argument('--eval-batch', type=int, default=2)
    fit.add_argument('--output', type=Path, default=Path('runs/dy_x4'))
    fit.add_argument('--epochs', type=int, default=60)
    fit.add_argument('--batch', type=int, default=4, help='Samples per GPU')
    fit.add_argument('--crop', type=int, default=64, help='LR crop side length in pixels')
    fit.add_argument('--repeats', type=int, default=2, help='Random crops per train tile per epoch')
    fit.add_argument('--model', choices=('frair', 'residual'), default='frair')
    fit.add_argument('--train-head-only', action='store_true', help='Train only the FraIR ×4 reconstruction head')
    fit.add_argument('--adapter-rank', type=int, default=4)
    fit.add_argument('--pretrained', type=Path, default=DEFAULT_PRETRAINED)
    fit.add_argument('--width', type=int, default=64)
    fit.add_argument('--blocks', type=int, default=16)
    fit.add_argument('--lr', type=float, default=5e-4)
    fit.add_argument('--min-lr', type=float, default=1e-6)
    fit.add_argument('--edge-weight', type=float, default=.05)
    fit.add_argument('--amp', choices=('auto', 'bf16', 'fp16', 'none'), default='auto')
    fit.add_argument('--seed', type=int, default=314159)
    checkpoints = fit.add_mutually_exclusive_group()
    checkpoints.add_argument('--resume', type=Path)
    checkpoints.add_argument('--init-weights', type=Path, help='Start a new optimizer from a trained ×4 checkpoint')
    checkpoints.add_argument('--init-original-weights', type=Path,
                             help='Warm-start a registered dataset from its original ×4 checkpoint')
    fit.add_argument('--edge-regions', type=Path, help='Train-only JSON with aligned areas for gradient supervision')
    fit.add_argument('--save-every', type=int, default=0, help='Optional numbered checkpoint interval')
    fit.add_argument('--limit-train', type=int, default=0, help='Use a small subset for a smoke run')
    fit.add_argument('--limit-val', type=int, default=0, help='Use a small subset for a smoke run')
    evaluate.add_argument('--checkpoint', type=Path, required=True)
    evaluate.add_argument('--split', choices=('val', 'test'), default='test')
    evaluate.add_argument('--limit', type=int, default=0, help='Use a small subset for a smoke run')
    return parser


def require_positive(args, *fields):
    for field in fields:
        if getattr(args, field) < 1:
            raise ValueError(f'{field} must be positive.')


def get_device(kind: str, local_rank: int = 0) -> torch.device:
    if kind == 'cpu':
        return torch.device('cpu')
    if not torch.cuda.is_available() or local_rank >= torch.cuda.device_count():
        raise RuntimeError(f'CUDA device {local_rank} unavailable. Verify the PyTorch CUDA build and visible GPUs.')
    torch.cuda.set_device(local_rank)
    return torch.device('cuda', local_rank)


def set_runtime(args):
    require_positive(args, 'threads', 'eval_batch')
    if args.workers < 0:
        raise ValueError('workers cannot be negative.')
    torch.set_num_threads(args.threads)


def get_amp(kind: str, device: torch.device):
    if device.type == 'cpu':
        if kind not in ('auto', 'none'):
            raise ValueError('Use --amp none for the CPU smoke run.')
        return None
    if kind == 'none':
        return None
    if kind == 'fp16':
        return torch.float16
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    if kind == 'bf16':
        raise RuntimeError('BF16 is unavailable on this visible CUDA device.')
    return None


def make_loader(dataset, *, batch, workers, device, sampler=None):
    return DataLoader(dataset, batch_size=batch, sampler=sampler, num_workers=workers,
                      pin_memory=device.type == 'cuda', persistent_workers=workers > 0)


def batch_to_device(lr, hr, device):
    if device.type == 'cuda':
        return (lr.to(device, non_blocking=True, memory_format=torch.channels_last),
                hr.to(device, non_blocking=True, memory_format=torch.channels_last))
    return lr.to(device), hr.to(device)


def filter_window(device):
    x = torch.arange(-5, 6, dtype=torch.float32, device=device)
    window = torch.exp(-x.square() / (2 * 1.5 ** 2))
    window /= window.sum()
    horizontal = window.view(1, 1, 1, -1).repeat(3, 1, 1, 1)
    return horizontal, horizontal.transpose(-2, -1).contiguous()


def rgb_scores(pred, target, window):
    pred = pred.float().clamp(0, 1)[..., SCALE:-SCALE, SCALE:-SCALE]
    target = target.float()[..., SCALE:-SCALE, SCALE:-SCALE]
    mse = (pred - target).square().mean(dim=(1, 2, 3))
    psnr = -10 * mse.clamp_min(1e-12).log10()
    horizontal, vertical = window

    def smooth(x):
        return F.conv2d(F.conv2d(x, horizontal, groups=3), vertical, groups=3)

    p, t = smooth(pred), smooth(target)
    pd, td = smooth(pred.square()) - p.square(), smooth(target.square()) - t.square()
    covariance = smooth(pred * target) - p * t
    ssim = ((2 * p * t + .01 ** 2) * (2 * covariance + .03 ** 2)
            / ((p.square() + t.square() + .01 ** 2) * (pd.clamp_min(0) + td.clamp_min(0) + .03 ** 2)))
    return torch.stack((psnr.sum(), ssim.mean(dim=(1, 2, 3)).sum()))


@torch.inference_mode()
def evaluate(model, loader, device, *, report_edges=False):
    model.eval()
    window = filter_window(device)
    edges = StrongEdges(device) if report_edges else None
    keys = ['psnr', 'ssim', 'bicubic_psnr', 'bicubic_ssim']
    if report_edges:
        keys.extend(('edge_precision', 'edge_recall', 'edge_f1'))
    total = torch.zeros(len(keys), dtype=torch.float64, device=device)
    images = 0
    for lr, hr, _ in loader:
        lr, hr = batch_to_device(lr, hr, device)
        prediction = model(lr)
        total[:2] += rgb_scores(prediction, hr, window)
        total[2:4] += rgb_scores(bicubic_rgb(lr), hr, window)
        if edges is not None:
            total[4:] += edges.scores(prediction, edges.reference(hr))
        images += lr.size(0)
    if not images:
        raise ValueError('No examples to evaluate.')
    scores = [float(value) for value in (total / images).tolist()]
    if not all(math.isfinite(value) for value in scores):
        raise RuntimeError('Non-finite validation metrics.')
    return dict(zip(keys, scores)) | {'images': images}


def train_epoch(model, loader, optimizer, scaler, device, dtype, distributed, edge_weight):
    model.train()
    totals = torch.zeros(2, device=device)
    for lr, hr, _, *extras in loader:
        lr, hr = batch_to_device(lr, hr, device)
        mask = extras[0].to(device, non_blocking=True) if extras else None
        optimizer.zero_grad(set_to_none=True)
        context = torch.autocast(device_type=device.type, dtype=dtype) if dtype is not None else nullcontext()
        with context:
            prediction = model(lr)
        loss = robust_loss(prediction, hr, edge_weight, mask)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        totals[0] += loss.detach() * lr.size(0)
        totals[1] += lr.size(0)
    if distributed:
        dist.all_reduce(totals, op=dist.ReduceOp.SUM)
    loss = (totals[0] / totals[1]).item()
    if not math.isfinite(loss):
        raise RuntimeError('Non-finite training loss.')
    return loss


def read_checkpoint(path: Path, device: torch.device) -> dict:
    state = torch.load(path, map_location=device, weights_only=True)
    if state.get('scale') != SCALE:
        raise ValueError(f'Expected an ×4 checkpoint: {path}')
    return state


def save_checkpoint(state: dict, path: Path):
    temporary = path.with_suffix('.part')
    torch.save(state, temporary)
    temporary.replace(path)


def write_history(history, path):
    temporary = path.with_suffix('.part')
    with temporary.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    temporary.replace(path)


def subset(rows, limit):
    if limit < 0:
        raise ValueError('Sample limit cannot be negative.')
    return rows[:limit] if limit else rows


def fit(args):
    require_positive(args, 'epochs', 'batch', 'crop', 'repeats', 'width', 'blocks')
    if not 8 <= args.crop <= LR_SIZE or not 0 <= args.min_lr <= args.lr or args.lr <= 0:
        raise ValueError('Require 8 <= LR crop <= 120 and 0 <= min-lr <= lr.')
    if not 1 <= args.adapter_rank <= 60:
        raise ValueError('adapter-rank must be between 1 and 60.')
    if args.edge_weight < 0 or args.save_every < 0:
        raise ValueError('edge-weight and save-every cannot be negative.')
    if args.edge_regions is not None and args.edge_weight == 0:
        raise ValueError('Aligned gradient supervision requires a positive edge-weight.')
    if args.train_head_only and args.model != 'frair':
        raise ValueError('--train-head-only requires the FraIR model.')
    set_runtime(args)
    world = int(os.environ.get('WORLD_SIZE', '1'))
    rank = int(os.environ.get('RANK', '0'))
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    distributed = world > 1
    device = get_device(args.device, local_rank)
    dtype = get_amp(args.amp, device)
    if distributed:
        backend = 'nccl' if device.type == 'cuda' else 'gloo'
        dist.init_process_group(backend, timeout=timedelta(minutes=10))
    try:
        output = args.output.resolve()
        if rank == 0:
            output.mkdir(parents=True, exist_ok=True)
        ownership = FileLock(output / '.fit.lock', timeout=0) if rank == 0 else nullcontext()
        with ownership:
            fit_loop(args, world, rank, local_rank, device, dtype)
    finally:
        if distributed and dist.is_initialized():
            dist.destroy_process_group()


def fit_loop(args, world, rank, local_rank, device, dtype):
    torch.manual_seed(args.seed)
    pairs, manifest_signature = load_pairs(args.data_root)
    normalization = read_normalization(args.data_root)
    config = {key: getattr(args, key) for key in RESUME_FIELDS}
    if args.train_head_only:
        config['train_head_only'] = True
    edge_regions = None
    if args.edge_regions is not None:
        edge_regions, config['edge_regions_sha256'] = read_edge_regions(args.edge_regions, pairs['train'],
                                                                       manifest_signature)
    report_edges = edge_regions is not None
    model_config = ({'architecture': 'frair', 'adapter_rank': args.adapter_rank} if args.model == 'frair'
                    else {'architecture': 'residual', 'width': args.width, 'blocks': args.blocks})
    initial_checkpoint = args.init_weights or args.init_original_weights
    initial = args.pretrained if args.model == 'frair' and not (args.resume or initial_checkpoint) else None
    if initial is not None and not initial.is_file():
        raise FileNotFoundError(f'{initial}. Run python fetch_pretrained.py or use the offline image.')
    model = make_model(model_config, pretrained=initial).to(device)
    initialized_from = None
    initialized_manifest_signature = None
    if initial_checkpoint:
        initial_signature = (registration_source_signature(args.data_root, manifest_signature)
                             if args.init_original_weights else manifest_signature)
        state = read_checkpoint(initial_checkpoint, torch.device('cpu'))
        if (state['manifest_signature'] != initial_signature or state['normalization'] != normalization
                or state['model_config'] != model_config):
            raise ValueError('Initial weights must match the expected ×4 dataset and model configuration.')
        model.load_state_dict(state['model'])
        initialized_from = str(initial_checkpoint)
        initialized_manifest_signature = initial_signature
        del state
    if args.train_head_only:
        model.train_reconstruction_only()
    if device.type == 'cuda':
        model.to(memory_format=torch.channels_last)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=args.min_lr)
    scaler = torch.amp.GradScaler('cuda', enabled=dtype == torch.float16)
    precision = str(dtype) if dtype is not None else 'float32'
    train = PairedTiles(subset(pairs['train'], args.limit_train), normalization, crop=args.crop, repeats=args.repeats,
                        seed=args.seed, edge_regions=edge_regions)
    sampler = DistributedSampler(train, num_replicas=world, rank=rank, seed=args.seed)
    train_loader = make_loader(train, batch=args.batch, workers=args.workers, device=device, sampler=sampler)
    val = PairedTiles(subset(pairs['val'], args.limit_val), normalization)
    val_loader = make_loader(val, batch=args.eval_batch, workers=args.workers, device=device) if rank == 0 else None
    output = args.output.resolve()
    last_path = output / 'last.pt'
    if last_path.exists() and (not args.resume or args.resume.resolve() != last_path):
        raise FileExistsError(f'{output} already has last.pt. Use --resume with that file or a new --output.')
    if world > 1:
        dist.barrier()
    start_epoch, best_psnr, best_edge_f1, history = 1, -math.inf, -math.inf, []
    if args.resume:
        state = read_checkpoint(args.resume, device)
        previous_config = {'model': 'residual', 'adapter_rank': 4} | state['config']
        if (previous_config != config or state['manifest_signature'] != manifest_signature
                or state['normalization'] != normalization or state['world_size'] != world or state['precision'] != precision):
            raise ValueError('Resume requires the original training settings, device count, precision and ×4 dataset.')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        scaler.load_state_dict(state['scaler'])
        start_epoch = state['epoch'] + 1
        best_psnr, history = state['best_psnr'], state['history']
        best_edge_f1 = state.get('best_edge_f1', -math.inf)
        initialized_from = state.get('initialized_from')
        initialized_manifest_signature = state.get('initialized_manifest_signature')
    wrapped = model
    if world > 1:
        indices = [local_rank] if device.type == 'cuda' else None
        wrapped = DistributedDataParallel(model, device_ids=indices, broadcast_buffers=False)
    if rank == 0:
        trainable_count = sum(p.numel() for p in trainable)
        parameter_count = sum(p.numel() for p in model.parameters())
        print(f'model={args.model} trainable={trainable_count:,}/{parameter_count:,} '
              f'train={len(train.pairs)} val={len(val)} GPUs/processes={world} device={device.type} precision={precision} '
              f'LR crop={args.crop} effective batch={args.batch * world} epochs={args.epochs}', flush=True)
        if args.train_head_only:
            print('train_scope=reconstruction_head', flush=True)
        if report_edges:
            covered = sum(bool(edge_regions[pair.id]) for pair in train.pairs)
            print(f'aligned_edge_tiles={covered}/{len(train.pairs)} edge_weight={args.edge_weight}', flush=True)
        if args.init_original_weights:
            print(f'original_dataset={initialized_manifest_signature} registered_dataset={manifest_signature}', flush=True)
        if initial_checkpoint:
            baseline = evaluate(model, val_loader, device, report_edges=report_edges)
            edge_line = f" edge F1={baseline['edge_f1']:.4f}" if report_edges else ''
            print(f"initial val PSNR={baseline['psnr']:.3f} dB SSIM={baseline['ssim']:.4f}{edge_line}", flush=True)
        if start_epoch > args.epochs:
            print(f'Checkpoint already completed epoch {args.epochs}.', flush=True)
    for epoch in range(start_epoch, args.epochs + 1):
        start = perf_counter()
        sampler.set_epoch(epoch)
        train.set_epoch(epoch)
        lr = optimizer.param_groups[0]['lr']
        loss = train_epoch(wrapped, train_loader, optimizer, scaler, device, dtype, world > 1, args.edge_weight)
        scheduler.step()
        if rank == 0:
            scores = evaluate(model, val_loader, device, report_edges=report_edges)
            improved = scores['psnr'] > best_psnr
            best_psnr = max(scores['psnr'], best_psnr)
            improved_edges = report_edges and scores['edge_f1'] > best_edge_f1
            if improved_edges:
                best_edge_f1 = scores['edge_f1']
            row = {'epoch': epoch, 'lr': lr, 'train_loss': loss, **scores, 'seconds': round(perf_counter() - start, 2)}
            history.append(row)
            weights = model.state_dict()
            state = {'scale': SCALE, 'model_config': model_config, 'model': weights, 'normalization': normalization,
                     'epoch': epoch, 'best_psnr': best_psnr, 'history': history, 'config': config,
                     'manifest_signature': manifest_signature, 'optimizer': optimizer.state_dict(),
                     'scheduler': scheduler.state_dict(), 'scaler': scaler.state_dict(), 'world_size': world, 'precision': precision}
            if initialized_from is not None:
                state['initialized_from'] = initialized_from
            if initialized_manifest_signature is not None:
                state['initialized_manifest_signature'] = initialized_manifest_signature
            if report_edges:
                state['best_edge_f1'] = best_edge_f1
            if improved:
                save_checkpoint(state, output / 'best.pt')
            if improved_edges:
                save_checkpoint(state, output / 'best_edge.pt')
            save_checkpoint(state, last_path)
            if args.save_every and epoch % args.save_every == 0:
                save_checkpoint(state, output / f'epoch_{epoch:03}.pt')
            write_history(history, output / 'metrics.csv')
            edge_line = f" edge F1={scores['edge_f1']:.4f} recall={scores['edge_recall']:.4f}" if report_edges else ''
            print(f"epoch {epoch:03}/{args.epochs} loss={loss:.5f} val PSNR={scores['psnr']:.3f} dB "
                  f"SSIM={scores['ssim']:.4f} bicubic={scores['bicubic_psnr']:.3f} dB{edge_line} seconds={row['seconds']}",
                  flush=True)
        if world > 1:
            dist.barrier()


def run_eval(args):
    set_runtime(args)
    if int(os.environ.get('WORLD_SIZE', '1')) != 1:
        raise ValueError('Run evaluation with a single Python process.')
    device = get_device(args.device)
    state = read_checkpoint(args.checkpoint, device)
    pairs, data_signature = load_pairs(args.data_root)
    if state['manifest_signature'] != data_signature or state['normalization'] != read_normalization(args.data_root):
        raise ValueError('Evaluation dataset does not match the checkpoint ×4 manifest and normalization.')
    model = make_model(state['model_config']).to(device)
    model.load_state_dict(state['model'])
    loader = make_loader(PairedTiles(subset(pairs[args.split], args.limit), state['normalization']),
                         batch=args.eval_batch, workers=args.workers, device=device)
    scores = evaluate(model, loader, device)
    print(f"{args.split} count={scores['images']} PSNR={scores['psnr']:.3f} dB SSIM={scores['ssim']:.4f} "
          f"bicubic PSNR={scores['bicubic_psnr']:.3f} dB SSIM={scores['bicubic_ssim']:.4f}")


def check_data(args):
    pairs, signature = load_pairs(args.data_root)
    normalization = read_normalization(args.data_root)
    for name, group in pairs.items():
        for pair in group if args.all else group[:1]:
            read_pair(pair)
        print(f'{name}: {len(group)} paired tiles')
    print(f'LR normalization: {normalization}; ×4 manifest signature: {signature}')
    print(f'PyTorch={torch.__version__} CUDA runtime={torch.version.cuda} CUDA devices={torch.cuda.device_count()} '
          f'NCCL={dist.is_nccl_available()}')
    for index in range(torch.cuda.device_count()):
        print(f'GPU {index}: {torch.cuda.get_device_name(index)}')


if __name__ == '__main__':
    arguments = build_parser().parse_args()
    {'check': check_data, 'fit': fit, 'eval': run_eval}[arguments.command](arguments)
