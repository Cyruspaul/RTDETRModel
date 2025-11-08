"""
Copyright (c) 2025 int11. All Rights Reserved.
"""

import argparse
import os
import sys
import time
import math
import datetime
from typing import Iterable
import pandas as pd
import torch
from torch.amp import GradScaler
import torch.optim.lr_scheduler as lr_schedulers
import torch.amp
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from transformers.utils.chat_template_utils import returns_re

from src.zoo import rtdetr_criterion
from src.data.coco.coco_eval import CocoEvaluator
from src.data.coco.coco_utils import get_coco_api_from_dataset
from src.misc import MetricLogger, SmoothedValue, reduce_dict
from src.optim.ema import ModelEMA
from src.nn.rtdetr.rtdetr_postprocessor import RTDETRPostProcessor
from src.nn.rtdetr.utils import *
import src.misc.dist_utils as dist_utils


def fit(model, 
        weight_path, 
        optimizer, 
        save_dir,
        train_dataloader, 
        val_dataloader,
        criterion,
        epoch=73,
        use_amp=True,
        use_ema=True, num_classes=80,summary_writer:SummaryWriter=None,version="r18",postprocessor:RTDETRPostProcessor=None):

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    scaler = GradScaler(device=device) if use_amp == True else None
    ema_model = ModelEMA(model, decay=0.9999, warmups=2000) if use_ema == True else None
    lr_scheduler = lr_schedulers.MultiStepLR(optimizer=optimizer, milestones=[1000], gamma=0.1) 

    last_epoch = 0
    if weight_path != None:
        last_epoch = load_tuning_state(weight_path, model, ema_model)



    model.to(device)
    ema_model.to(device) if use_ema == True else None
    criterion.to(device)  
    
    #dist wrap modeln loader must do after model.to(device)
    if dist_utils.is_dist_available_and_initialized():
        train_dataloader = dist_utils.warp_loader(train_dataloader)
        val_dataloader = dist_utils.warp_loader(val_dataloader)
        model = dist_utils.warp_model(model, find_unused_parameters=False, sync_bn=True)

    
    print("Start training")
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print('number of params:', n_parameters)

    start_time = time.time()

    sys.stdout = Tee(os.path.join(save_dir, f'{version}.txt'))
    for epoch in range(last_epoch + 1, epoch):
        # sys.stdout = Tee(os.path.join(save_dir, f'{epoch}.txt'))

        bestmap=0.0
        # set dataloader epoch parameter
        train_dataloader.sampler.set_epoch(epoch) if dist_utils.is_dist_available_and_initialized() else train_dataloader.set_epoch(epoch)
        
        train_stats = train_one_epoch(model, criterion, train_dataloader, optimizer, device, epoch, max_norm=0.1, print_freq=1, ema=ema_model, scaler=scaler,version=version)

        lr_scheduler.step()


        # The val function during training is always use_ema=False flag to skip the logic of fetching ema files
        module = ema_model.module if use_ema == True else model
        test_stats, coco_evaluator = val(model=module, weight_path =None, criterion=criterion, val_dataloader=val_dataloader, num_classes=num_classes,
                                         use_ema=use_ema, use_amp=use_amp, postprocessor=postprocessor)


        train_stats.update(test_stats['coco_eval_bbox'])

        # @TODO save model base on best map
        if bestmap < train_stats['AP_all']:
            bestmap = train_stats['AP_all']
            dist_utils.save_on_master(state_dict(epoch, model, ema_model), os.path.join(save_dir, f'best.pth'))

        # @TODO Add metrics to tensorboard
        for k, v in train_stats.items():
            summary_writer.add_scalar(k, round(v,6), epoch)
            # 仅在主进程保存，避免分布式训练时重复写入
        if not dist_utils.is_dist_available_and_initialized() or dist_utils.is_main_process():
            # 新增：保存统计数据到CSV
            csv_save_path = os.path.join(save_dir, f'training_metrics{version}.csv')
            save_loss_to_csv(epoch=epoch,metrics=train_stats,save_path=csv_save_path)

        
    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Training time {}'.format(total_time_str))
    sys.stdout.close()

def train_one_epoch(model: torch.nn.Module, 
                    criterion: torch.nn.Module,
                    data_loader: Iterable, 
                    optimizer: torch.optim.Optimizer,
                    device: torch.device, 
                    epoch: int, 
                    print_freq: int,
                    max_norm: float = 0,
                    ema=None, 
                    scaler=None, version=1):
    model.train()
    criterion.train()

    # metric_logger = MetricLogger(data_loader, header=f'Epoch: [{epoch}]', print_freq=print_freq)
    # metric_logger.add_meter('lr', SmoothedValue(window_size=1, fmt='{value:.6f}'))


    if not os.path.exists(f'./output/{version}/bacthloss'):
        os.open(f'./output/{version}/bacthloss')

    with tqdm(total=len(data_loader), smoothing=1.0) as pbar:
        pbar.set_description(f'Epoch: [{epoch}]', refresh=True)
        loss_dict_res = []
        for samples, targets in data_loader:
            samples = samples.to(device)
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            #amp
            if scaler != None:
                with torch.autocast(device_type=device.type, cache_enabled=True, enabled=device.type == 'cuda'):
                    outputs = model(samples, targets)
                loss_dict = criterion(outputs, targets)

                loss = sum(loss_dict.values())
                scaler.scale(loss).backward()

                if max_norm > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)

                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
            else:
                outputs = model(samples, targets)
                loss_dict = criterion(outputs, targets)

                loss = sum(loss_dict.values())
                optimizer.zero_grad()
                loss.backward()

                if max_norm > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)

                optimizer.step()

            # ema
            if ema != None:
                ema.update(model)

            loss_dict_reduced = reduce_dict(loss_dict)
            loss_value = sum(loss_dict_reduced.values())

            loss_calculator = process_loss_dict(loss_dict)

            batch=0
            save_loss_to_dataframe(loss_calculator, loss_dict_res, iteration=batch, epoch=epoch)
            # metric_logger.update(loss=loss_value, lr=optimizer.param_groups[0]["lr"])
            batch+=1

            if not math.isfinite(loss_value.cpu().detach().numpy()):
                print("Loss is {}, stopping training".format(loss_value))
                print(loss_dict_reduced)
                sys.exit(1)
            pbar.set_postfix({'loss': loss_value.cpu().detach().numpy(), 'lr': optimizer.param_groups[0]["lr"]}, refresh=True)
            pbar.update()
        df = pd.DataFrame(loss_dict_res)
        directory = f'./output/{version}/bacthloss/Epoch_{epoch}trainloss.csv'
        df.to_csv(directory)
        epoch_losses:pd.DataFrame = df.groupby('epoch')[['main_loss_bbox', 'main_loss_ce', 'main_loss_giou', 'main_loss_vfl', 'total_aux_loss_vfl', 'total_aux_loss_bbox',
                                            'total_aux_loss_bbox','total_aux_loss_bbox','total_aux_loss_giou','total_aux_loss_ce','total_aux_loss','total_dn_loss_vfl',
                                            'total_dn_loss_bbox','total_dn_loss_ce','total_dn_loss_giou','total_dn_loss','main_total_loss','overall_total_loss']].mean()
        metrics = epoch_losses.iloc[0].to_dict()
        metrics.update({'lr': optimizer.param_groups[0]["lr"]})

        return metrics

import csv
import os
import re
from typing import Dict, Any
def process_loss_dict(loss_dict: Dict[str, Any]) -> Dict[str, float]:
    """
    Convert the raw loss dict into a structured metrics dict with:
    - Main losses (e.g., "main_loss_bbox")
    - Per-level aux/dn losses (e.g., "aux_level_0_loss_ce")
    - Total aux/dn losses per type (e.g., "total_aux_loss_giou")
    - Overall totals (e.g., "total_aux_loss", "overall_total_loss")
    """
    metrics = {}

    # Regex patterns to parse loss keys
    aux_pattern = re.compile(r"loss_(\w+)_aux_(\d+)")  # Matches "loss_bbox_aux_0" → ("bbox", "0")
    dn_pattern = re.compile(r"loss_(\w+)_dn_(\d+)")  # Matches "loss_ce_dn_2" → ("ce", "2")

    # Track totals for aux/dn losses (per type and overall)
    aux_totals = {}  # e.g., {"bbox": 0.0, "ce": 0.0, ..., "total": 0.0}
    dn_totals = {}  # e.g., {"giou": 0.0, "vfl": 0.0, ..., "total": 0.0}

    # Process each loss in the dict
    for key, tensor in loss_dict.items():
        # Convert tensor to float (handle gradients and dtypes)
        value = tensor.item()

        # Case 1: Main loss (no _aux or _dn suffix)
        if "_aux_" not in key and "_dn_" not in key:
            loss_type = key.replace("loss_", "")  # e.g., "loss_bbox" → "bbox"
            metrics[f"main_loss_{loss_type}"] = round(value, 4)
            continue

        # Case 2: Auxiliary loss (e.g., "loss_bbox_aux_0")
        aux_match = aux_pattern.match(key)
        if aux_match:
            loss_type, level = aux_match.groups()  # ("bbox", "0")
            # Add per-level metric
            metrics[f"aux_level_{level}_loss_{loss_type}"] = round(value, 4)
            # Update aux totals for this loss type
            if loss_type not in aux_totals:
                aux_totals[loss_type] = 0.0
            aux_totals[loss_type] += value
            continue

        # Case 3: Denoising loss (e.g., "loss_ce_dn_2")
        dn_match = dn_pattern.match(key)
        if dn_match:
            loss_type, level = dn_match.groups()  # ("ce", "2")
            # Add per-level metric
            metrics[f"dn_level_{level}_loss_{loss_type}"] = round(value, 4)
            # Update dn totals for this loss type
            if loss_type not in dn_totals:
                dn_totals[loss_type] = 0.0
            dn_totals[loss_type] += value
            continue

    # Add total aux losses per type (e.g., "total_aux_loss_bbox")
    aux_total = 0.0
    for loss_type, total in aux_totals.items():
        metrics[f"total_aux_loss_{loss_type}"] = round(total, 4)
        aux_total += total
    metrics["total_aux_loss"] = round(aux_total, 4)  # Total of all aux losses

    # Add total dn losses per type (e.g., "total_dn_loss_vfl")
    dn_total = 0.0
    for loss_type, total in dn_totals.items():
        metrics[f"total_dn_loss_{loss_type}"] = round(total, 4)
        dn_total += total
    metrics["total_dn_loss"] = round(dn_total, 4)  # Total of all dn losses

    # Compute overall total loss (main + aux + dn)
    main_total = sum(v for k, v in metrics.items() if k.startswith("main_loss_"))
    metrics["main_total_loss"] = round(main_total, 4)  # Total of main losses
    metrics["overall_total_loss"] = round(main_total + aux_total + dn_total, 4)

    return metrics


def save_loss_to_dataframe(loss_dict, data_list=None, iteration=None, epoch=None):
    """
    Save loss metrics from a dictionary to a list for later conversion to a DataFrame.

    Args:
        loss_dict (dict): Dictionary containing loss tensors (e.g., {'loss_bbox': tensor(...), ...}).
        data_list (list, optional): List to append loss data to. If None, a new list is created.
        iteration (int, optional): Iteration number to include in the DataFrame.

    Returns:
        list: Updated list containing loss data dictionaries.
    """
    if data_list is None:
        data_list = []

    # Extract scalar values from tensors
    row = {}
    if iteration is not None:
        row['iteration'] = iteration
        row['epoch'] = epoch
    for key, value in loss_dict.items():
        if isinstance(value, torch.Tensor):
            row[key] = value.detach().cpu().item()  # Detach, move to CPU, get scalar
        else:
            row[key] = value

    data_list.append(row)
    return data_list

def save_loss_to_csv(epoch: int, metrics: Dict[str, float], save_path: str):
    row = {"epoch": epoch, **metrics}  # Combine epoch with all metrics
    file_exists = os.path.isfile(save_path)

    with open(save_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if not file_exists:
            writer.writeheader()  # Write header once
        writer.writerow(row)

#TODO This function too complex and slow because it from original repository, need to refactor
@torch.no_grad()
def val(model, weight_path, val_dataloader, criterion, use_amp=True, use_ema=True,num_classes=80, postprocessor: RTDETRPostProcessor =None):
    if weight_path != None:
        state = torch.hub.load_state_dict_from_url(weight_path, map_location='cpu') if 'http' in weight_path else torch.load(weight_path, map_location='cpu')
        if use_ema == True:
            model.load_state_dict(state['ema']['module'], strict=False)
        else:
            model.load_state_dict(state['model'], strict=False)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    criterion.to(device)

    if dist_utils.is_dist_available_and_initialized():
        val_dataloader = dist_utils.warp_loader(val_dataloader)
        model = dist_utils.warp_model(model, find_unused_parameters=False, sync_bn=True)
    
    model.eval()
    criterion.eval()

    base_ds = get_coco_api_from_dataset(val_dataloader.dataset)


    coco_evaluator = CocoEvaluator(base_ds, ['bbox'])
    iou_types = coco_evaluator.iou_types
    metric_logger = MetricLogger(val_dataloader, header='Test:',)
    with tqdm(initial=0, total=len(val_dataloader), colour='green') as pbar:
        pbar.set_description('Test: ', refresh=True)
        for samples, targets in metric_logger.log_every():
            samples = samples.to(device)
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            with torch.autocast(device_type=device.type, enabled=use_amp == True and device.type == 'cuda'):
                outputs = model(samples)

            orig_target_sizes = torch.stack([t["orig_size"] for t in targets], dim=0)
            results = postprocessor(outputs, orig_target_sizes)

            res = {target['image_id'].item(): output for target, output in zip(targets, results)}
            if coco_evaluator is not None:
                coco_evaluator.update(res)


        metric_logger.synchronize_between_processes()
        print("Averaged stats:", metric_logger)
        if coco_evaluator is not None:
            coco_evaluator.synchronize_between_processes()

        if coco_evaluator is not None:
            coco_evaluator.accumulate()
            coco_evaluator.summarize()

        stats = {}

        if coco_evaluator is not None:
            if 'bbox' in iou_types:
                stats['coco_eval_bbox'] = coco_evaluator.coco_eval['bbox'].stats_as_dict
            if 'segm' in iou_types:
                stats['coco_eval_masks'] = coco_evaluator.coco_eval['segm'].stats.tolist()

        for k, vals in stats['coco_eval_bbox'].items():
            stats['coco_eval_bbox'][k] = round(vals, 5)
            metric_logger.add_meter(k, stats['coco_eval_bbox'][k])
        pbar.set_postfix({'AR_all': stats['coco_eval_bbox']['AR_all'], 'AR_50': stats['coco_eval_bbox']['AR_50'],
                          'AR_75': stats['coco_eval_bbox']['AR_75'], 'AP_all': stats['coco_eval_bbox']['AP_all'],
                          'AP_50': stats['coco_eval_bbox']['AP_50'], 'AP_75': stats['coco_eval_bbox']['AP_75'], },
                         refresh=True)
    return stats, coco_evaluator


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')


class Tee:
    def __init__(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        log_file = open(path, 'w')
        self.file = log_file
        self.stdout = sys.stdout

    def write(self, obj):
        self.file.write(obj)
        self.file.flush()
        self.stdout.write(obj)
        self.stdout.flush()


    def flush(self):
        self.file.flush()
        self.stdout.flush()

    def close(self):
        sys.stdout = sys.__stdout__  # Restore original stdout
        self.file.close()