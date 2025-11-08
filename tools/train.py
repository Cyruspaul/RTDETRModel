"""
Copyright (c) 2025 int11. All Rights Reserved.
"""

import os
import sys

from src.nn.rtdetr import RTDETRPostProcessor

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from src import zoo
from utils import fit, val, str2bool
from src.data.coco.coco_dataset import CocoDetection
from src.misc import dist_utils
from src.data.dataloader import DataLoader, BatchImageCollateFuncion
import argparse
from torch.utils.tensorboard import SummaryWriter
import datetime

def main(version = 'training'):
    args = parser.parse_args()


    dist_utils.init_distributed()
    
    model = getattr(zoo.model, args.model_type)(num_queries=args.num_queries, num_classes=args.num_classes)
    optimizer = getattr(zoo.optimizer, args.model_type)(model)
    criterion = zoo.criterion.rtdetr_criterion(num_classes=args.num_classes)
    postprocessor = RTDETRPostProcessor(num_top_queries=args.num_queries,remap_mscoco_category=False)

    
    #TODO There is a slow on a dataset that is not a CocoDetection class, need to fix this
    val_dataset = zoo.coco_val_dataset(
        img_folder=os.path.join(args.dataset_dir, "val/images"),
        ann_file=os.path.join(args.dataset_dir, "val_annotations.json"),
        dataset_class=CocoDetection)
    val_dataloader = DataLoader(dataset=val_dataset, batch_size=args.batch_size, num_workers=args.num_workers, shuffle=False, drop_last=False, 
                                collate_fn=BatchImageCollateFuncion())

    if args.val:
        val(model=model,
            criterion=criterion,
            weight_path=args.weight_path, 
            val_dataloader=val_dataloader,
            use_amp=args.amp,
            use_ema=args.ema, version=version,num_classes=args.num_classes,postprocessor=postprocessor)
    else:
        train_dataset = zoo.coco_train_dataset(
            img_folder=os.path.join(args.dataset_dir, "train/images"),
            ann_file=os.path.join(args.dataset_dir, "train_annotations.json"),)
        train_dataloader = DataLoader(dataset=train_dataset, batch_size=args.batch_size, num_workers=args.num_workers, shuffle=True, drop_last=True, 
                                      collate_fn=BatchImageCollateFuncion(scales=[480, 512, 544, 576, 608, 640, 640, 640, 672, 704, 736, 768, 800], stop_epoch=71))

        summary_writer = SummaryWriter(log_dir=f'../output/summary/{version}')
        fit(
            model=model, 
            criterion=criterion,
            weight_path=args.weight_path,
            optimizer=optimizer, 
            save_dir=args.save_dir, 
            train_dataloader=train_dataloader, 
            val_dataloader=val_dataloader, 
            use_amp=args.amp, 
            use_ema=args.ema, 
            epoch=args.epoch, num_classes=args.num_classes,
                summary_writer= summary_writer, version=version, postprocessor=postprocessor)


if __name__ == '__main__':
    version = datetime.datetime.now().strftime("%H%M%S")

    parser = argparse.ArgumentParser()
    parser.add_argument('--weight_path', '-w', type=str, default=None,
                        help='path to the weight file (default: None)')

    parser.add_argument('--save_dir', '-s', type=str, default=f'output/09repvit_{version}',
                        help='path to the weight save directory (default: output/rtdetr_r18vd_6x_coco)')

    # parser.add_argument('--dataset_dir', type=str, default='/home/paul/Documents/Coding/dataset/',
    #                     help='path to the dataset directory (default: dataset/coco)'
    #                     'This is the directory that must contains the train2017, val2017, annotations folder')

    parser.add_argument('--dataset_dir', type=str, default='/home/paul/Documents/Coding/MINES',
                        help='path to the dataset directory (default: dataset/coco)'
                        'This is the directory that must contains the train, val, annotations folder')

    parser.add_argument('--batch_size', type=int, default=20,
                        help='mini-batch size (default: 4), this is the total '
                         'batch size of all GPUs on the current node when '
                         'using Data Parallel or Distributed Data Parallel')

    parser.add_argument('--num_workers', type=int, default=10,
                        help='number of data loading workers (default: 0)')

    parser.add_argument('--val', type=str2bool, default=False,
                        help='if True, only evaluate the model (default: False)')

    parser.add_argument('--amp', type=str2bool, default=True,
                        help='When GPU is available, use Automatic Mixed Precision (default: True)')
    
    parser.add_argument('--ema', type=str2bool, default=True,
                        help='Use Exponential Moving Average (default: True)')

    parser.add_argument('--epoch', type=int, default=72,
                        help='When test-only is False, this is the number of epochs to train (default: 100)')

    parser.add_argument('--num_classes', type=int, default=5,
                        help='When test-only is False, this is the number of epochs to train (default: 100)')
    parser.add_argument('--num_queries', type=int, default=300)

    parser.add_argument('--model_type', type=str, default='repvit',
                        choices=['repvit','r18vd', 'r34vd', 'r50vd', 'r50vd_m', 'r101vd'],
                        help='choose the model type (default: r18vd)')

    main(version)