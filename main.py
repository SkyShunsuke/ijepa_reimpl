# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import argparse

import multiprocessing as mp

import pprint
import yaml

from src.utils.distributed import init_distributed
from src.train import main as pretrain_main
from src.linear_probing import main as linear_probe_main
from src.evaluation import main as eval_main

import deepspeed

parser = argparse.ArgumentParser()
parser = deepspeed.add_config_arguments(parser)
parser.add_argument(
    '--task', type=str, choices=['pretrain', 'linear_probe', 'eval'], default='pretrain',
    help='which mode to run')
parser.add_argument(
    '--fname', type=str,
    help='name of config file to load',
    default='configs.yaml')
parser.add_argument(
    '--devices', type=str, nargs='+', default=['cuda:0'],
    help='which devices to use on local machine')
parser.add_argument('--local_rank', type=int, default=-1,
                    help='local rank passed from deepspeed launcher')

def process_main(rank, fname, world_size, devices):
    
    import torch
    if args.local_rank >= 0:
        torch.cuda.set_device(args.local_rank)

    import logging
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    
    if rank == 0:
        logger.info(f'Using devices: {devices}')
    else:
        logger.setLevel(logging.ERROR)

    # -- load script params
    params = None
    with open(fname, 'r') as y_file:
        params = yaml.load(y_file, Loader=yaml.FullLoader)
        pp = pprint.PrettyPrinter(indent=4)
        pp.pprint(params)

    # world_size, rank = init_distributed(rank_and_world_size=(rank, world_size))
    params['local_rank'] = rank
    params['world_size'] = world_size
    
    if args.task == "pretrain":
        pretrain_main(args=params)
    elif args.task == "linear_probe":
        linear_probe_main(args=params)
    elif args.task == "eval":
        eval_main(args=params)
    else:
        pass    
    
if __name__ == '__main__':
    args = parser.parse_args()

    num_gpus = len(args.devices)
    process_main(
        args.local_rank, args.fname, num_gpus, args.devices
    )
