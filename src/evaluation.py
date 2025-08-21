# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import os

# -- FOR DISTRIBUTED TRAINING ENSURE ONLY 1 DEVICE VISIBLE PER PROCESS
try:
    # -- WARNING: IF DOING DISTRIBUTED TRAINING ON A NON-SLURM CLUSTER, MAKE
    # --          SURE TO UPDATE THIS TO GET LOCAL-RANK ON NODE, OR ENSURE
    # --          THAT YOUR JOBS ARE LAUNCHED WITH ONLY 1 DEVICE VISIBLE
    # --          TO EACH PROCESS
    os.environ['CUDA_VISIBLE_DEVICES'] = os.environ['SLURM_LOCALID']
except Exception:
    pass

import copy
import logging
import sys
import yaml

import numpy as np

import torch
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel

from src.masks.multiblock import MaskCollator as MBMaskCollator
from src.masks.utils import apply_masks
from src.utils.distributed import (
    init_distributed,
    AllReduce
)
from src.utils.logging import (
    CSVLogger,
    gpu_timer,
    grad_logger,
    AverageMeter)
from src.utils.tensors import repeat_interleave_batch
from src.datasets.imagenet1k import make_imagenet1k

from src.helper import (
    load_checkpoint,
    init_model,
    init_opt_probing)
from src.transforms import make_transforms
from src.utils.schedulers import StepDecaySchedule
import deepspeed
from deepspeed.utils.zero_to_fp32 import get_fp32_state_dict_from_zero_checkpoint

# --
log_timings = True
log_freq = 10
checkpoint_freq = 50
# --

_GLOBAL_SEED = 0
np.random.seed(_GLOBAL_SEED)
torch.manual_seed(_GLOBAL_SEED)
torch.backends.cudnn.benchmark = True

logging.basicConfig(stream=sys.stdout, level=logging.INFO)
logger = logging.getLogger()

class IJEPAModel(torch.nn.Module):  
    def __init__(self, encoder, predictor, target_encoder=None):
        super(IJEPAModel, self).__init__()
        self.encoder = encoder
        self.predictor = predictor
        self.target_encoder = target_encoder
        
        if target_encoder is not None:
            for p in target_encoder.parameters():
                p.requires_grad = False

    def forward_target(self, x, masks_enc, masks_pred):
        with torch.no_grad():
            h = self.target_encoder(x)
            h = F.layer_norm(h, (h.size(-1),))  # normalize over feature-dim
            B = len(h)
            # -- create targets (masked regions of h)
            h = apply_masks(h, masks_pred)
            h = repeat_interleave_batch(h, B, repeat=len(masks_enc))
            return h
        
    def forward_context(self, x, masks_enc, masks_pred):
        z = self.encoder(x, masks_enc)
        z = self.predictor(z, masks_enc, masks_pred)
        return z
    
    def forward(self, x, masks_enc, masks_pred):
        h = self.forward_target(x, masks_enc, masks_pred)
        z = self.forward_context(x, masks_enc, masks_pred)
        return z, h
    
    def momentum_update(self, momentum):
        with torch.no_grad():
            for param_q, param_k in zip(self.encoder.parameters(), self.target_encoder.parameters()):
                param_k.data.mul_(momentum).add_((1.-momentum) * param_q.detach().data)

class LinearProbingModel(torch.nn.Module):
    def __init__(self, ijepa, num_classes=1000):
        super(LinearProbingModel, self).__init__()
        self.ijepa = ijepa

        for n, p in ijepa.named_parameters():
            p.requires_grad = False
        self.ijepa.eval()

        self.head = torch.nn.Linear(ijepa.encoder.embed_dim, num_classes)

    def forward(self, x, mode="last"):
        if mode == "last":
            with torch.no_grad():
                h = self.ijepa.target_encoder(x)
                h = torch.mean(h, dim=1)
                h = F.layer_norm(h, (h.size(-1),))  # normalize over feature-dim
        return self.head(h)
    
def calculate_acc(preds, labels):
    """
    Calculate accuracy.
    """
    if isinstance(preds, torch.Tensor):
        preds = preds.cpu().numpy()
    if isinstance(labels, torch.Tensor):
        labels = labels.cpu().numpy()
    
    correct = np.sum(preds == labels)
    return correct / len(preds)
    
def calculate_topk_acc(preds, labels, k=1):
    """
    Calculate top-k accuracy.
    """
    if isinstance(preds, torch.Tensor):
        preds = preds.cpu().numpy()
    if isinstance(labels, torch.Tensor):
        labels = labels.cpu().numpy()
    
    correct = 0
    for pred, label in zip(preds, labels):
        if label in pred[:k]:
            correct += 1
    return correct / len(preds)

def main(args, resume_preempt=False):
    
    # ----------------------------------------------------------------------- #
    #  PASSED IN PARAMS FROM CONFIG FILE
    # ----------------------------------------------------------------------- #

    # -- META
    use_bfloat16 = args['meta']['use_bfloat16']
    model_name = args['meta']['model_name']
    checkpoint_file = args['meta']['checkpoint_file']
    copy_data = args['meta']['copy_data']
    pred_depth = args['meta']['pred_depth']
    pred_emb_dim = args['meta']['pred_emb_dim']
    
    # --
    batch_size = args['data']['batch_size']
    pin_mem = args['data']['pin_mem']
    num_workers = args['data']['num_workers']
    root_path = args['data']['root_path']
    image_folder = args['data']['image_folder']
    crop_size = args['data']['crop_size']
    crop_scale = args['data']['crop_scale']
    patch_size = args['data']['patch_size']

    # -- init model
    encoder, predictor = init_model(
        device="cuda",
        patch_size=patch_size,
        crop_size=crop_size,
        pred_depth=pred_depth,
        pred_emb_dim=pred_emb_dim,
        model_name=model_name)
    target_encoder = copy.deepcopy(encoder)
    ijepa = IJEPAModel(encoder, predictor, target_encoder)

    # -- make linear probing model
    model = LinearProbingModel(ijepa, num_classes=1000)
    
    # -- Load checkpoint
    state_dict = torch.load(checkpoint_file, map_location='cpu', weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    # -- make data transforms
    transform = make_transforms(
        crop_size=crop_size,
        crop_scale=crop_scale,
    )

    # -- init data-loaders/samplers
    _, supervised_loader, supervised_sampler = make_imagenet1k(
            transform=transform,
            batch_size=batch_size,
            collator=None,
            pin_mem=pin_mem,
            training=False,
            num_workers=num_workers,
            world_size=1,
            rank=0,
            root_path=root_path,
            image_folder=image_folder,
            copy_data=copy_data,
            drop_last=False,
        )
    ipe = len(supervised_loader)
    
    device = "cuda:0"
    model.to(device)

    # -- EVALUATION LOOP
    logger.info('Starting evaluation...')

    from tqdm import tqdm
    
    all_preds = []
    all_gts = []
    for itr, udata in tqdm(enumerate(supervised_loader), total=len(supervised_loader)):

        def load_imgs():
            # -- unsupervised imgs
            imgs = udata[0].to(device, non_blocking=True, dtype=torch.bfloat16 if use_bfloat16 else torch.float32)
            labels = udata[1].to(device, non_blocking=True)
            return (imgs, labels)
        imgs, labels = load_imgs()

        @torch.no_grad()
        def eval_step():
            logits = model(imgs)
            preds = logits.argmax(dim=1)
            return preds
        preds = eval_step()
        all_preds.append(preds.cpu().numpy())
        all_gts.append(labels.cpu().numpy())

    all_preds = np.concatenate(all_preds, axis=0)
    all_gts = np.concatenate(all_gts, axis=0)
    
    # -- Calculate Metrics
    top1_acc = calculate_acc(all_preds, all_gts)
    logger.info(f'Top-1 Accuracy: {top1_acc:.4f}')

if __name__ == "__main__":
    main()
