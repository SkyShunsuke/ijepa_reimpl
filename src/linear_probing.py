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
checkpoint_freq = 5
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
                # normalize
                h = F.layer_norm(h, (h.size(-1),))  # normalize over feature-dim
        return self.head(h)

def main(args, resume_preempt=False):
    
    # ----------------------------------------------------------------------- #
    #  PASSED IN PARAMS FROM CONFIG FILE
    # ----------------------------------------------------------------------- #

    # -- META
    use_bfloat16 = args['meta']['use_bfloat16']
    model_name = args['meta']['model_name']
    checkpoint_dir = args['meta']['checkpoint_dir']
    checkpoint_tag = args['meta']['checkpoint_tag']
    checkpoint_file = args['meta']['checkpoint_file']
    copy_data = args['meta']['copy_data']
    pred_depth = args['meta']['pred_depth']
    pred_emb_dim = args['meta']['pred_emb_dim']
    
    # -- DATA
    use_gaussian_blur = args['data']['use_gaussian_blur']
    use_horizontal_flip = args['data']['use_horizontal_flip']
    use_color_distortion = args['data']['use_color_distortion']
    color_jitter = args['data']['color_jitter_strength']
    # --
    batch_size = args['data']['batch_size']
    pin_mem = args['data']['pin_mem']
    num_workers = args['data']['num_workers']
    root_path = args['data']['root_path']
    image_folder = args['data']['image_folder']
    crop_size = args['data']['crop_size']
    crop_scale = args['data']['crop_scale']
    patch_size = args['data']['patch_size']

    # -- OPTIMIZATION
    optimizer_name = args['optimization']['optimizer']
    ipe_scale = args['optimization']['ipe_scale']  # scheduler scale factor (def: 1.0)
    wd = float(args['optimization']['weight_decay'])
    num_epochs = args['optimization']['epochs']
    start_lr = args['optimization']['start_lr']
    div_lr = args['optimization']['div_lr']  # divide lr by this factor
    div_lr_epoch = args['optimization']['div_lr_epoch']

    # -- LOGGING
    folder = args['logging']['folder']
    tag = args['logging']['write_tag']

    dump = os.path.join(folder, 'params-lb.yaml')
    with open(dump, 'w') as f:
        yaml.dump(args, f)
    # ----------------------------------------------------------------------- #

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
    
    # -- load pre-trained jepa
    ijepa = ijepa.cpu()
    state_dict = torch.load(checkpoint_file, map_location='cpu')
    ijepa.load_state_dict(state_dict)

    # -- make linear probing model
    model = LinearProbingModel(ijepa, num_classes=1000)

    # -- make data transforms
    transform = make_transforms(
        crop_size=crop_size,
        crop_scale=crop_scale,
        gaussian_blur=use_gaussian_blur,
        horizontal_flip=use_horizontal_flip,
        color_distortion=use_color_distortion,
        color_jitter=color_jitter)

    # -- init optimizer and scheduler
    optimizer  = init_opt_probing(
        head=model.head,
        optimizer_name=optimizer_name,
        start_lr=start_lr,
        wd=wd
    )

    engine, _, _, _ = deepspeed.initialize(
        model=model,
        model_parameters=[p for p in model.parameters() if p.requires_grad],
        optimizer=optimizer,
        config="configs/ds_config_lb.json",
    )
    rank = engine.local_rank
    world_size = engine.world_size
    
    # -- init data-loaders/samplers
    _, supervised_loader, supervised_sampler = make_imagenet1k(
            transform=transform,
            batch_size=batch_size,
            collator=None,
            pin_mem=pin_mem,
            training=True,
            num_workers=num_workers,
            world_size=world_size,
            rank=rank,
            root_path=root_path,
            image_folder=image_folder,
            copy_data=copy_data,
            drop_last=True,
        )
    ipe = len(supervised_loader)
    
    device = engine.device
    model.to(device)

    optimizer = engine.optimizer
    
    scheduler = StepDecaySchedule(
        optimizer,
        step_size=ipe*div_lr_epoch,
        gamma=div_lr
    )
    start_epoch = 0

    # -- log/checkpointing paths
    log_file = os.path.join(folder, f'{tag}_r{rank}.csv')
    save_path = os.path.join(folder, f'{tag}' + '-ep{epoch}.pth')
    latest_path = os.path.join(folder, f'{tag}-latest.pth')
    
    # -- make csv_logger
    csv_logger = CSVLogger(log_file,
                           ('%d', 'epoch'),
                           ('%d', 'itr'),
                           ('%.5f', 'loss'),
                           ('%d', 'time (ms)'))

    def save_checkpoint(epoch):
        torch.save(engine.module.state_dict(), latest_path)
        if (epoch + 1) % checkpoint_freq == 0:
            torch.save(engine.module.state_dict(), save_path.format(epoch=f'{epoch + 1}'))

    # -- DEVICE
    if rank > 0:
        logger.setLevel(logging.ERROR)
    else:
        logger.setLevel(logging.INFO)

    # -- TRAINING LOOP
    engine.train()
    for epoch in range(start_epoch, num_epochs):
        logger.info('Epoch %d' % (epoch + 1))

        # -- update distributed-data-loader epoch
        supervised_sampler.set_epoch(epoch)

        loss_meter = AverageMeter()
        time_meter = AverageMeter()
        acc_meter = AverageMeter()

        for itr, udata in enumerate(supervised_loader):

            def load_imgs():
                # -- unsupervised imgs
                imgs = udata[0].to(device, non_blocking=True, dtype=torch.bfloat16 if use_bfloat16 else torch.float32)
                labels = udata[1].to(device, non_blocking=True)
                return (imgs, labels)
            imgs, labels = load_imgs()

            def train_step():
                _new_lr = scheduler.step()
                # --

                def loss_fn(logits, labels):
                    loss = F.cross_entropy(logits, labels)
                    return loss

                # Step 1. Forward
                # with torch.cuda.amp.autocast(dtype=torch.bfloat16, enabled=use_bfloat16):
                logits = model(imgs)
                preds = logits.argmax(dim=1)
                loss = loss_fn(logits, labels)
                acc = torch.sum(preds == labels).item() / len(labels)
                
                #  Step 2. Backward & step
                engine.backward(loss)
                engine.step()
                grad_stats = grad_logger(model.head.named_parameters())                

                return (float(loss), _new_lr, grad_stats, acc)
            (loss, _new_lr, grad_stats, acc), etime = gpu_timer(train_step)
            loss_meter.update(loss)
            time_meter.update(etime)
            acc_meter.update(acc)

            # -- Logging
            def log_stats():
                csv_logger.log(epoch + 1, itr, loss, etime)
                if (itr % log_freq == 0) or np.isnan(loss) or np.isinf(loss):
                    logger.info('[%d, %5d] loss: %.3f '
                                '[acc: %.3f] '
                                '[lr: %.2e] '
                                '[mem: %.2e] '
                                '(%.1f ms)'
                                % (epoch + 1, itr,
                                   loss_meter.avg,
                                   acc_meter.avg,   
                                   _new_lr,
                                   torch.cuda.max_memory_allocated() / 1024.**2,
                                   time_meter.avg))

                    if grad_stats is not None:
                        logger.info('[%d, %5d] grad_stats: [%.2e %.2e] (%.2e, %.2e)'
                                    % (epoch + 1, itr,
                                       grad_stats.first_layer,
                                       grad_stats.last_layer,
                                       grad_stats.min,
                                       grad_stats.max))

            log_stats()

            assert not np.isnan(loss), 'loss is nan'

        # -- Save Checkpoint after every epoch
        logger.info('avg. loss %.3f' % loss_meter.avg)
        if rank == 0:
            save_checkpoint(epoch+1)
        torch.distributed.barrier()


if __name__ == "__main__":
    main()
