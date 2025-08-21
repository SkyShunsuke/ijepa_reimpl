deepspeed --num_gpus=8 main.py \
    --task pretrain \
    --fname configs/in1k_vitb16-224_ep600.yaml \
    --devices cuda:0 cuda:1 cuda:2 cuda:3 cuda:4 cuda:5 cuda:6 cuda:7 \