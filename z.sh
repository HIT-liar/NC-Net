base_dir="./output_dir"
mkdir -p ${base_dir}

CUDA_VISIBLE_DEVICES=4,5,6,7 \
torchrun  \
    --standalone    \
    --nnodes=1     \
    --nproc_per_node=4 \
./train.py \
    --model TamperDetector \
    --world_size 1 \
    --find_unused_parameters \
    --batch_size 2 \
    --data_path /data/zhs2/NosieExtractor-main/mydata_new/new_dataset2.json \
    --epochs 100 \
    --lr 1e-5 \
    --image_size 512 \
    --if_resizing \
    --min_lr 5e-7 \
    --weight_decay 0.01 \
    --test_data_path "/data/zhs2/NosieExtractor-main/val_data/new_val3.json" \
    --warmup_epochs 2 \
    --output_dir ${base_dir}/ \
    --log_dir ${base_dir}/ \
    --accum_iter 2 \
    --seed 26 \
    --test_period 1 \
    --num_workers 1 \
2> ${base_dir}/error.log 1>${base_dir}/logs.log