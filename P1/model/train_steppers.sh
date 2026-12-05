#!/bin/bash
# Training recipe of the final C2 steppers (one GPU; the autoencoder in weights/ stays frozen).
# Run from P1/model:   bash train_steppers.sh ../../cache runs
# Each stage writes <runs>/<stage>/stepper.pt (best checkpoint), stepper_last.pt and report.json; the latents of
# stage 1 are reused by stages 2-4, the specialist encodes its own (40 extra hard-region cases).
# Wall time on one H200: stage 1 about 7 h, the others 0.5-1.5 h each.
set -euo pipefail
CACHE=${1:-../../cache}
RUNS=${2:-runs}
GENERAL=../data/splits_c2_general.json
SPECIAL=../data/splits_c2_specialist.json
COMMON="--model-dir weights --cache-dir $CACHE --noise 0.01 --hidden 128 --blocks 8 --batch 16"

# 1. one-frame stepper from scratch: unroll grows from 1 to 32 frames, selection on the phase error at t = 10, 20, 30
python train_stepper.py $COMMON --split $GENERAL --out $RUNS/1_one_frame --bundle 1 \
  --steps 60000 --lr 1e-4 --min-unroll 1 --max-unroll 32 --eval-every 5000 --early-stop 6 \
  --select worst --val-frames 10,20,30

# 2. early-stage fine-tune of the one-frame stepper (start frames <= 30)          -> weights/stepper.pt
python train_stepper.py $COMMON --split $GENERAL --out $RUNS/2_one_frame_early --latents $RUNS/1_one_frame/latents.pt \
  --bundle 1 --init $RUNS/1_one_frame/stepper.pt --steps 10000 --lr 5e-5 --lr-schedule plateau --plateau-patience 5 \
  --min-unroll 8 --max-unroll 32 --t0-max 30 --ema 0.999 --eval-every 500 --early-stop 6 \
  --select mean_worst --val-frames 10,20,30

# 3. 10-frame stepper from scratch: 2 to 8 calls (20 to 80 frames), late frames weighted, own-rollout starts
python train_stepper.py $COMMON --split $GENERAL --out $RUNS/3_ten_frame --latents $RUNS/1_one_frame/latents.pt \
  --bundle 10 --steps 20000 --lr 2e-4 --min-unroll 2 --max-unroll 8 --late-weight 2 --ema 0.999 \
  --self-frac 0.5 --self-after 4000 --refresh-every 500 --eval-every 1000 --select mean_worst --val-frames 100,200,300

# 4. 10-frame fine-tune with handoff starts from the one-frame stepper (frames 20-50)  -> weights/stepper_10frame.pt
python train_stepper.py $COMMON --split $GENERAL --out $RUNS/4_ten_frame_handoff --latents $RUNS/1_one_frame/latents.pt \
  --bundle 10 --init $RUNS/3_ten_frame/stepper.pt --steps 15000 --lr 2e-5 --lr-schedule plateau --plateau-patience 5 \
  --max-lr-drops 2 --min-unroll 8 --max-unroll 8 --late-weight 2 --ema 0.999 --self-frac 0.25 --refresh-every 500 \
  --handoff-stepper $RUNS/2_one_frame_early/stepper.pt --handoff-frac 0.5 --handoff-min 20 --handoff-max 50 \
  --handoff-val 30 --eval-every 500 --early-stop 10 --select mean_worst --val-frames 100,200,300

# 5. hard-region specialist: delta >= 0.85, start frames >= 100, from the stage-4 stepper  -> weights/specialist.pt
python train_stepper.py $COMMON --split $SPECIAL --out $RUNS/5_specialist \
  --bundle 10 --init $RUNS/4_ten_frame_handoff/stepper.pt --steps 25000 --lr 2e-5 --lr-schedule plateau \
  --plateau-patience 5 --max-lr-drops 2 --min-unroll 8 --max-unroll 8 --late-weight 2 --ema 0.999 \
  --self-frac 0.25 --refresh-every 500 --handoff-stepper $RUNS/2_one_frame_early/stepper.pt --handoff-val 30 \
  --specialist-from 100 --delta-min 0.85 --eval-every 1000 --early-stop 10 --select mean_worst --val-frames 100,200,300

# Final model folder: autoencoder, normalization and config.json from weights/, plus the three steppers.
mkdir -p $RUNS/final
cp weights/autoencoder.pt weights/latent_normalization.pt weights/config.json $RUNS/final/
cp $RUNS/2_one_frame_early/stepper.pt $RUNS/final/stepper.pt
cp $RUNS/4_ten_frame_handoff/stepper.pt $RUNS/final/stepper_10frame.pt
cp $RUNS/5_specialist/stepper.pt $RUNS/final/specialist.pt
echo "final model in $RUNS/final (load with model.pipeline.load_model)"
