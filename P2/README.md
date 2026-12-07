
# P2: Initial C2 Training and Testing

Uses `train_autoencoder.py`, `train_stepper.py`, and `splits.json` provided by P1.
## Setup

**Hardware Requirements:** A CUDA-enabled GPU with at least 16 GB VRAM for training the Graph Autoencoder and Latent Stepper

**Data:** Place or extract the preprocessed `.npz` simulation files into a local directory.

## Training

Training is split into two sequential stages: first training the Graph Autoencoder to compress unstructured AMR meshes onto a regular latent grid, and then training the Latent Stepper to advance the simulation autoregressively in latent space.

### Stage 1: Graph Autoencoder (`train_autoencoder.py`)

```bash
python model/train_autoencoder.py \
  --cache-dir ./cache \
  --split ./data/splits.json \
  --out ./weights/autoencoder \
  --steps 100000 \
  --workers 4 \
  --eval-every 5000
```

* **Resuming an interrupted run:** Add `--resume` to continue from `<out>/last.pt`:
  ```bash
  python model/train_autoencoder.py \
    --cache-dir ./cache \
    --split ./data/splits.json \
    --out ./weights/autoencoder \
    --steps 100000 \
    --workers 4 \
    --eval-every 5000 \
    --resume
  ```
* **Outputs:** Saves `autoencoder.pt` (lowest validation phase error), `best.pt`, `last.pt`, `config.json`, and `report.json` inside `--out`.


### Stage 2: Latent Stepper (`train_stepper.py`)

```bash
python model/train_stepper.py \
  --model-dir ./weights/autoencoder \
  --cache-dir ./cache \
  --split ./data/splits.json \
  --out ./weights/stepper \
  --steps 35000 \
  --batch 8 \
  --max-unroll 12 \
  --eval-every 5000 \
  --no-grad-checkpoint
```

* **Continuing from an existing stepper checkpoint:** Pass `--init` with a saved checkpoint and `--latents` to reuse pre-encoded trajectories without re-encoding from `.npz` files:
  ```bash
  python model/train_stepper.py \
    --model-dir ./weights/autoencoder \
    --latents ./weights/stepper/latents.pt \
    --init ./weights/stepper/stepper_best.pt \
    --cache-dir ./cache \
    --split ./data/splits.json \
    --out ./weights/stepper_ft \
    --steps 35000 \
    --batch 8 \
    --max-unroll 12 \
    --eval-every 5000 \
    --no-grad-checkpoint
  ```
**Outputs:** Saves `stepper.pt`, `stepper_best.pt`, `stepper_last.pt`, `latents.pt`, and `report.json` inside `--out`.


