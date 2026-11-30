#!/bin/bash
# Fine-tune run 6 (run6_heights_s1) on its own faces plus CDLI faces labelled from transliteration-confirmed lines
# (line_segmentation/data/truth/cdli_pseudo_labels.py). Starts from run 6's weights with a lower learning rate.
#   sbatch savio/finetune.sbatch
#   RUN=ft1_cdli_r3 EPOCHS=15 LR=1e-4 REPEAT=3 sbatch savio/finetune.sbatch
# Needs, besides the run 6 data: weights/linemodel/run6_heights_s1/{model.pt,training_faces.csv,config.json} and
# tablet_data/cdli_priority_located/pseudo_labels/ (sync_to_savio.sh copies both).
#SBATCH --job-name=linemodel_finetune
#SBATCH --account=ic_cdss170fall
#SBATCH --partition=savio4_gpu
#SBATCH --qos=a5k_gpu4_ica
#SBATCH --gres=gpu:A5000:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --output=savio/logs/%x_%j.out
set -eo pipefail
source savio/savio_env.sh; source activate "$CONDA_ENV_DIR"
RUN="${RUN:-ft1_cdli}"; EPOCHS="${EPOCHS:-15}"; LR="${LR:-1e-4}"; REPEAT="${REPEAT:-3}"
BASE=weights/linemodel/run6_heights_s1
nvidia-smi --query-gpu=name,memory.total --format=csv
python -m line_segmentation.linemodel.train --epochs "$EPOCHS" --lr "$LR" --seed 1 --heidelberg --heights \
    --faces-list "$BASE/training_faces.csv" --resume "$BASE/model.pt" \
    --cdli-faces tablet_data/cdli_priority_located/pseudo_labels/faces.csv --cdli-repeat "$REPEAT" \
    --workers "$SLURM_CPUS_PER_TASK" --plot-every 5 --out "weights/linemodel/$RUN"
echo "weights in weights/linemodel/$RUN (model.pt = best checkpoint)"
