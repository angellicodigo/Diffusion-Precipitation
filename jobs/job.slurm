#!/bin/bash
#SBATCH --job-name=downscale
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1      # number of processes per node                 
#SBATCH --cpus-per-task=4          
#SBATCH --mem-per-cpu=8G
#SBATCH --gres=gpu:1             # number of allocated gpus per node
#SBATCH --constraint=a100
#SBATCH --time=02:00:00          
#SBATCH --mail-type=end,fail  
#SBATCH --mail-user=al5098@princeton.edu

export MASTER_PORT=$(get_free_port)
export WORLD_SIZE=$(($SLURM_NNODES * $SLURM_NTASKS_PER_NODE))

master_addr=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_ADDR=$master_addr

module purge
module load anaconda3/2025.6
conda activate train

cd /home/al5098/Github/Diffusion-Precipitation
# srun python src/train_vae.py --epochs 50 --beta 1 --run_name vaebs32 --lr 0.001 --batch_size 32 --latent_dim 64 --disable_tqdm True
# srun python src/train_diffusion.py /scratch/network/al5098/Diffusion-Precipitation/runs/vae/epoch_26_model.pth --epochs 25 --run_name ldmattention --disable_tqdm False --batch_size 64 --lr 0.001 
srun python src/temporal_downscale.py
# srun python src/temp.py --epochs 25 --run_name resunet2d --lr 0.001 --batch_size 64 --disable_tqdm True