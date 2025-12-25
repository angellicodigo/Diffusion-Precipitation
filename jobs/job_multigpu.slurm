#!/bin/bash
#SBATCH --job-name=vaegapwide_latdim256bs64b1
#SBATCH --nodes=2    
#SBATCH --ntasks-per-node=1      # number of processes per node                 
#SBATCH --cpus-per-task=4          
#SBATCH --mem-per-cpu=2G
#SBATCH --gres=gpu:1             # number of allocated gpus per node
#SBATCH --time=02:00:00          
#SBATCH --mail-type=begin,end,fail  
#SBATCH --mail-user=al5098@princeton.edu

export MASTER_PORT=$(get_free_port)
# Total gpu = --nodes * --ntasks-per-node
# and Total gpu = --gres=gpu * --nodes
# --gres=gpu == --ntasks-per-node
export WORLD_SIZE=$(($SLURM_NNODES * $SLURM_NTASKS_PER_NODE))

master_addr=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_ADDR=$master_addr

module purge
module load anaconda3/2025.6
conda activate train

cd /home/al5098/Github/NetDissect
srun python src/train.py --epochs 15 --n_samples 150000 --beta 1 --run_name vaegapwide_latdim256bs64b1 --lr 0.001 --batch_size 64 --latent_dim 256
# Run sbatch job_multigpu.slurm