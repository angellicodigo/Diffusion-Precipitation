#!/bin/bash
#SBATCH --job-name=dissect
#SBATCH --nodes=1    
#SBATCH --ntasks-per-node=1      # number of processes per node                 
#SBATCH --cpus-per-task=4          
#SBATCH --mem-per-cpu=16G
#SBATCH --gres=gpu:1             # number of allocated gpus per node
#SBATCH --constraint=a100
#SBATCH --time=02:00:00          
#SBATCH --mail-type=begin,end,fail  
#SBATCH --mail-user=al5098@princeton.edu

module purge
module load anaconda3/2025.6
conda activate train

cd /home/al5098/Github/NetDissect
# python src/hyperparameter_search.py --trials 25 --epochs 50 --n_samples 10000
python src/train.py --epochs 20 --samples 500000
# Run sbatch job_train.slurm