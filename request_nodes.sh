#!/bin/bash
if [ "${1}" == "" ] || [ "${2}" == "" ]
then
  echo "Help: <node_count> <wall_time>"
  echo "Example: 3 3:00:00"
  echo "Example: 3 1-12:00:00"
  exit
fi
echo "Requested node count: ${1}"
echo "Wall time: ${2}"
echo "To see list of jobs, run command: 	squeue"
echo "To cancel the job, run command: 		scancel <jobid>"
echo "To run a task, run command: 		srun --jobid=<jobid> <task-command>"
echo "E.g. to get the host name: 		srun --jobid=<jobid> hostname"
echo "E.g. to connect to a allocated node:	srun --jobid=<jobid> --pty bash"

# --cpus-per-task=16 because of hyper-threading cores
#salloc --nodes=${1} --ntasks-per-node=1 --cpus-per-task=16 -t ${2} --mail-user=vqphuynh@faw.jku.at --mem=80G
salloc --nodes=${1} --ntasks-per-node=1 --cpus-per-task=16 -t ${2} --mail-user=vqphuynh@faw.jku.at


