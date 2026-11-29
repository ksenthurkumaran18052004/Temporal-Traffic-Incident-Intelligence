#!/bin/bash
# Re-runs only the vision-language shard that hit a GPU driver error, then the comparison.
set -e
cd /projects/b1229/quw4570/traffic-incident-intel
if squeue -u "$USER" -h -o %j | grep -Eq '^(loc_|vlm_)'; then
  echo "location jobs are already queued; nothing submitted"; squeue -u "$USER"; exit 1
fi
read CACHE SETUP TRAIN OLDPOINT OLDEVAL < logs/loc_job_ids.txt
test -f loc_cache/COMPLETE || { echo "frame cache is missing"; exit 1; }
POINT=$(sbatch --parsable --array=2 jobs/vlm_point.sh)
EVAL=$(sbatch --parsable --dependency=afterany:$POINT jobs/loc_eval.sh)
echo "$CACHE $SETUP $TRAIN $POINT $EVAL" > logs/loc_job_ids.txt
echo "SUBMITTED vlm=$POINT eval=$EVAL"
squeue -u "$USER"
