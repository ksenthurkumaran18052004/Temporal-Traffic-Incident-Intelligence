#!/bin/bash
# One command: submits the whole impact-location pipeline with dependencies.
set -e
cd /projects/b1229/quw4570/traffic-incident-intel
for f in features/dinov2_full.npy features/fracs.npy features/meta.csv demo_bundle/heads.pt ACCIDENT/dataset; do
  test -e "$f" || { echo "MISSING: $f"; exit 1; }
done
if squeue -u "$USER" -h -o %j | grep -Eq '^(loc_|vlm_)'; then
  echo "location jobs are already queued; nothing submitted"; squeue -u "$USER"; exit 1
fi
mkdir -p logs runs
rm -rf runs/loc runs/vlm
df -h /projects/b1229 | tail -1

CACHE=$(sbatch --parsable jobs/loc_cache.sh)
SETUP=$(sbatch --parsable jobs/vlm_setup.sh)
TRAIN=$(sbatch --parsable --kill-on-invalid-dep=yes --dependency=afterok:$CACHE jobs/loc_train.sh)
POINT=$(sbatch --parsable --kill-on-invalid-dep=yes --dependency=afterok:$CACHE:$SETUP jobs/vlm_point.sh)
# the comparison runs even if the vision-language part fails
EVAL=$(sbatch --parsable --kill-on-invalid-dep=yes --dependency=afterok:$TRAIN,afterany:$POINT jobs/loc_eval.sh)
echo "$CACHE $SETUP $TRAIN $POINT $EVAL" > logs/loc_job_ids.txt
echo "SUBMITTED cache=$CACHE vlm_setup=$SETUP train=$TRAIN vlm=$POINT eval=$EVAL"
squeue -u "$USER"
