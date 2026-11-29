#!/bin/bash
# One command: new crash-timing pipeline plus the retry of the vision-language part.
# Keeps runs/loc and the finished vision-language replies.
set -e
cd /projects/b1229/quw4570/traffic-incident-intel
for f in features/meta.csv features/fracs.npy features/dinov2_full.npy demo_bundle/heads.pt demo_bundle/samples.json \
         ACCIDENT/dataset loc_cache/COMPLETE runs/loc/syn_fold0.pt runs/loc/syn_fold4.pt; do
  test -e "$f" || { echo "MISSING: $f"; exit 1; }
done
if squeue -u "$USER" -h -o %j | grep -Eq '^(loc|vlm|motion|time)'; then
  echo "jobs are already queued; nothing submitted"; squeue -u "$USER"; exit 1
fi
mkdir -p logs runs
rm -rf motion runs/time time_export time_export.tar.gz
df -h /projects/b1229 | tail -1

MOTION=$(sbatch --parsable jobs/motion_feats.sh)
TIME=$(sbatch --parsable --kill-on-invalid-dep=yes --dependency=afterok:$MOTION jobs/time_train.sh)
LOC2=$(sbatch --parsable --kill-on-invalid-dep=yes --dependency=afterok:$TIME jobs/loc2.sh)
VLMR=$(sbatch --parsable jobs/vlm_retry.sh)
VEVAL=$(sbatch --parsable --dependency=afterany:$VLMR jobs/loc_eval.sh)
echo "$MOTION $TIME $LOC2 $VLMR $VEVAL" > logs/v2_job_ids.txt
echo "SUBMITTED motion=$MOTION time=$TIME location=$LOC2 vlm_retry=$VLMR vlm_eval=$VEVAL"
squeue -u "$USER"
