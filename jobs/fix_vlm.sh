#!/bin/bash
# Resubmits only the vision-language retry and its comparison. Other jobs are untouched.
set -e
cd /projects/b1229/quw4570/traffic-incident-intel
if squeue -u "$USER" -h -o %j | grep -Eq '^(vlm_|loc_eval)'; then
  echo "vision-language jobs are already queued; nothing submitted"; squeue -u "$USER"; exit 1
fi
grep -q whole_number_prod_on_cpu src/vlm_point.py || { echo "the fix was not uploaded"; exit 1; }
read MOTION TIME LOC2 OLDVLMR OLDVEVAL < logs/v2_job_ids.txt
VLMR=$(sbatch --parsable jobs/vlm_retry.sh)
VEVAL=$(sbatch --parsable --dependency=afterany:$VLMR jobs/loc_eval.sh)
echo "$MOTION $TIME $LOC2 $VLMR $VEVAL" > logs/v2_job_ids.txt
echo "SUBMITTED vlm_retry=$VLMR vlm_eval=$VEVAL"
