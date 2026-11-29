#!/bin/bash
cd /projects/b1229/quw4570/traffic-incident-intel
read CACHE SETUP TRAIN POINT EVAL < logs/loc_job_ids.txt
echo "== queue"; squeue -u "$USER" -o "%.12i %.10j %.8T %.10M %R"
echo "== finished or failed"; sacct -X -j $CACHE,$SETUP,$TRAIN,$POINT,$EVAL --format=JobID%16,JobName%12,State%14,Elapsed -n | grep -Ev 'PENDING|RUNNING'
for f in logs/loc_cache_$CACHE.out logs/vlm_setup_$SETUP.out logs/loc_train_${TRAIN}_*.out logs/vlm_point_${POINT}_*.out; do
  test -f "$f" && echo "$(basename $f): $(tail -n 1 $f | cut -c1-150)"
done
if test -f logs/loc_eval_$EVAL.out; then echo "== RESULTS"; cat logs/loc_eval_$EVAL.out; fi
