#!/bin/bash
cd /projects/b1229/quw4570/traffic-incident-intel
read MOTION TIME LOC2 VLMR VEVAL < logs/v2_job_ids.txt
echo "== queue"; squeue -u "$USER" -o "%.14i %.12j %.8T %.10M %R"
echo "== finished or failed"; sacct -X -j $MOTION,$TIME,$LOC2,$VLMR,$VEVAL --format=JobID%16,JobName%14,State%14,Elapsed -n | grep -Ev 'PENDING|RUNNING'
for f in logs/motion_feats_${MOTION}_*.out logs/time_train_$TIME.out logs/loc2_$LOC2.out logs/vlm_retry_${VLMR}_*.out; do
  test -f "$f" && echo "$(basename $f): $(tail -n 1 $f | cut -c1-160)"
done
# show why anything failed, including the earlier vision-language failure
for f in logs/motion_feats_${MOTION}_*.out logs/time_train_$TIME.out logs/loc2_$LOC2.out logs/vlm_retry_${VLMR}_*.out; do
  if test -f "$f" && grep -Eq "Traceback|Error|VLM_GAVE_UP|CANCELLED" "$f"; then
    echo "---- problem in $(basename $f)"; grep -E "node=|GPU-|^== attempt" "$f" | head -8; grep -B8 -E "Error|VLM_GAVE_UP|CANCELLED" "$f" | tail -14 | cut -c1-200
  fi
done
if test -f logs/vlm_point_4162700_2.out; then echo "---- earlier vision-language failure"; grep -B12 "RuntimeError" logs/vlm_point_4162700_2.out | tail -14 | cut -c1-200; fi
if test -f logs/loc_eval_$VEVAL.out; then echo "== VISION-LANGUAGE COMPARISON"; cat logs/loc_eval_$VEVAL.out; fi
if test -f logs/loc2_$LOC2.out; then echo "== TIMING"; sed -n '/^CRASH TIME/,/^TIME_COMPLETE/p' logs/time_train_$TIME.out; echo "== LOCATION"; sed -n '/^LOCATION/,$p' logs/loc2_$LOC2.out; fi
