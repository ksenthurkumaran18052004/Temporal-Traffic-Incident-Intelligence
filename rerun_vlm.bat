@echo off
rem One login: re-runs the failed vision-language part on Quest.
cd /d "%~dp0"
ssh quw4570@quest.northwestern.edu "cd /projects/b1229/quw4570/traffic-incident-intel && cat > jobs/rerun_vlm.sh && bash -l jobs/rerun_vlm.sh" < jobs\rerun_vlm.sh
