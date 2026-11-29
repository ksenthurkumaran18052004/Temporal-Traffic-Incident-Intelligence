@echo off
rem One login: uploads the vision-language fix, resubmits only that part, then shows progress.
cd /d "%~dp0"
ssh quw4570@quest.northwestern.edu "cd /projects/b1229/quw4570/traffic-incident-intel && tar -xzf - && bash -l jobs/fix_vlm.sh && bash -l jobs/status_v2.sh" < vlm_fix.tar.gz
