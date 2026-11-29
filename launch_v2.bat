@echo off
rem One login: uploads the new code to Quest and submits all jobs.
cd /d "%~dp0"
ssh quw4570@quest.northwestern.edu "cd /projects/b1229/quw4570/traffic-incident-intel && tar -xzf - && bash -l jobs/submit_v2.sh" < v2_job.tar.gz
echo.
echo Finished. Look for the line that starts with SUBMITTED above.
