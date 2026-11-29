@echo off
rem Uploads the location code to Quest and submits all jobs, with one login.
cd /d "%~dp0"
ssh quw4570@quest.northwestern.edu "cd /projects/b1229/quw4570/traffic-incident-intel && tar -xzf - && bash -l jobs/submit_loc.sh" < loc_job.tar.gz
echo.
echo Finished. Look for the line that starts with SUBMITTED above.
