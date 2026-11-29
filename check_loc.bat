@echo off
rem One login: shows job status and, once ready, downloads the results.
cd /d "%~dp0"
ssh quw4570@quest.northwestern.edu "cd /projects/b1229/quw4570/traffic-incident-intel && bash -l jobs/loc_status.sh >&2; cat loc_export.tar.gz 2>/dev/null" > loc_export.tar.gz
echo.
for %%F in (loc_export.tar.gz) do if %%~zF GTR 0 (echo RESULTS DOWNLOADED) else (echo Results are not ready yet)
