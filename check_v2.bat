@echo off
rem One login: shows progress and, once ready, downloads the results.
cd /d "%~dp0"
ssh quw4570@quest.northwestern.edu "cd /projects/b1229/quw4570/traffic-incident-intel && bash -l jobs/status_v2.sh >&2; cat time_export.tar.gz 2>/dev/null" > time_export.tar.gz
echo.
for %%F in (time_export.tar.gz) do if %%~zF GTR 0 (echo NEW RESULTS DOWNLOADED) else (echo New results are not ready yet)
