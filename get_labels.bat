@echo off
rem One login: downloads the clip label table (features/meta.csv) from your Quest project.
cd /d "%~dp0"
ssh quw4570@quest.northwestern.edu "cat /projects/b1229/quw4570/traffic-incident-intel/features/meta.csv" > quest_meta.csv
echo.
for %%F in (quest_meta.csv) do if %%~zF GTR 0 (echo LABELS DOWNLOADED) else (echo Download failed - run it again)
