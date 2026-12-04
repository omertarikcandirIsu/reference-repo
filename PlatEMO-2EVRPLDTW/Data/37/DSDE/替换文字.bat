@echo off

SETLOCAL ENABLEDELAYEDEXPANSION

for /f "delims=" %%a in ('dir /b^|findstr "DSDE1"') do (

set name=%%a

set name=!name:DSDE1=DSDE!

ren "%%a" "!name!"

)

exit