@echo off
rem M9.4c: 24h soak wrapper for Task Scheduler (detaches from the agent shell job).
set ROOT=%~dp0
"%ROOT%m9_4.exe" run "%ROOT%soak.neuro" --seconds 86400 --window-sec 600 --warmup 1000 > "%ROOT%m9_4c_task.log" 2>&1
