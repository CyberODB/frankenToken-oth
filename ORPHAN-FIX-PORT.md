# Orphaned-worker fix, ported from E:\freetoken-021 (2026-11-03)

Not built, not launched, not committed. Applied as the 0.2.1 diff (clean `git apply`, no hand edits needed; the three functions are identical in 0.2.0). All three files `py_compile` OK.

## What was ported (all Windows-only, marked `# patched`)
- `python/freetoken/daemon/osproc.py`
  - `tree_pids()`: on Windows (no `/proc`) walks children with psutil instead of returning only the root.
  - new `kill_workers_with_me()`: puts the serve process in a Job Object with KILL_ON_JOB_CLOSE, so the OS kills every worker spawned afterwards when the serve dies, however it dies (crash, TerminateProcess). Handle is kept in `_JOB_HANDLE` for the process lifetime. Failure only logs a warning.
- `python/freetoken/server/launch.py`, `start_subprocess()`: calls `kill_workers_with_me()` right after `mp.set_start_method`, before the first worker starts (the job only covers children spawned after it).
- `python/freetoken/server/api_server.py`, `_exit_after_backend_death._stop()`: on Windows, terminates backend workers before `os.kill(getpid, SIGTERM)`, because that kill is TerminateProcess and skips lifespan teardown.

## Left out
Nothing from the worker-cleanup path. Ignored per the task: metrics.py, ROCm kernel headers, loaders, vision.py, host_banks.py, setup.py, the 021 .cmd launcher.

## Caveats
- Needs `psutil` in the fork's venv for the `tree_pids` part (falls back to root-only if missing). The job object part needs nothing extra.
- If the daemon itself is launched inside another job without nested-job support, AssignProcessToJobObject fails; it then just logs the warning and behaves as before.

## How to test (the user runs it)
1. Start the fork build, load a model, confirm VRAM is in use.
2. Quit from the real tray (calls /shutdown), or kill the serve process hard in Task Manager.
3. Check no python.exe is left: `Get-Process python` and VRAM back to idle in Task Manager / `hipinfo`-style tool.
4. Crash case: load a model that crashes the backend; after the ~grace period the serve stops and no worker python.exe remains.
