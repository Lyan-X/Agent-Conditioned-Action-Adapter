# Local setup and diagnostic failures

All setup attempts were isolated in the D: workspace. No shared system configuration or existing research artifacts were changed.

- CPU setup 001 stopped on the Windows MuJoCo DLL lookup in robosuite. The official DLL from the isolated MuJoCo package was copied to the isolated robosuite package.
- Setup 002 attempted an unavailable EGL path on Windows. The private robosuite macros and process environment were set for CPU-only physics without rendering.
- Setup 003 stopped on the missing Python future dependency. The isolated requirements were updated. Setup 004 completed the procedural smoke test.
- The first relation-audit attempt assumed a parent object could be resolved for a region. The next attempt checked the region directly and preserved its false native predicate and matching state hash.
- The first prompted S2 launch failed on Windows line endings before remote model execution. Its empty output and failure record remain in the earlier local commit. The later retry has a new run ID.

The raw physical controller failures and the subsequent revisions are preserved in the CPU oracle protocols and runs. These setup notes are retrospective and do not establish that a model or benchmark succeeded.
