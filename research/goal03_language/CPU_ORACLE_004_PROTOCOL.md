# CPU oracle diagnostic 004 amendment

Run 003 produced 3/3 successes for variant 0 and 0/3 for variant 1. One variant 1 episode had no grasp; one timed out in transfer at approximately 0.021 m residual while still grasped; one timed out in lowering at approximately 0.03 m residual while grasped.

The new diagnostic uses measured object position for lift, transfer and lowering, with 0.030 m transfer and 0.020 m lowering tolerances. The release pose is held fixed. Repeat the three diagnostic seeds and also run three new procedural seeds 3300321–3300323. Both variants are included for each seed. These are privileged, no-render CPU episodes, not official or sealed layouts. Report reused and new seeds separately and retain all failures.
