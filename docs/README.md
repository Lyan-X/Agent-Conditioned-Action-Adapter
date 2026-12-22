# ACAA project page

The static page is served from the repository's docs directory by the
project-pages GitHub Actions workflow. All asset paths are relative and work
under the GitHub Pages repository subpath.

From the repository root, run the existing research checks and
`python scripts/check_project_page.py --static`. For browser checks install
Playwright for Python and use Chrome, then run
`python scripts/check_project_page.py --browser`. The script serves the site
locally under its production subpath. Add `--screenshots DIR` to save desktop
and mobile acceptance images to a private directory.

The paired clips are scripted expert demonstrations. Eight frozen trajectories
were replayed at 512 by 512 with software rendering. Seven used stored actions.
One used the frozen controller with stepwise comparisons against stored actions
and states after a lower-precision replay showed drift. Each accepted replay
matched the stabilized initial state, passed the exclusive goal predicate and
was checked against recorded end-effector and target positions. Frames are
encoded at the simulator's 20 Hz without interpolation. The source videos from
Stages 2 and 3 retain their original resolution.

See [attribution](ATTRIBUTION.md), the [public evidence index](../research/project_page/EVIDENCE_INDEX.md)
and [media manifest](data/media_manifest.json). Raw trajectories, sealed test
data, model weights and private Residual work are not distributed here.
