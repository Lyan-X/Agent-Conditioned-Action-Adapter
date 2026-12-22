# ACAA research portal

GitHub Pages serves `docs/` through the `Project page` workflow. Relative paths support the repository subpath.

- [Overview](./)
- [Original ACAA](acaa/)
- [Residual concept](residual/)
- [Benchmark](benchmark/)
- [Publications](publications/)

From the repository root, run `python scripts/check_portal.py --static` and `python scripts/check_project_page.py --static`. With Playwright and Chrome installed, run `python scripts/check_portal.py --browser` and `python scripts/check_project_page.py --browser`. The portal test accepts `--screenshots DIR` and `--url URL` for local or deployed checks.

The expert clips are scripted replays. Two Stage 2 clips are frozen-policy CPU reproductions with separate 512-pixel renders and 64-pixel policy inputs. The drawer recording remains at its original 256-pixel resolution. See the [replay audit](../research/project_page/REPLAY_AUDIT_G061.md), [media manifest](data/media_manifest.json), [claim matrix](../research/project_page/CLAIM_EVIDENCE_MATRIX_G061.md) and [attribution](ATTRIBUTION.md).
