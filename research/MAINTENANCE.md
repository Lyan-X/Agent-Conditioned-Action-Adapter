# Public research maintenance

At each substantive milestone, update the research log, timeline, decisions, protocol and manuscript as needed. Record the question, assumptions, implementation, run, outcome, limitations and next decision. Link the public code commit and sanitized run report.

Before each push, inspect the staged diff for credentials, private paths, hostnames, internal addresses, personal identifiers and restricted third-party material. Check the terms of newly included dependencies and assets. Keep raw logs, weights, datasets and infrastructure configuration outside Git.

Run `python scripts/check_public.py --staged` before committing. The optional repository-local pre-push hook checks outgoing commits. Enable it with

```bash
git config core.hooksPath .githooks
```

GitHub Actions also runs the tracked-file check and CPU tests. Automated checks complement manual license and provenance review.

Use ordinary fast-forward pushes. Fetch first and reconcile remote changes without rewriting history. Preserve the initial commit and existing releases. Create a release only when its stated evidence exists and include changes, limits and reproduction instructions.

The ongoing goal should run these steps after each substantive milestone. Release dates come from the hosting service. Formal manuscript submission and project-wide licensing decisions require separate confirmation.

## Stage 1 provenance and recovery

The fixed evaluation records checkpoint hashes and protocol settings. Later jobs also record normalized source hashes. Earlier jobs are identified by their run IDs and the corresponding public code commits. Diagnostic repeats are merged only after the recorded outcomes match.

Use a new output root with `--reuse-from` to reuse completed jobs from a preserved run. The runner verifies the checkpoint and protocol before copying completed reports. Supplemental steps also verify their command and result receipts. Keep interrupted runs and private resource logs for audit. Review the [reproduction guide](REPRODUCTION.md) before launching jobs.
