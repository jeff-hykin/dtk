---
name: review_pr
description: Review a pull request (anyone's, usually dimos) against the dimos review standards, most costly misses first. Use for "review PR X", "/review_pr <branch or number>", "what would get flagged on this PR", or review comments on someone's PR.
---

# review_pr

Checks a PR's diff for what dimos reviews keep asking for. The checklist comes from about 6,000 past review
fix requests, sorted by how much reviewer time each kind cost. The aim is that no reviewer has to type one of
these comments by hand.

## Steps

1. Get the PR: `gh pr view <n|branch> -R dimensionalOS/dimos --json number,headRefName,baseRefName,title,body,author,files`
   and `gh pr diff <n>`. Refer to it by branch name (look it up, never guess).
2. Read the changed files in full where the diff alone can't answer the question. Before you say something is
   duplicated, unused, or missing, grep the repo to check it.
3. Go through the checklist. Report a finding only if you can point to a line and say what to change.
   Leave out anything about style that a linter would catch.
4. Output (below). **Never post to GitHub** unless the user says to. If they do, post inline review comments in the
   author's own terms, one fix per comment.

## Checklist (most costly first)

1. **Dead code**: unused functions, params, config fields, files, commented-out blocks, stale fallbacks, old code
   paths kept "just in case". Delete them; git keeps history.
2. **Naming**: names say what the thing is (`grayscale_image_front_left`, not `img1`; `global_map`, not
   `world_cloud` when the rest of the code calls it global_map). One term per concept across the repo. No
   single-letter or vague names (`pts`, `o`, `data2`) outside x/y/z.
3. **Simplify**: fewer layers. Merge near-identical functions, drop wrappers that only forward calls, remove
   options nobody sets.
4. **Config, not special cases**: no `if robot == "g1"`, no per-instance branches, no env-var reads
   (`os.environ.get`) in library code. Variation goes through a config arg with a sensible default.
5. **Design system (UI)**: uses the shared components/tokens; no raw colors/spacing; dark theme; matches
   sibling pages; no clipped or overlapping text.
6. **Root cause**: a workaround (retry, sleep, suppressed error, hidden log line, marker flag) where the real bug
   could be fixed.
7. **No hardcoded tuning numbers**: thresholds, timeouts, sizes, rates, magic lists. Derive them from data/config,
   or make them a named config field. A short hardcoded timeout "so a test runs fast" is not a reason.
   No time throttles or sleeps to fix races; drop/skip work while a thread is busy instead.
8. **Reuse**: re-implements something the repo (or a library already in use) has. Name the existing function.
   Shared logic belongs in a shared module, not copied into scripts.
9. **Frames/tf**: positions go through tf with checked `frame_id`s, never assumed frames or manual math.
    Frame and topic names are config with defaults, not literals in logic.
10. **Platforms**: works (or is skipped on purpose) on Linux x86, Linux ARM, and macOS. Tests that only pass on
    one machine.
11. **Docs**: docs updated with the behavior; docs short and linking instead of re-explaining.
12. **Scope**: edits unrelated to the PR's purpose; demo/scratch files committed. A feature PR must not edit
    core (module system, transports, memory/replay, global config) unless that edit is the point. Flag every
    core touch.
13. **Comments**: one line, only for non-obvious things. No narration, no multi-line explanations, no comments
    restating the code.
14. **Tests**: test real behavior, not mocks of the thing under test; delete tests for removed features;
    imports at file top; no `print()`.
15. **Secrets**: no credentials in code, logs, or env-var plumbing; pass via config/the vendor API.
16. **PR description**: one sentence saying WHY the change is needed (not what it does), then a list of
    short Before/After bullets, one plain fact each. Flag a missing why, a what-summary in place of the why,
    missing before/after bullets, or extra sections and file lists beyond the template's headings and CLA line.
17. **Vendor parity**: if the PR ports or wraps a vendor/reference implementation, it matches it in every
    state (startup, reboot, errors), not only the recorded case.

## Output

Verdict first, one line: ready / small fixes / needs rework, and why.
Then findings, most costly first, each one short and plain:

`file:line` - what's wrong → what to do (checklist #)

At most ~10. If there are more, say how many of each kind were left out. End with anything you could not
check (for example, UI never seen running). No praise and no summary of the PR.
