---
name: pr_review_other_ppl
description: Review a pull request (anyone's, usually dimos) against the dimos review standards, most costly misses first. Starts from `dtk pr_check`'s findings and adds the judgment calls a script can't make. Use for "review PR X", "/pr_review_other_ppl <branch or number>", "what would get flagged on this PR", or review comments on someone's PR.
---

# pr_review_other_ppl

Checks a PR for what dimos reviews keep asking for. The checklist comes from about 6,000 past review fix
requests, sorted by how much reviewer time each kind cost. `dtk pr_check` finds the mechanical ones; this review
confirms those and does the judgment calls. The aim is that no reviewer has to type one of these comments by hand.

## Steps

1. Run `dtk pr_check <pr url or number>` (the pr_review_self skill explains its output). It prints JSON and keeps a
   checkout of the PR head at `summary.checkout`. Refer to the PR by its branch (`summary.branch`), never a bare
   number.
2. Take its findings as the starting point; don't redo them by hand:
   - `github`: failing CI, unresolved greptile threads, conflicts, a missing label.
   - `messages`: each flag (dead code, hardcoded numbers, multi-line comments, test timing, polling, swallowed
     errors, one-line functions, pins, seq misuse, print/env reads, wiring warnings, PR description, ...). Open the
     line in the checkout and keep the ones that are real; drop false positives (say so in one line if it matters).
   - `context`, `exception_list`, `skills`: core edits, new message types, whether the exception list passed.
     Load the skills it lists.
   - `checks.blueprints`: each added or changed blueprint's graph (html), its markdown, and its wiring warnings.
   - `checks.modules`, `checks.tests`, `checks.lines_changed`: what changed, for scope and size.
3. Then read the diff and the changed files (in the checkout) for the judgment items below. Before you say
   something is duplicated, unused, or missing, grep the repo to check it.
4. Output (below). **Never post to GitHub** unless the user says to. If they do, post inline review comments in the
   author's own terms, one fix per comment.

## Judgment checklist (most costly first; pr_check can't find these)

1. **Naming**: names say what the thing is (`grayscale_image_front_left`, not `img1`; `global_map`, not
   `world_cloud` when the rest of the code calls it global_map). One term per concept across the repo. No vague
   names (`pts`, `o`, `data2`) outside x/y/z.
2. **Simplify**: fewer layers. Merge near-identical functions, drop wrappers that only forward calls (pr_check's
   one-line-function flags are leads), remove options nobody sets.
3. **Config, not special cases**: no `if robot == "g1"`, no per-instance branches. Variation goes through a config
   arg with a sensible default.
4. **Design system (UI)**: shared components/tokens; no raw colors/spacing; dark theme; matches sibling pages; no
   clipped or overlapping text.
5. **Root cause**: a workaround (retry, sleep, suppressed error, hidden log line, marker flag) where the real bug
   could be fixed.
6. **Reuse**: re-implements something the repo (or a library already in use) has. Name the existing function.
7. **Frames/tf**: positions go through tf with checked `frame_id`s, never assumed frames or manual math.
8. **Platforms**: works (or is skipped on purpose) on Linux x86, Linux ARM, and macOS.
9. **Docs**: docs updated with the behavior; short, linking instead of re-explaining.
10. **Scope**: edits unrelated to the PR's purpose; demo/scratch files committed. Core edits (`context`) only
    when that edit is the point.
11. **Tests**: test real behavior, not mocks of the thing under test or attribute set/get; delete tests for
    removed features.
12. **Vendor parity**: a port or wrapper of a vendor/reference implementation matches it in every state (startup,
    reboot, errors), not only the recorded case.

## Output

Verdict first, one line: ready / small fixes / needs rework, and why.
Then findings, most costly first, each one short and plain, mixing the confirmed pr_check flags and your own:

`file:line` - what's wrong → what to do (pr_check id, or checklist #)

At most ~10. If there are more, say how many of each kind were left out. Then one line on the exception list's
state and the blueprint graph links, if any. End with anything you could not check (for example, UI never seen
running). No praise and no summary of the PR.
