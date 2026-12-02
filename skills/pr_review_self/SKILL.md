---
name: pr_review_self
description: Fix your OWN PR until it's clean, driven by dtk's agentless PR checks (CI, greptile, core edits, modules, blueprint wiring, test timing, hardcoded constants, dead code, PR description, exception-list status) and act on the structured output. Use for "/pr_review_self <pr>", "what does my PR still need", or when the PR guard hands you pr_check output.
---

# pr_review_self

`dtk pr_check <pr url | number>` prints JSON. Everything about the PR is kept in `/tmp/dimos/prs/<number>/`
(`$DIMOS_PR_DIR` changes the root): a checkout of the head (`head/`), the last output (`output.json`), blueprint
graphs (`graphs/`), addressed flags, and the exception list.

A PR that went well, to copy: ~/.claude/skills/pr_review_self/good_example_dimsim_zenoh.md (right layer,
deleted more than it added, fixed findings instead of justifying them, proved on hardware).

## Output sections

- `summary`: the PR, its head, where its records are, and one word per area.
- `github`: `passed`, `ciRunning`, `pending`, and `failures` (`kind` ci/greptile/conflict/label, `url`, `message`).
- `skills`: skills to load now (a checker turns one on when it applies, e.g. modules changed → mod_info).
- `context`: things to know before you start (e.g. core edits must be justified on the exception list).
- `messages`: flags to act on, each with an `id`, `file:line` and what to do.
- `exception_list`: its `path`, `state` (missing / unreviewed / stale / passed / failed), and `rulesPath`, this PR's
  extra rules for whoever reviews the list.
- Some results come from background jobs (Rust dead code via `cargo check`): `context` says it's running and
  names the file it writes (`rust_dead_code.json`); rerun the one checker once that file says "done".
- `checks`: each checker's own data (lines changed, tests and their timing, blueprint graph html + markdown, ...).
- `errors`: checkers that failed to run. The rest still ran.

While fixing one thing, print only what you need: `--only github,messages`, and `--checks constants` to rerun one
checker (a partial run doesn't overwrite `output.json`).

## Acting on it

1. Fix `github` failures first: failing CI (open the url), unresolved greptile threads (fix what's real, then
   resolve the thread; if one is wrong, say why on the thread and resolve it), conflicts, the label.
2. Fix each message in the code. If one is a false positive, or truly can't be fixed, mark it addressed with the
   reason, which is kept for the PR and shown to reviewers:
   `dtk pr_check <pr> --address <id>[,<id>] --reason "<why, in plain words>"`.
   It comes back if the code under it changes. Never address something just to make it go away.
3. Exception list: write it at `exception_list.path` (load the check_exceptions skill for the rules and format), give
   the reviewer the rules in `exception_list.rulesPath`, then record its verdict:
   `dtk pr_check <pr> --exception-review pass|fail --note "<what it said>"`. That shows as "self-reviewed"; the PR
   guard's independent reviewer then checks the list and only its pass counts. A later commit or edit makes it stale.
4. Rerun `dtk pr_check <pr> --only summary` until `github` is passing, there are no messages, and the list passed.
