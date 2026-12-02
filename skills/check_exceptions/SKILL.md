---
name: check_exceptions
description: Write or check a dimos PR's exception list (the short list of places the PR breaks the dimos rules, each with why). Runs a wording audit, then a strict review of the list against the PR's diff. Use for "/check_exceptions <branch or PR>", "check this exception list", "write the exception list", or before sending a PR for review.
---

# check_exceptions

An exception list says where a PR breaks the dimos rules and why each break was needed. It has two checks:

1. **Wording audit**: reads only the list's text.
2. **Strict review**: reads the list and the PR's diff, and assumes every break can be avoided.

A break that can be fixed has to be fixed in the code. Listing it is not enough.

## Steps

1. Find the PR: `gh pr view <n|branch> -R dimensionalOS/dimos --json number,url,headRefName,body`. Refer to
   it by branch name.
2. Run `dtk pr_check <pr> --only exception_list` first: the list lives at its `path`
   (`/tmp/dimos/prs/<number>/exception_list.md`), and its `rulesPath` has this PR's extra rules (core files it
   edits, modules it adds, tests with timeouts, ...): give those to the reviewer with the rules below. Otherwise find
   the list in what the user pasted, a file they name, or the PR body/comments. If there isn't one and the
   user owns the PR, write one from the diff using the rules below, then check it.
3. Run the wording audit (below). Use a subagent on a mid-size model (`model: "sonnet"`) when you can spawn one.
   Give it ONLY the list's text and the rules, not the diff.
4. Run the strict review (below). Use a subagent on the strongest model (`model: "opus"`) when you can.
   Give it the list and `gh pr diff <n>`, minus lock files.
5. Record your check's verdict: `dtk pr_check <pr> --exception-review pass|fail --note "<one line>"`. It shows as
   "self-reviewed": only the PR guard's independent reviewer can mark a list passed, so never pass `--by`.
6. Report (below). If the user owns the PR: fix the code for every `fix` and `missing` item, push only if
   they say to, rewrite the list, and run both checks again until only justified items are left.
   Never post anything to GitHub unless the user says to.

## Rules (each break goes on the list)

An item exists only when the PR does something a guideline below says to avoid. It names that guideline and
says why the PR needed it anyway: "I needed to <the thing we avoid> because <reason>". Something that bends no
guideline is not an item, however interesting (a GPU flag, a test that no longer uses the clock, a design
choice). The only items with no reason are ones Jeff explicitly asked for: "because Jeff asked for it".
Keep each item short, in plain words a non-engineer could follow: a summary, not an inventory. The diff holds
the details, so don't list every package, file, setting or test an item covers.

1. **Dead code**: none. Code that is never called but is needed in a non-obvious way (e.g. Python pickling)
   is listed.
2. **Core edits**: avoid them. Only allowed when they solve a general problem for many modules and people,
   never just to help this task. Any that remain go FIRST on the list, one item per file, saying what breaks
   without it and why it can't live outside core.
3. **Modules**: for every dimos module added or edited, list its name and new/changed input and output topics.
4. **Stream message types**: list every new one. Never reuse an existing type hackily (e.g. cramming
   other data into the `seq` field of an LCM message).
5. **Hardcoded constants / magic numbers**: avoid. Make the value configurable (module config, with a comment
   on why someone would change it) or derive it. A true constant goes in constants.py; nothing robot- or
   task-specific goes there. List any that remain.
6. **Tests**: test behavior, not internals; never test setting/getting Python attributes. Avoid tests whose
   passing run depends on the clock (a sleep, or a timeout that could expire on a slow machine): wait on an
   event (process exits, pipe closes) instead. Testing that a timeout fires is not a reason for a short
   hardcoded one. Mocked lidars/cameras don't test the sensor: flag meaningless hardware tests. List only the
   tests that still depend on the clock; a test whose waits all end on an event, have no limit, or have a
   limit of 0 (it gives up at once) is fine and is NOT listed.
7. **Polling in modules** (especially hardware or high-rate ones): avoid. List every place that still polls,
   with why it can't be avoided.
8. **This PR's own rules** from pr_check (its `rulesPath`: new dependencies, new outputs, ...): each one listed
   the same way.

## Format

```
Exceptions: <PR url> (<branch>)
<one line: what the change does>
- Core edit: I needed to change <what> in <path/to/file> because <what breaks without it, and why it can't live outside core>.
- <Guideline>: I needed to <the thing that guideline says to avoid> in <path/to/file> because <reason>.
- <Guideline>: I needed to <thing> in <path/to/file> because Jeff asked for it.
Modules:
  <ModuleName>  in: <topic>: <Type>, ...  out: <topic>: <Type>, ...
```

`<Guideline>` is the short name of the rule bent: Core edit, Dead code, New message type, Hardcoded value,
Clock-based test, Polling, or a rule from this PR's rules file (New dependency, ...). Write each file as its full
path (the page shows just the file name, linked to the file). A "New message type" item is only for a real new
type (a new class in dimos/msgs or a new LCM definition); a new topic carrying an existing type is not one.

No narration: never mention reviewers, review rounds, earlier versions, other PRs' history or who asked for
what (except "because Jeff asked for it"). Each item states the break and its reason as they stand now.

Never write what the PR does NOT do ("no core edits", "Modules: no stream changes"). Leave out the Modules block
when no module changed. With no breaks at all, the list is the summary line plus "No exceptions."

A good example:

```
- Core edit: I needed to add Python's call format in native/rust/dimos-module/src/rpc.rs because without it
  Python can't call any Rust module's functions, and every Rust module would otherwise copy the same ~800 lines.
- Hardcoded value: I needed to hardcode the wire version and tag 4040 in native/rust/dimos-module/src/rpc.rs
  because Rust and Python must use the exact same values to read each other's messages, so they can't be settings.
```

A full list that passed strict review: ~/.claude/skills/pr_review_self/good_example_dimsim_zenoh.md

## Wording audit prompt

Judge only the text. Flag every line that:
- Says something is absent or fine ("no core edits", "no new message types", "all tests pass"). Only the
  whole list being "No exceptions." is allowed.
- Declares a break without a reason (a file or constant with no why).
- Over-explains, repeats itself, or uses jargon or code names where plain words would do.
- Puts a core edit anywhere but first.
- Is missing the one-line summary, or has more than one.
- Doesn't name the guideline it bends, or names none from the rules (a GPU flag or a design note is not a
  break): delete it.
- Doesn't read "<Guideline>: I needed to <the avoided thing> ... because <reason>" (or "because Jeff asked for
  it"), e.g. it describes what the code does instead of why the PR had to bend the rule.
- Narrates: mentions a reviewer, a review round, an earlier version, or who asked for something (other than
  "because Jeff asked for it"). Rewrite it as the reason itself.
- Lists a test whose passing run doesn't depend on the clock (its waits end on an event or have no limit):
  delete it.
- Writes a file without its path, or names a "New message type" item that doesn't start with the type's name, or
  isn't a real new message type (a new topic with an existing type is not one): rewrite it, or delete it.

For each: the line, the problem in a few words, and a rewrite (or "delete"). Never invent a reason: where one
is missing, end the rewrite with "because <REASON NEEDED>". If nothing is wrong, say OK.

## Strict review prompt

Be adversarial: the author's reason is a claim to test, not evidence. For each item, look in the diff for a
concrete way to follow the rule (a config field, a derived value, an event to wait on instead of a timeout, a
push instead of a poll, an existing type or helper, a change outside core). If you can name one, the verdict
is `fix` and says that way. Call it `justified` only when you looked and no such way exists, and say why. An
item with no reason is `fix` even when the break itself is fine. Report every rule break in the diff that the
list leaves out as `missing`. Listing a break is never a reason for it.

## Report

Verdict first: "passes" or "N to fix". Then one line per item: `justified` / `fix` / `missing`, the item, and
one plain sentence on what to change (or why no way exists). Then the wording problems with rewrites.
