---
name: pr_check_add_check
description: Add, change or remove a checker in dtk's `dtk pr_check` (the agentless PR checks). Use for "add a check to pr_check", "pr_check should also flag X", "stop pr_check from checking Y".
---

# Adding a checker to pr_check

All in the dtk repo (`~/repos/dtk`):

- `pr_check/checks/<id>.js`: one checker per file.
- `pr_check/checks.js`: the list, in run order. Add the import and the entry; delete both to remove a checker.
- `pr_check/tools.js`: CLI tools checkers may use. A new tool needs an entry with the `--help` command that proves it
  exists and one line on why it's needed. A checker whose tool fails `--help` is reported as an error, not run.
- `pr_check/context.js`: what a checker gets (below), plus `isTest`, `isLockfile`, `isCore` and `corePatterns`.
- `pr_check/python_ast.js`: tree-sitter helpers for Python (`parsePython`, `findAll`, `kids`, `lineOf`, `nameOf`,
  `baseNames`, `calleeName`, `topLevelAssignments`, `importedNames`).

## Checkers kept outside dtk

dtk's config (`~/.config/dtk/config.json`, or `$DTK_CONFIG`; `dtk config` shows it) can add checkers from other
places and turn built-in ones off:

```json
{ "pr_check": { "checkers": ["~/my_checkers/", "~/other/one_checker.js"], "disabled": ["frame_names"] } }
```

A folder loads every `.js` in it; paths can be relative to the config file, start with `~`, or be URLs. Each file is
a checker exactly like the ones below. One that fails to load shows up in `errors` (and `dtk pr_check --list`).
It needs no imports: `run(pr, helpers)` gets `helpers.$` (dax, for shell commands), `helpers.context` (`isTest`,
`isLockfile`, `isCore`, `touchedLines`, ...), `helpers.python` and `helpers.rust` (the tree-sitter helpers below).

## A checker

```js
export default {
    id: "my_check",             // its key in the output, and the prefix of its message ids
    title: "One line on what it checks",
    tools: ["git"],             // names from pr_check/tools.js
    async run(pr) {
        return {
            data: {},           // anything; shown under checks.my_check
            flags: [],          // { key, file, line, message }: messages for the agent
            skills: [],         // skill names to turn on (dtk's skills/ or installed ones)
            exceptionRules: [], // lines added to what the exception-list reviewer is told for this PR
            context: [],        // things the agent must know that aren't fix-items (e.g. "core edits must be justified")
            errors: [],         // problems that didn't stop the checker
        }
    },
}
```

`pr` has: `owner`, `repo`, `number`, `slug`, `meta` (gh pr view json), `dir` (the PR's records folder), `worktree`
(a checkout of the head), `head`, `base`, `files` (the diff: `path`, `status`, `added` = Map of head line → text,
`hunks`, `addedCount`, `removedCount`), `read(path)` (text at head), `readBase(path)`, `python()` (the dimos
checkout's venv python; run it with `PYTHONPATH` = `pr.worktree` to import the PR's code).

Rules:
- A flag's `key` decides its id, and so whether an addressed flag stays hidden. Build it from what the flag is
  about (file plus the code text), never the line number, so it survives unrelated edits and comes back when the
  code itself changes.
- Throwing is fine: the runner records it under `errors` and runs the rest. Don't catch just to hide failures.
- Only flag things an agent can act on, with what to do in the message. Put counts and context in `data`.
- Use `exceptionRules` when a finding must be justified on the exception list rather than fixed.
- Test it: `dtk pr_check <a real PR> --checks my_check`, and once on a PR where it should find nothing.
