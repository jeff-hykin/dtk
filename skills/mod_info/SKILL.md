---
name: mod_info
description: >
  Show a dimos module's info (name, file, input streams + types, output streams + types, rpc and main methods) and scan
  modules or a blueprint for streams that will not connect (an input nobody outputs, a same-name input/output with
  different types, an output nobody takes). Triggers: "mod info", "mod_info", "module info for X", "what are X's
  inputs/outputs", "scan for bad inputs/outputs/topics", "why isn't X getting data", "check this blueprint's streams".
---

# mod_info

`dtk mod_info` reads the dimos source (Python AST only; nothing is imported, so it works on any branch).

```sh
dtk mod_info CostMapper                       # one module (exact class name)
dtk mod_info voxel                            # any module whose class name contains "voxel" (up to 10)
dtk mod_info --scan path/to/blueprints.py     # every module class the file names, with its .remappings() applied
dtk mod_info --scan --modules A,B,C           # those modules wired together
dtk mod_info --scan --all                     # every module in the repo: only TYPE MISMATCH / NO PRODUCER (noisy)
dtk mod_info ... --repo ~/repos/dimos3        # another checkout (default: the cwd's git repo, else ~/repos/dimos)
```

For a blueprint by name with everything resolved (factories, imported blueprints, module references), use
`dtk graph <blueprint>`, or `dtk graph <blueprint> --json` for the data.

Run it from the dimos checkout the user means (each clone and worktree has its own branch).

## What it reports

Per module: `file:line`, bases, `inputs:` / `outputs:` as `name: Type` (`IO[T]` counts as both; inherited from module
base classes in the repo too), `rpc:` (`@rpc` methods) and `public methods:`, then its side effects:
- `child processes:` subprocess / os.system / os.exec* / multiprocessing.Process / asyncio subprocess calls, and for a
  (NativeModule launch boilerplate — executable, build_command, source_dir — is left out.)
- `file reads:` / `file writes:` / `file read/writes:` `open()` by its mode, Path read_text/write_text/mkdir/unlink...,
  json/pickle/np load and save, shutil, os.remove/rename, sqlite / SqliteStore (both).
- `native binary file I/O:` a NativeModule's config fields that name paths (`*_dir`, `*_path`, `*_file`, `*_db`,
  `*dump*`): its binary's own I/O is not Python, so these are where it reads or writes.
Each finding is `file:line  code  [in the class | elsewhere in its file]`. Found by AST over the module's file (calls,
not text, so comments and strings never match). Calls into other files' helpers are not followed: say so when it matters.

The scan uses dimos's own rule: streams connect by (name after remapping, type) (`module_coordinator._connect_streams`).
- `TYPE MISMATCH` an input and an output share a name but not a type, so they never connect. Almost always a bug.
- `NO PRODUCER` an input no module in the set outputs, so it never receives data. A bug unless it is meant to be fed
  from outside (CLI, another process, a recording).
- `NO CONSUMER` (blueprint and `--modules` scans) an output nobody in the set takes. Usually fine (recording,
  visualization); worth a look when a downstream module seems starved.
- `no declared In/Out streams` modules that make streams at runtime (e.g. RecordingPlayer): check those by hand.

Limits: a blueprint scan finds modules by class name in the file. Factories such as `vis_module(...)` or blueprints
imported from other files are not expanded, so their streams show up as NO PRODUCER / NO CONSUMER. Say so when it
matters, or add those modules with `--modules`.

## Replying on Telegram

When the request came from a chat, send the output as a markdown code block (```` ``` ````), one
module per block if there are several. Add one plain line above it for any TYPE MISMATCH or NO PRODUCER that looks
like a real bug. Split long scans across messages rather than trimming them.
