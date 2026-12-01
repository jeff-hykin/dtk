# dtk todo

Add to this freely. Checked = done and verified.

## Next up

- [x] `dtk fk` — deno rewrite of `~/Commands/kd`: same six pattern groups, plus the ports and
      the docker containers. Takes the process table once per pass instead of re-running `ps` per
      group, and polls until the pids are actually gone rather than sleeping 0.5 s and declaring
      failure. Never signals its own pid, its parent, or anything with `claude` in it. `--dry-run`
      lists without killing; verified that way (killing Jeff's live processes was not on).
- [x] `dtk log` — prints the absolute path and opens it ($EDITOR first, then the desktop
      opener); `--no-open` just prints, `--all` lists every log newest-first. A new `log_path.py`
      asks dimos for `constants.LOG_DIR` and honours `DIMOS_RUN_LOG_DIR`. It deliberately does not
      call `_get_log_file_path()`: with no run in progress that invents a fresh timestamped name
      for a file nobody has written.
- [x] `dtk update <name>` now checks before it downloads: a binary's cached etag+size is
      compared against a HEAD of the release asset, so it says "already current" instead of
      re-downloading; `--force` still downloads regardless. It also works for a binary while dtk
      runs from a checkout, which it did not before.
- [~] `dtk run <args>` — a wrapper around `dimos run` built for an agent to read. 1-6 done and
      verified on CudaLaptop against `coordinator-mock`; 7 and 8 are written but could not be
      exercised, because that dimos branch has no `make_transport` for them to subscribe through
      (they say so and the run continues):
    1. behaves like `dimos run`
    2. prints the absolute path of the full jsonl log
    3. always enables dtop
    4. builds every native module first, so nothing stale is ever used
    5. checks the blueprint for modules writing to the same topic and warns
       `Warning, possible topic fighting on <topic> with [<module names>]`. Also prints topics that
       look like misspellings: a dangling output on one module and a dangling input on another of
       the same type but a different name, where neither name starts with `_`
    6. hides ordinary module output and lets warnings through. Says when a module needs a full nix
       build (hook `NativeModule` at runtime to notice a build command starting). De-duplicates
       warnings and errors so they do not flood: split on the logger prefix rather than per line,
       and ignore the timestamp when comparing. A module that dies gets a large, unmissable notice
    7. starts a tf listener; if the tree is broken or inconsistent after the first 30 s it warns.
       One warning per KIND of breakage (multiple parents, multiple trees) but it keeps watching
    8. every 60 s prints the Hz of topics above 0.5 Hz, and which modules are using a lot of CPU
       or memory
    - [~] BLOCKED: 7 and 8 need a dimos branch that has `make_transport`. CudaLaptop's dimos6
          has none at all, so there is nothing for them to subscribe through; they say so and the
          run carries on. The lookup tries three module paths.

## `dtk data <verb>` — one namespace for recordings

Every verb takes a recording and works out for itself whether it is a memory2 `.db` or an
`.mcap` (sqlite header vs `MCAP0` magic, not the extension). Every verb works on both: where
the tool underneath reads only one format, the recording is converted first (kept in
`~/.cache/dtk/converted`, keyed on path + mtime + size) — to_video, to_rrd and tf tree on an
.mcap; check on a .db. `topic copy` works across formats by converting the one topic.

- [x] image encodings per stream on every conversion path (mcap->db, db->db, db->mcap,
      mcap->mcap): `--encode TOPIC=keep|raw|jpeg[:Q]`, shared code in `tools/image_recode/`.
      png, jpeg, webp and 8-bit jxl decode; 16-bit depth is never put through jpeg

- [x] `dtk data <verb>` command group, with format sniffing and a shared "wrong format" warning
- [x] `dtk data summary <db|mcap>` — wire up `db_summary` (already handles both)

### topics

- [x] `dtk data topic rename <recording> <old> <new>` — mcap via `mcap_edit --rename`, db via
      a new `db_rename` (ALTER TABLE on the stream's table family plus the `_streams` row, so it
      costs the same whatever the recording weighs)
    - mcap: `mcap_edit --rename OLD=NEW` (in place, rewrites only the chunks that mention it)
    - db: nothing exists yet — new
- [x] `dtk data topic delete <recording> <topic>`
    - mcap: `mcap_edit --delete TOPIC`
    - db: `db_delete <db> <stream>`
- [x] `dtk data topic copy --from A --to B --topic NAME`
    - db: `db_cp --from --to --stream`
    - mcap: a new `mcap_edit --copy-topic-from OTHER.mcap:TOPIC`. Nothing already in the
      destination moves: the new chunks land where the old summary started and a fresh summary
      is written past them, so it costs the size of what is copied, not of the file it lands in.
      The channel and schema are renumbered on the way in.
    - [~] copying between a .db and an .mcap still means converting one first, and that is where
          it stays: the two formats encode differently (LCM vs CDR) and a single-stream converter
          would be a second, half-tested copy of `db_to_mcap`/`mcap_to_db`. The error says which
          command to run.

### tf

- [x] `dtk data tf full_check <recording>` — new `tf_check` tool, db and mcap. Reads every tf
      message in the file, not a window at the start, and reports: a frame with two parents, a
      cycle, more than one root, an edge that stops early or starts late relative to the
      recording, an edge published both statically and dynamically, and an edge published exactly
      once on a dynamic stream. Exits 1 when it finds anything. Only `tf` + `tf_static` by
      default; `--all-streams` folds in rival TFMessage streams too.
    - [x] a frame referenced by a message header but never published is reported as `unplaced`.
          Only the leading `header.frame_id` is read, and only when what comes out looks like a
          frame name: CDR is well defined, LCM's offset differs per type (Odometry decodes,
          CameraInfo does not), and a wrong guess would cost more trust than a missed stream.
- [x] `dtk data tf rename <recording> <old> <new>` — mcap via a new `mcap_edit --rename-tf-frame`,
      db via a new `db_tf_rename`. Both re-encode the tf message, because a name of a different
      length moves every field after it.
    - [~] tf only: a message whose own header names the old frame still names it. Rewriting it
          needs the payload's type to re-align every field after the string, which is a per-type
          decoder for every message in the file — out of proportion to the fix. Instead
          `tf full_check` now REPORTS it (`unplaced`), and both rename tools say so when they
          finish, so the problem is always visible even though it is not automatic.
    - [x] `dtk data topic frame <recording.db> <stream> --header OLD=NEW --child OLD=NEW` —
          `db_frame_rename` rewrites one stream's `header.frame_id` / `child_frame_id`, using a
          per-type count of the array lengths LCM writes before the header. The rows it touches
          are backed up next to the recording first. mcap is refused (CDR re-padding).
- [x] `dtk data tf add <recording> '<json>'` — one edge or a list:
      `{parent, child, translation, rotation, static}`, translation defaulting to [0,0,0] and
      rotation to [0,0,0,1] in ROS 2's x,y,z,w order, either also accepted as {x,y,z[,w]}.
      A static edge goes on `tf_static` the way ROS 2 does AND is republished on `tf` every
      0.45 s, because dimos does not read tf_static yet. A dynamic edge is appended to every tf
      message already in the file, so it arrives at the rate tf is already published at rather
      than one this invented. A recording with no tf at all gets a `tf` stream created for it.
      Works for a db (`db_tf_add`) and an mcap (`mcap_edit --add-tf`).
- [x] `dtk data tf namespace <recording> all --with <prefix> [--except a,b,c]` — both formats,
      through the same rename path. Running it twice prefixes twice; nothing distinguishes an
      already-prefixed name from one that starts that way.
- [x] `dtk data tf reroot <recording>` (db only, `db_tf_reroot`) — `odom -> base_link -> ... ->
      mid360_link` becomes `odom -> mid360_link -> base_link -> ...`. The static base -> lidar
      chain (refused unless constant) is composed into one mount; the edge that hung the lidar
      off it becomes `lidar -> base_link`, published where the old one was. `odom -> lidar` comes
      from `pointlio_odometry` when it has messages (written at its own row timestamps, old
      `odom -> base_link` messages dropped), else from the existing edge. `--pose-of` says which
      frame a pose really is, since the go2 recordings' odometry labels the lidar's pose
      `base_link`. Idempotent. Applied to the 8 mid360 recordings 2026-10-16.

### conversions

- [x] `dtk data to_mcap <db>` — `db_to_mcap`; warn and stop if handed an mcap
- [x] `dtk data to_db <mcap>` — `mcap_to_db`; warn and stop if handed a db
- [x] `dtk data to_video <db> <stream>` — `to_video`
- [x] `dtk data lcm_to_cdr <mcap>` — `mcap_lcm_to_cdr`; mcap only for now, warn on a db
- [x] `dtk data heatmap <recording>` — `heatmap` (already handles both)
- [x] `dtk data to_rrd <recording>`
    - `db_to_rrd` for the conversion
    - cache the result under the dtk cache keyed on the input, so re-running reuses it
    - open it at the end with a globally installed `rerun`
    - if there is no global `rerun`, offer to install one rather than failing

## `dtk data add` — replay a module over a recording

Mutates the recording in place: replays the named inputs at 1x speed into the module and writes
the module's outputs back into the same `.db` / `.mcap`.

```sh
dtk data add <db_or_mcap_file> '[
    {
        "module": "<path to module python file>:<ModuleName>",
        "inputs": {"lidar": "pointlio_lidar"},
        "tf_remappings": {},
        "outputs": {"global_map": "global_map"},
        "overwrite": true
    }
]'
```

- [x] parse the json, resolve `path.py:ModuleName`, and run it through the shared `dtk python`
      project resolution. The class is imported under its REAL dotted name, not a synthetic one:
      the coordinator pickles it to a worker and a pickled class travels as module-name plus
      qualname.
- [x] replay the mapped inputs at 1x, through `Store.replay(speed=...)`
- [x] write the mapped outputs back into the recording
- [x] `overwrite`: before the replay, rename each stream that would be overwritten to
      `_delete_me_<name>`, point the replay's inputs at the renamed one where it is also an input,
      and drop the `_delete_me_` streams once the replay finishes. Nothing is destroyed until the
      new data exists — and if a stream produced nothing, the old one is KEPT and said so.
- [x] `--from` and `--duration`, plus `--speed`
- [x] `--namespace`. memory2 only accepts identifier-shaped stream names, so `run1_` works and
      `run1/` does not; that is checked before anything is renamed.
- [x] `tf_remappings` is `{"old": "new"}`, rewriting `header.frame_id` on the way INTO the
      module and leaving the output as the module wrote it.
    - [x] verified: with `{"odom": "world"}`, the input stream still reads `odom` and what the
          module echoed back reads `world`. Finding it needed a fix — a dimos message carries
          `frame_id` / `child_frame_id` on ITSELF, not under a `header`, so the ROS-shaped lookup
          silently matched nothing.

Answered: the coordinator spins the modules up. **But `ModuleCoordinator.deploy()` kills its
worker on both machines tested** — EOFError on the Mac (dimos3 and dimos6), ConnectionResetError
on CudaLaptop (dimos6) — with a plain script and no dtk involved. So `data add` falls back to
building the module in this process, loudly, and `--in-process` skips the attempt. That fallback
is the path that is actually tested.

- [~] BLOCKED, not skipped: verify the coordinator path once `ModuleCoordinator.deploy()` works.
      It kills its worker from a bare script on both machines available (EOFError on the Mac,
      ConnectionResetError on CudaLaptop) while `dimos run` is fine, so this is a dimos-side
      thing to chase, not a dtk one.

## Tools registered in dtk

All of the above are registered: `db_cp`, `db_delete`, `db_tree`, `db_to_rrd`, `mcap_edit`,
`mcap_check`, `mcap_lcm_to_cdr`, on top of the original nine.

Also in `~/Commands` and not yet asked for: `mcap_recover`, `rrd_summary`, `rrd_thin`,
`replay_map`, `dimos_graph`, `memworld`, `mcap_depth_viewable`.

## Known rough edges

- [x] Every python tool now goes through one resolver (`python.js`): walk up from the paths in
      the arguments, then from the working directory, for `uv.lock` / `pyproject.toml` / `.venv`,
      and for a tool that names a `needsDimosModule`, fall back to probing the dimos clones for
      that module. `dtk python <script.py>` exposes it directly, `--where` just prints the answer.
      That is what fixed `db_to_mcap` needing `DIMOS_REPO` set by hand.
- [x] `mcap_lcm_to_cdr` hardcoded `/Users/jeffhykin/repos/dimos` in its shebang; no dtk python
      tool carries a shebang any more. `mcap_depth_viewable` and `replay_map` still do, and are
      not registered yet.
- [x] `dimos_graph` imported `dimos.core.blueprints`, which moved to
      `dimos.core.coordination.blueprints` — it could not have run. `dtk graph` is now a rewrite
      that draws one blueprint by name; `~/Commands/dimos_graph.py` still has the stale import.
- [x] `heatmap` died on `spot_small_loop.db` with an LCM fingerprint mismatch. Root cause was not
      a message version at all: that recording's cloud stream is stored as `lz4+lcm` and heatmap
      was decoding the compressed bytes. It now reads each stream's `codec_id`. The same recording
      renders a full building floorplan.
    - `tf_check` learned the same thing; `db_tf_rename` and `db_tf_add` REFUSE a compressed tf
      stream rather than writing plaintext into one, since they re-encode.
- [~] Linux `icp_stitch` needs glibc 2.34, so an Ubuntu 20.04 / L4T 35 target is out. NOT going
      to fix: the floor comes from the oldest runner GitHub still offers (ubuntu-22.04), and
      every target that matters clears it — the Orin on L4T R36 is Ubuntu 22.04 and was verified.
      Going lower would mean building in a container on an older base, which is a lot of machinery
      for a target nobody is on.

## Later

- [x] `urdf_edit` is now the dim-urdf-editor frontend. dtk serves its dim-app websocket bus
      itself (`/ws`, save / load / recent into `~/.local/share/dim/urdf_saves`, the same directory
      the desktop uses) plus `/assets/theme.css`, and `app.js` fetches `/urdf.xml` on boot so the
      file given on the command line is what opens — inside the desktop that 404s and its own
      sample stands. Verified in a real browser: 0 console errors, Recent populated from disk,
      11 links parsed from the handheld_recorder URDF.

- [~] dim-lcm-constellation is now `dtk constellation`, and the pieces are in place:
    - [x] its `spy` (Rust, sniffs LCM multicast and zenoh) has a release workflow in that repo
          building static musl for both linux arches and native for macOS, published as
          `spy-<platform>`; registered here as a `kind: "binary"` tool.
    - [x] the frontend is vendored into `tools/constellation_files/` with `theme.css`, and
          `commands/constellation.js` serves it plus the dim-app websocket bus, the same shim
          `urdf_edit` uses.
    - [x] the desktop's `/api/dimos-info` is replaced by `tools/blueprint_graph.py`, which reads
          the blueprint the way `dtk run` does; the running blueprint still comes from the dimos
          run registry, exactly as the original backend read it.
    - [x] verified end to end on CudaLaptop against a live `coordinator-mock`: the bus announces
          the host, the graph arrives with ControlCoordinator and its streams, and real spy frames
          follow — `["lcm","/coordinator_joint_state#sensor_msgs.JointState",5,1625]`.
