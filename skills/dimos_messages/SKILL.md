---
name: dimos_messages
description: Rules for dimos stream message types (dimos/msgs): reuse before adding, where a new type goes, and never carrying other data in seq, frame_id or header. Use when a PR adds or changes a message type, when pr_check flags seq misuse, or before choosing a type for a new stream.
---

# dimos message types

A stream's type is part of how modules connect: dimos wires an output to an input only when the name AND the type
match. So the type decides who can read a stream.

## Reuse first

- The existing types are in `dimos/msgs/<package>_msgs/<Name>.py` (std, geometry, sensor, nav, tf2, vision,
  visualization, trajectory, control, manipulation, ...), about 60 of them. List them with
  `ls dimos/msgs/*/` before deciding a new one is needed.
- They mirror ROS messages. If ROS has a type for the data, the dimos one is very likely already there or should be
  that ROS type.
- A list of something that has a type already (poses, points) is usually an existing array or path type, not a new one.

## Never stuff other data into a type

Don't reuse a type by putting different data in its fields:
- `seq` only orders messages (a counter). Not a region id, an index into something else, or a count.
- `frame_id` names a tf frame. Not a label, a key, or a mode.
- `header`, `data` of a std type, `covariance`, etc. mean what ROS says they mean.
If the data doesn't fit a type's fields as documented, it needs a different type.

## When a new type really is needed

- It lives in `dimos/msgs/<package>_msgs/<Name>.py`, wraps the LCM class generated in dimos-lcm
  (`from dimos_lcm.<package>_msgs import <Name> as LCM<Name>`), and sets `msg_name: ClassVar[str] = "<package>.<Name>"`.
- The LCM definition is added in the dimos-lcm repo, so dimos needs a dimos-lcm release with it. Pinning dimos to a
  dimos-lcm git branch fails lint and breaks after that branch is squashed: plan for the release.
- It goes on the PR's exception list with why no existing type fits.
