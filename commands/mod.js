// The built-in commands of dtk itself. Sub-tools are listed in ../registry.js
// instead, and are dispatched before cliffy ever sees the arguments.

import apps from "./apps.js"
import bench from "./bench.js"
import chat from "./chat.js"
import config from "./config.js"
import constellation from "./constellation.js"
import data from "./data.js"
import drive from "./drive.js"
import doctor from "./doctor.js"
import fk from "./fk.js"
import log from "./log.js"
import net from "./net.js"
import genBlue from "./gen_blue.js"
import graph from "./graph.js"
import tfTree from "./tf_tree.js"
import prCheck from "./pr_check.js"
import python from "./python.js"
import run from "./run.js"
import skills from "./skills.js"
import runIsolated from "./run_isolated.js"
import list from "./list.js"
import remove from "./remove.js"
import loopReplay from "./loop_replay.js"
import update from "./update.js"
import where from "./where.js"
import who from "./who.js"
import { frontend, websdk } from "./websdk.js"

export const commands = [
    run,
    runIsolated,
    chat,
    data,
    loopReplay,
    constellation,
    python,
    prCheck,
    genBlue,
    graph,
    tfTree,
    fk,
    log,
    net,
    bench,
    who,
    websdk,
    frontend,
    apps,
    drive,
    skills,
    list,
    update,
    remove,
    where,
    doctor,
    config,
]
