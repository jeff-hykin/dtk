// One way to answer "which python does this run under", for every python tool
// dtk carries. `uv run --project <root>` is what actually does the work; the
// only question is which root, and that is what this file settles.

import { DtkError } from "./errors.js"

// What says "a python project lives here". `.venv` is included because a
// checkout can have an environment before it has a lockfile.
const PROJECT_MARKERS = ["uv.lock", "pyproject.toml", ".venv"]

const directoryOf = (path) => {
    try {
        return Deno.statSync(path).isDirectory ? path : path.replace(/\/[^/]*$/, "")
    } catch (error) {
        return path.replace(/\/[^/]*$/, "")
    }
}

// Walks up from `startPath` until a marker turns up. Returns null at the root.
export function findProjectFrom(startPath) {
    if (!startPath) {
        return null
    }
    let at = null
    try {
        at = Deno.realPathSync(directoryOf(startPath))
    } catch (error) {
        return null
    }
    while (true) {
        for (const marker of PROJECT_MARKERS) {
            try {
                Deno.statSync(`${at}/${marker}`)
                return at
            } catch (error) {
                continue
            }
        }
        const up = at.replace(/\/[^/]*$/, "")
        if (up === at || up === "") {
            return null
        }
        at = up
    }
}

// The clones sit on different branches and not all of them have the module a
// given tool imports, so the probe is for the module rather than for a folder
// called dimos.
// `moduleRelativePath` can be a list: any one of them present is enough (dimos renamed
// memory2 to memory, and a tool that imports either should run on both kinds of clone).
// a dimos checkout keeps its modules at the root (dimos/...) or, split into packages, under packages/<name>/python
function moduleRoots(root) {
    const roots = [root]
    try {
        for (const entry of Deno.readDirSync(`${root}/packages`)) {
            if (entry.isDirectory) {
                roots.push(`${root}/packages/${entry.name}/python`)
            }
        }
    } catch (error) {
        // no packages folder: the modules are at the root
    }
    return roots
}

function hasAnyOf(root, moduleRelativePath) {
    for (const base of moduleRoots(root)) {
        for (const each of [moduleRelativePath].flat()) {
            try {
                Deno.statSync(`${base}/${each}`)
                return true
            } catch (error) {
                continue
            }
        }
    }
    return false
}

// `venvPackages` are import names that must already sit in the checkout's .venv
// (pxr, mujoco, ...): a tool that needs them can't get them from `uv --with`
// without pulling gigabytes, so it is sent to a checkout that has them.
function venvHasAll(root, venvPackages) {
    if (venvPackages.length === 0) {
        return true
    }
    let sitePackages = []
    try {
        sitePackages = [...Deno.readDirSync(`${root}/.venv/lib`)]
            .filter((each) => each.name.startsWith("python"))
            .map((each) => `${root}/.venv/lib/${each.name}/site-packages`)
    } catch (error) {
        return false
    }
    return sitePackages.some((site) =>
        venvPackages.every((name) => {
            try {
                Deno.statSync(`${site}/${name}`)
                return true
            } catch (error) {
                return false
            }
        })
    )
}

// ~/repos/dimos_wt/*, newest .venv first: worktrees are where the less common environments live
function dimosWorktrees(home) {
    const base = `${home}/repos/dimos_wt`
    const found = []
    try {
        for (const each of Deno.readDirSync(base)) {
            try {
                found.push({ path: `${base}/${each.name}`, mtime: Deno.statSync(`${base}/${each.name}/.venv`).mtime?.getTime() ?? 0 })
            } catch (error) {
                continue
            }
        }
    } catch (error) {
        return []
    }
    return found.sort((a, b) => b.mtime - a.mtime).map((each) => each.path)
}

export function findDimosRepo(moduleRelativePath, venvPackages = []) {
    const home = Deno.env.get("HOME") ?? ""
    // the clone you're standing in, then the usual places
    const enclosing = []
    for (let dir = Deno.cwd(); dir && dir !== "/"; dir = dir.replace(/\/[^/]*$/, "") || "/") {
        enclosing.push(dir)
    }
    const candidates = [
        Deno.env.get("DIMOS_REPO"),
        ...enclosing,
        `${home}/repos/dimos`,
        `${home}/repos/dimos2`,
        `${home}/repos/dimos3`,
        `${home}/repos/dimos4`,
        `${home}/repos/dimos5`,
        `${home}/repos/dimos6`,
        `${home}/dimos`,
        // only reached when a tool needs a venv package the usual clones lack
        ...(venvPackages.length > 0 ? dimosWorktrees(home) : []),
    ].filter((each) => each)
    for (const candidate of candidates) {
        if (hasAnyOf(candidate, moduleRelativePath) && venvHasAll(candidate, venvPackages)) {
            return candidate
        }
    }
    return null
}

// `startPaths` are tried in order: the file being worked on first, then the
// working directory, so `dtk graph some/repo/blueprint.py` uses that repo's
// environment whatever directory it was typed from.
export function resolveProject({ startPaths = [], needsDimosModule = null, needsVenvPackages = [] } = {}) {
    for (const startPath of [...startPaths, Deno.cwd()]) {
        const found = findProjectFrom(startPath)
        if (found !== null) {
            if (needsDimosModule === null) {
                return { root: found, why: "walked up from " + startPath }
            }
            if (hasAnyOf(found, needsDimosModule) && venvHasAll(found, needsVenvPackages)) {
                return { root: found, why: "walked up from " + startPath }
            }
            // otherwise: the right kind of project, but not one that has what is needed
        }
    }
    if (needsDimosModule !== null) {
        const repo = findDimosRepo(needsDimosModule, needsVenvPackages)
        if (repo !== null) {
            return { root: repo, why: `has ${needsDimosModule}` }
        }
        const venvNote = needsVenvPackages.length > 0 ? ` with ${needsVenvPackages.join(", ")} in its .venv` : ""
        throw new DtkError(
            `dtk: found no python project containing ${needsDimosModule}${venvNote}.\n` +
            `     Run this from inside a dimos checkout, or set DIMOS_REPO to one.`,
        )
    }
    return { root: null, why: "no project found; running with an ephemeral environment" }
}

export function uvIsInstalled() {
    try {
        new Deno.Command("uv", { args: ["--version"], stdout: "null", stderr: "null" }).outputSync()
        return true
    } catch (error) {
        return false
    }
}

function isFile(path) {
    try {
        return Deno.statSync(path).isFile
    } catch {
        return false
    }
}

export async function runPython({
    script,
    args = [],
    startPaths = [],
    needsDimosModule = null,
    needsVenvPackages = [],
    withPackages = [],
    module = null,
    verbose = false,
    capture = false,
    stdlibOnly = false,
}) {
    if (!uvIsInstalled()) {
        throw new DtkError(
            "dtk: this needs `uv`.\n" +
            "     curl -LsSf https://astral.sh/uv/install.sh | sh",
        )
    }
    // a script that imports only the standard library needs no project environment (syncing one is gigabytes)
    const { root, why } = stdlibOnly ? { root: null, why: "standard library only" } : resolveProject({ startPaths, needsDimosModule, needsVenvPackages })
    if (verbose) {
        console.error(`dtk: python project ${root ?? "(none)"} — ${why}`)
    }
    const uvArguments = ["run"]
    const env = {}
    if (root === null) {
        uvArguments.push("--no-project")
    } else {
        uvArguments.push("--project", root)
        // an existing environment is used as it is: a sync would drop its extras and could swap its interpreter
        const venvPython = `${root}/.venv/bin/python`
        if (isFile(venvPython)) {
            uvArguments.push("--no-sync")
            env.UV_PYTHON = venvPython
        }
    }
    for (const each of withPackages) {
        uvArguments.push("--with", each)
    }
    if (module !== null) {
        uvArguments.push(module, ...args)
    } else {
        uvArguments.push("python", script, ...args)
    }
    const command = new Deno.Command("uv", {
        args: uvArguments,
        env,
        stdin: capture ? "null" : "inherit",
        stdout: capture ? "piped" : "inherit",
        stderr: capture ? "piped" : "inherit",
    })
    const result = await command.output()
    if (!capture) {
        return result.code
    }
    const decoder = new TextDecoder()
    return {
        code: result.code,
        stdout: decoder.decode(result.stdout),
        stderr: decoder.decode(result.stderr),
    }
}
