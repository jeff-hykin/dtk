// Everything checks share about one PR: GitHub's view of it, a checkout of its head, and its diff against the base.
import $ from "jsr:@david/dax@0.42.0"
import { findDimosRepo } from "../python.js"

export const lockfilePattern = /(^|\/)(uv\.lock|Cargo\.lock|flake\.lock|deno\.lock|package-lock\.json|pnpm-lock\.yaml|yarn\.lock|poetry\.lock|[^/]*\.lock)$/
export const testPattern = /(^|\/)(tests?\/|test_[^/]*$|[^/]*_test\.[a-z]+$|[^/]*\.test\.[a-z]+$|conftest\.py$)/
// shared machinery every module and run goes through; edits here need a reason on the exception list
export const corePatterns = [
    /^dimos\/core\//,
    /^dimos\/protocol\//,
    /^dimos\/memory2?\//,
    /^dimos\/stream\//,
    /^dimos\/spec\//,
    /^dimos\/hosted\//,
    /^dimos\/cli\//,
    /^dimos\/(constants|__init__|conftest)\.py$/,
    /^native\/rust\/dimos-module\//,
    /^native\/cpp\/include\/dimos\//,
]

export const isLockfile = (path) => lockfilePattern.test(path)
export const isTest = (path) => testPattern.test(path)
export const isCore = (path) => corePatterns.some((pattern) => pattern.test(path))

/** `https://github.com/o/r/pull/12`, `o/r#12`, or `12` (dimensionalOS/dimos) → { owner, repo, number } */
export function parsePrRef(ref) {
    const url = /github\.com\/([^/]+)\/([^/]+)\/pull\/(\d+)/.exec(ref)
    if (url) {
        return { owner: url[1], repo: url[2], number: Number(url[3]) }
    }
    const short = /^([^/\s]+)\/([^#\s]+)#(\d+)$/.exec(ref)
    if (short) {
        return { owner: short[1], repo: short[2], number: Number(short[3]) }
    }
    if (/^\d+$/.test(ref)) {
        return { owner: "dimensionalOS", repo: "dimos", number: Number(ref) }
    }
    throw new Error(`not a PR url or number: ${ref}`)
}

const prKeyOf = ({ owner, repo, number }) => owner.toLowerCase() === "dimensionalos" && repo === "dimos" ? `${number}` : `${owner}_${repo}_${number}`

/** Where one PR's records (exception list, addressed flags, output) are kept between runs: `$DIMOS_PR_DIR` or ~/.local/share/dimos/prs, then the number. Not /tmp: macOS deletes files there after 3 unread days. */
export function prDirOf(id) {
    const root = Deno.env.get("DIMOS_PR_DIR") ?? `${Deno.env.get("HOME")}/.local/share/dimos/prs`
    return `${root}/${prKeyOf(id)}`
}

/** Where one PR's head/base checkouts go: /tmp, since they're big and rebuilt on demand. */
export function prCheckoutDirOf(id) {
    return `${Deno.env.get("DIMOS_PR_CHECKOUTS") ?? "/tmp/dimos/checkouts"}/${prKeyOf(id)}`
}

/** Unified diff (-U0) → per file: status, paths, added lines by head line number, removed line count, hunks. */
export function parseDiff(text) {
    const files = []
    let file = null
    let newLine = 0
    for (const line of text.split("\n")) {
        if (line.startsWith("diff --git ")) {
            const match = /^diff --git a\/(.*) b\/(.*)$/.exec(line)
            file = { path: match?.[2] ?? "", oldPath: match?.[1] ?? "", status: "modified", binary: false, added: new Map(), removed: 0, hunks: [] }
            files.push(file)
        } else if (!file) {
            continue
        } else if (line.startsWith("new file mode")) {
            file.status = "added"
        } else if (line.startsWith("deleted file mode")) {
            file.status = "deleted"
        } else if (line.startsWith("rename from ")) {
            file.status = "renamed"
        } else if (line.startsWith("Binary files ")) {
            file.binary = true
        } else if (line.startsWith("@@")) {
            const match = /^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@/.exec(line)
            newLine = Number(match[3])
            file.hunks.push({ oldStart: Number(match[1]), oldCount: Number(match[2] ?? 1), newStart: newLine, newCount: Number(match[4] ?? 1) })
        } else if (line.startsWith("+") && !line.startsWith("+++")) {
            file.added.set(newLine, line.slice(1))
            newLine += 1
        } else if (line.startsWith("-") && !line.startsWith("---")) {
            file.removed += 1
        }
    }
    return files
}

/** Every head line a file's change touches: added lines, plus where lines were only removed. */
export function touchedLines(file) {
    const lines = new Set(file.added.keys())
    for (const hunk of file.hunks) {
        if (hunk.newCount === 0) {
            lines.add(hunk.newStart)
        }
    }
    return lines
}

async function gh(args) {
    return JSON.parse(await $`gh ${args}`.quiet().text())
}

const prFields = [
    "number", "title", "url", "state", "isDraft", "mergeable", "mergeStateStatus", "headRefName", "headRefOid",
    "baseRefName", "labels", "statusCheckRollup", "body", "author", "reviewDecision",
].join(",")

/** Loads the PR: metadata from GitHub, head checked out at <checkouts>/head (a detached worktree of a local clone), and the diff. */
export async function loadPr(ref, { repoPath = null } = {}) {
    const id = parsePrRef(ref)
    const slug = `${id.owner}/${id.repo}`
    const dir = prDirOf(id)
    const checkouts = prCheckoutDirOf(id)
    Deno.mkdirSync(dir, { recursive: true })
    Deno.mkdirSync(checkouts, { recursive: true })
    const meta = await gh(["pr", "view", String(id.number), "-R", slug, "--json", prFields])
    // a merged or closed PR needs nothing: don't spend a fetch, a checkout or any checks on it
    if (meta.state !== "OPEN" && !Deno.env.get("DTK_PR_CHECK_CLOSED")) {
        throw new Error(`${slug}#${id.number} is ${meta.state.toLowerCase()}: nothing to check (set DTK_PR_CHECK_CLOSED=1 to check it anyway)`)
    }

    const clone = repoPath ?? findDimosRepo("dimos/core/module.py")
    if (!clone) {
        throw new Error("no local dimos clone found (set DIMOS_REPO)")
    }
    const git = (args) => $`git -C ${clone} ${args}`.quiet()
    await git(["fetch", "-q", "origin", `+refs/pull/${id.number}/head:refs/dtk/pr/${id.number}`, `+refs/heads/${meta.baseRefName}:refs/dtk/base/${meta.baseRefName}`])
    const head = meta.headRefOid
    const mergeBase = async () => (await git(["merge-base", head, `refs/dtk/base/${meta.baseRefName}`]).noThrow().text()).trim()
    let base = await mergeBase()
    if (!base && (await git(["rev-parse", "--is-shallow-repository"]).text()).trim() === "true") {
        // a shallow clone (someone fetched with --depth) hides the shared history: restore it once
        await git(["fetch", "-q", "--unshallow", "origin"]).noThrow()
        base = await mergeBase()
    }
    if (!base) {
        throw new Error(`no common history between the PR head and ${meta.baseRefName} in ${clone}`)
    }
    const worktree = `${checkouts}/head`
    let checkedOut = null
    try {
        checkedOut = (await $`git -C ${worktree} rev-parse HEAD`.quiet().text()).trim()
    } catch {
        await $`rm -rf ${worktree}`.quiet()
        await git(["worktree", "prune"])
        await git(["worktree", "add", "-q", "--detach", worktree, head])
        checkedOut = head
    }
    if (checkedOut !== head) {
        await $`git -C ${worktree} checkout -q --detach ${head}`.quiet()
    }
    const diffText = await git(["diff", "--no-color", "--no-ext-diff", "-U0", "-M", base, head]).text()
    const files = parseDiff(diffText)
    const numstat = (await git(["diff", "--numstat", "-M", base, head]).text()).trim().split("\n").filter(Boolean)
    for (const row of numstat) {
        const [added, removed, ...rest] = row.split("\t")
        const path = rest.join("\t").replace(/^.*=> /, "").replace(/[{}]/g, "")
        const file = files.find((each) => each.path === path)
        if (file) {
            file.addedCount = added === "-" ? 0 : Number(added)
            file.removedCount = removed === "-" ? 0 : Number(removed)
        }
    }

    const readCache = new Map()
    return {
        ...id,
        slug,
        dir,
        meta,
        clone,
        worktree,
        head,
        base,
        files,
        /** a file's text at the PR head ("" when it's gone) */
        read(path) {
            if (!readCache.has(path)) {
                try {
                    readCache.set(path, Deno.readTextFileSync(`${worktree}/${path}`))
                } catch {
                    readCache.set(path, "")
                }
            }
            return readCache.get(path)
        },
        /** the base's copy of a file ("" when it's new) */
        async readBase(path) {
            try {
                return await git(["show", `${base}:${path}`]).text()
            } catch {
                return ""
            }
        },
        /** a checkout of the base commit (made on first use), to tell what the PR changed from what was already there */
        async baseWorktree() {
            const path = `${checkouts}/base`
            const current = await $`git -C ${path} rev-parse HEAD`.quiet().text().catch(() => null)
            if (current?.trim() === base) {
                return path
            }
            if (current === null) {
                await $`rm -rf ${path}`.quiet()
                await git(["worktree", "prune"])
                await git(["worktree", "add", "-q", "--detach", path, base])
            } else {
                await $`git -C ${path} checkout -q --detach ${base}`.quiet()
            }
            return path
        },
        /** the dimos checkout's python, run against the PR head's source */
        python() {
            return `${clone}/.venv/bin/python`
        },
    }
}
