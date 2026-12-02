// Dependency pins (Cargo, uv, pyproject, flake) the PR points at a GitHub commit that isn't on that repo's default branch: after a squash merge or branch delete it's gone.
import $ from "jsr:@david/dax@0.42.0"
import { editsRustSdk, isRustSdkPin } from "./rust_sdk_repins.js"

const manifest = /(^|\/)(Cargo\.toml|Cargo\.lock|pyproject\.toml|uv\.lock|requirements[^/]*\.txt|package\.json|deno\.json)$/
const repoUrl = /github\.com[/:]([\w.-]+)\/([\w.-]+?)(?:\.git)?(?=[/?#@"'\s]|$)/
const sha = /\b([0-9a-f]{40})\b/
const defaults = new Map()

async function onDefaultBranch(owner, repo, sha) {
    const key = `${owner}/${repo}`
    if (!defaults.has(key)) {
        defaults.set(key, (await $`gh api repos/${key} --jq .default_branch`.quiet().text()).trim())
    }
    const compare = await $`gh api repos/${key}/compare/${defaults.get(key)}...${sha} --jq .status`.quiet().noThrow()
    // "behind" or "identical": the commit is in the default branch's history
    return { branch: defaults.get(key), onIt: ["behind", "identical"].includes(compare.stdout.trim()), status: compare.stdout.trim() || compare.stderr.trim().slice(0, 80) }
}

function flakePins(text) {
    try {
        return Object.values(JSON.parse(text).nodes ?? {}).map((node) => node.locked).filter((locked) => locked?.type === "github")
    } catch {
        return []
    }
}

export default {
    id: "pins",
    title: "Dependency pins to commits that aren't on the dependency's main branch",
    tools: ["gh"],
    async run(pr) {
        const candidates = new Map()
        const sdkEdited = editsRustSdk(pr)
        for (const file of pr.files) {
            if (manifest.test(file.path)) {
                for (const [line, text] of file.added) {
                    const repo = repoUrl.exec(text)
                    const commit = sha.exec(text)
                    // the autofix bot repins these to this branch and back to main on merge (rust_sdk_repins)
                    if (repo && commit && !(sdkEdited && isRustSdkPin(text))) {
                        candidates.set(`${repo[1]}/${repo[2]}@${commit[1]}`, { owner: repo[1], repo: repo[2], sha: commit[1], file: file.path, line })
                    }
                }
            }
            if (file.path.endsWith("flake.lock") && file.status !== "deleted") {
                const before = new Set(flakePins(await pr.readBase(file.path)).map((locked) => locked.rev))
                // a Rust module's flake pins the dimos repo for its Rust library: repinned with it (rust_sdk_repins)
                const sdkRepin = (locked) => sdkEdited && /(^|\/)rust\/flake\.lock$/.test(file.path) && locked.owner?.toLowerCase() === "dimensionalos" && locked.repo === "dimos"
                for (const locked of flakePins(pr.read(file.path)).filter((each) => !before.has(each.rev) && !sdkRepin(each))) {
                    candidates.set(`${locked.owner}/${locked.repo}@${locked.rev}`, { owner: locked.owner, repo: locked.repo, sha: locked.rev, file: file.path, line: null })
                }
            }
        }
        const pins = []
        for (const pin of candidates.values()) {
            pins.push({ ...pin, ...(await onDefaultBranch(pin.owner, pin.repo, pin.sha)) })
        }
        const bad = pins.filter((pin) => !pin.onIt)
        return {
            data: { pins },
            flags: bad.map((pin) => ({
                key: `${pin.file}:${pin.owner}/${pin.repo}@${pin.sha}`,
                file: pin.file,
                line: pin.line,
                message: `${pin.file} pins ${pin.owner}/${pin.repo} to ${pin.sha.slice(0, 10)}, which isn't on its ${pin.branch} (${pin.status}): merge that first and pin the merged commit, or it breaks when the branch is squashed or deleted`,
            })),
        }
    },
}
