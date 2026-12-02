// print(), env-var reads, TODOs, new dependencies and big files in what the PR adds.
import { isLockfile, isTest } from "../context.js"
import { editsRustSdk, isRustSdkPin } from "./rust_sdk_repins.js"

const manifests = /(^|\/)(pyproject\.toml|Cargo\.toml|package\.json|deno\.json|flake\.nix|requirements[^/]*\.txt)$/

export default {
    id: "hygiene",
    title: "print(), env vars, TODOs, new dependencies, big files",
    tools: ["git"],
    async run(pr) {
        const prints = []
        const envReads = []
        const todos = []
        const dependencies = []
        const bigFiles = []
        for (const file of pr.files) {
            if (manifests.test(file.path)) {
                // a line the PR only edited (a comment, a version) names a package the base already had
                const baseText = await pr.readBase(file.path)
                for (const [line, text] of file.added) {
                    // repinned by the autofix bot when the shared Rust library changes (rust_sdk_repins)
                    if (editsRustSdk(pr) && isRustSdkPin(text)) {
                        continue
                    }
                    const name = text.match(/^\s*["']?([\w@./-]+?)["']?(\s*[=:<>~^!;[ ]|["',]|$)/)?.[1]
                    if (name && new RegExp(`(^|["'\\s])${name.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}(["'\\s=:<>~^!;[]|$)`, "m").test(baseText)) {
                        continue
                    }
                    if (/^\s*["']?[\w@./-]+["']?\s*[=:]|^\s*"[^"]+[<>=~^]/.test(text) && !/^\s*(#|\/\/|\[)/.test(text)) {
                        dependencies.push({ file: file.path, line, text: text.trim() })
                    }
                }
            }
            if (file.status !== "deleted" && !file.binary && file.added.size === 0 && (file.addedCount ?? 0) === 0) {
                continue
            }
            if (file.status === "added" && !isLockfile(file.path)) {
                const size = (() => {
                    try {
                        return Deno.statSync(`${pr.worktree}/${file.path}`).size
                    } catch {
                        return 0
                    }
                })()
                if (size > 500_000) {
                    bigFiles.push({ file: file.path, bytes: size })
                }
            }
            if (isTest(file.path) || isLockfile(file.path)) {
                continue
            }
            for (const [line, text] of file.added) {
                const at = { file: file.path, line, text: text.trim().slice(0, 100) }
                const rustPrint = file.path.endsWith(".rs") && /\b(println|eprintln|print|eprint|dbg)!\(/.test(text) && !/(^|\/)(main\.rs|bin\/|examples\/)/.test(file.path)
                if ((file.path.endsWith(".py") && /^\s*print\(/.test(text)) || rustPrint) {
                    prints.push(at)
                }
                if (/os\.environ|os\.getenv|Deno\.env\.get|process\.env|std::env::var/.test(text)) {
                    envReads.push(at)
                }
                if (/\b(TODO|FIXME|XXX|HACK)\b/.test(text)) {
                    todos.push(at)
                }
            }
        }
        const flags = [
            ...prints.map((at) => ({ key: `print:${at.file}:${at.text}`, file: at.file, line: at.line, message: `print at ${at.file}:${at.line}: use the logger` })),
            ...envReads.map((at) => ({ key: `env:${at.file}:${at.text}`, file: at.file, line: at.line, message: `environment variable read at ${at.file}:${at.line} \`${at.text}\`: take it through config instead` })),
            ...bigFiles.map((at) => ({ key: `big:${at.file}`, file: at.file, message: `${at.file} is ${(at.bytes / 1e6).toFixed(1)} MB: should it be in git (LFS, or fetched)?` })),
        ]
        return {
            data: { prints, envReads, todos, dependencies, bigFiles },
            flags,
            exceptionRules: dependencies.length ? [`New dependencies: ${dependencies.map((each) => each.text).join("; ")}. Each needs a reason it's worth adding.`] : [],
        }
    },
}
