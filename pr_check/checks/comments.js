// Comments longer than one line that the PR adds (runs of 2+ added comment lines).
import { isLockfile } from "../context.js"

const commentLine = /^\s*(#(?!!)|\/\/|\/\*|\*(?!\/)|\*\/|--\s)/
// in these languages `//` and `*` are operators (nix's attrset merge, python's floor division)
const hashOnlyLine = /^\s*#(?!!)/
const isHashOnly = (path) => /\.(nix|py|sh|bash|zsh)$/.test(path)

export default {
    id: "comments",
    title: "Multi-line comments added",
    tools: ["git"],
    run(pr) {
        const runs = []
        for (const file of pr.files) {
            if (isLockfile(file.path) || /\.(md|txt|json|lock|ya?ml|toml)$/.test(file.path)) {
                continue
            }
            let run = null
            const lines = [...file.added.keys()].sort((a, b) => a - b)
            const pattern = isHashOnly(file.path) ? hashOnlyLine : commentLine
            for (const line of lines) {
                const isComment = pattern.test(file.added.get(line))
                if (isComment && run && line === run.end + 1) {
                    run.end = line
                } else if (isComment) {
                    run = { file: file.path, start: line, end: line }
                    runs.push(run)
                } else {
                    run = null
                }
            }
        }
        // license headers are required boilerplate, not commentary
        const license = (run) => /Copyright|Licen[cs]e|SPDX/i.test(pr.read(run.file).split("\n").slice(run.start - 1, run.end).join("\n"))
        const long = runs.filter((run) => run.end > run.start && !license(run))
        return {
            data: { count: long.length, locations: long.map((run) => `${run.file}:${run.start}-${run.end}`) },
            flags: long.map((run) => ({
                key: `${run.file}:${pr.read(run.file).split("\n").slice(run.start - 1, run.end).join("\n").trim()}`,
                file: run.file,
                line: run.start,
                message: `${run.end - run.start + 1}-line comment at ${run.file}:${run.start}: make it one line or delete it`,
            })),
        }
    },
}
