// Unused code the PR adds: vulture over the whole package at the PR head (so uses anywhere count), kept to added lines.
import $ from "jsr:@david/dax@0.42.0"
import { isTest } from "../context.js"

export default {
    id: "dead_code",
    title: "Dead code added (vulture)",
    tools: ["uvx"],
    async run(pr) {
        const changed = pr.files.filter((file) => file.path.endsWith(".py") && !isTest(file.path) && file.status !== "deleted")
        if (!changed.length) {
            return { data: { found: [] } }
        }
        const roots = [...new Set(changed.map((file) => file.path.split("/")[0]))]
        const result = await $`uvx vulture ${roots} --min-confidence 60 --exclude ${"*/test_*.py,*/tests/*,*/conftest.py"}`
            .cwd(pr.worktree).quiet().noThrow()
        if (result.code !== 0 && result.code !== 3 && !result.stdout) {
            throw new Error(`vulture failed: ${result.stderr.trim().slice(-300)}`)
        }
        const found = []
        for (const row of result.stdout.split("\n")) {
            const match = /^(.+?):(\d+): (.+) \((\d+)% confidence/.exec(row)
            if (!match) {
                continue
            }
            const file = changed.find((each) => each.path === match[1])
            if (file?.added.has(Number(match[2]))) {
                found.push({ file: match[1], line: Number(match[2]), message: match[3], confidence: Number(match[4]) })
            }
        }
        return {
            data: { found },
            flags: found.map((each) => ({
                key: `${each.file}:${each.message}`,
                file: each.file,
                line: each.line,
                message: `${each.message} at ${each.file}:${each.line} (${each.confidence}% sure): delete it, or if it's needed in a non-obvious way (pickling, called by name), put that on the exception list`,
            })),
        }
    },
}
