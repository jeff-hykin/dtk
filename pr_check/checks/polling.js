// Loops in non-test code that sleep or wait with a timeout between checks: polling, which the exception list must justify.
import { isTest } from "../context.js"
import { calleeName, findAll, lineOf, parsePython } from "../python_ast.js"
import { inRustTest, parseRust, rustCallee } from "../rust_ast.js"

const waits = new Set(["sleep", "wait", "wait_for", "poll", "recv_timeout", "wait_timeout", "park_timeout"])

export default {
    id: "polling",
    title: "Polling loops in non-test code",
    tools: ["git"],
    async run(pr) {
        const found = []
        for (const file of pr.files) {
            if (!file.path.endsWith(".py") || isTest(file.path) || file.status === "deleted" || !file.added.size) {
                continue
            }
            const tree = await parsePython(file.path, pr.read(file.path))
            for (const loop of findAll(tree.rootNode, ["while_statement", "for_statement"])) {
                const pauses = findAll(loop, "call").filter((call) => waits.has(calleeName(call)))
                const touched = [lineOf(loop), ...pauses.map(lineOf)].some((line) => file.added.has(line))
                if (pauses.length && touched) {
                    found.push({ file: file.path, line: lineOf(loop), loop: loop.text.split("\n")[0].trim(), pause: pauses[0].text.slice(0, 80) })
                }
            }
        }
        for (const file of pr.files) {
            if (!file.path.endsWith(".rs") || isTest(file.path) || file.status === "deleted" || !file.added.size) {
                continue
            }
            const tree = await parseRust(file.path, pr.read(file.path))
            for (const loop of findAll(tree.rootNode, ["loop_expression", "while_expression", "for_expression"])) {
                const pauses = findAll(loop, "call_expression").filter((call) => waits.has(rustCallee(call)))
                const touched = [lineOf(loop), ...pauses.map(lineOf)].some((line) => file.added.has(line))
                if (pauses.length && touched && !inRustTest(loop)) {
                    found.push({ file: file.path, line: lineOf(loop), loop: loop.text.split("\n")[0].trim().slice(0, 60), pause: pauses[0].text.slice(0, 80) })
                }
            }
        }
        return {
            data: { found },
            flags: found.map((each) => ({
                key: `${each.file}:${each.loop}:${each.pause}`,
                file: each.file,
                line: each.line,
                message: `polling loop at ${each.file}:${each.line} (\`${each.loop}\` … \`${each.pause}\`): react to an event, callback or message instead; if it truly can't (e.g. a fixed-rate control loop), it goes on the exception list with why`,
            })),
            exceptionRules: found.length ? [`Polling the PR adds or edits: ${found.map((each) => `${each.file}:${each.line}`).join(", ")}. Each place that still polls goes on the list with why it can't wait on an event.`] : [],
        }
    },
}
