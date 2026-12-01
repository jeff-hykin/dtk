// Tests the PR adds or edits, and the clock-dependent parts of them: sleeps, timeouts, polling, and timing numbers
// written into the test (or into the test file) instead of coming from a constants module.
import { isTest, touchedLines } from "../context.js"
import { ancestor, calleeName, endLineOf, findAll, importedNames, kids, lineOf, nameOf, parsePython, topLevelAssignments } from "../python_ast.js"

const timingCalls = /^(sleep|wait|wait_for|wait_until|poll|poll_until|until|retry|join|result|get|monotonic|perf_counter|time)$/
const timingKeyword = /timeout|interval|delay|deadline|period|poll|retries|retry|backoff|wait|_hz$|^hz$|rate|seconds|_s$|_ms$/i
const clockReads = /^(time|monotonic|perf_counter)$/
const trivialNumbers = new Set(["0", "1", "2", "-1", "0.0", "1.0"])

function timingUses(fn) {
    const uses = []
    for (const call of findAll(fn, "call")) {
        const name = calleeName(call)
        const args = kids(kids(call).find((child) => child.type === "argument_list") ?? { children: [] })
        if (clockReads.test(name) && /time\.|^monotonic|^perf_counter/.test(kids(call)[0].text)) {
            uses.push({ kind: "clock", line: lineOf(call), code: call.text.slice(0, 80) })
            continue
        }
        for (const arg of args) {
            if (arg.type === "keyword_argument") {
                const [key, , value] = kids(arg)
                if (key && value && timingKeyword.test(key.text)) {
                    uses.push({ kind: "timing_argument", line: lineOf(arg), code: arg.text.slice(0, 80), value })
                }
            } else if (["sleep", "wait", "wait_for", "join"].includes(name) && ["integer", "float", "identifier", "attribute"].includes(arg.type)) {
                uses.push({ kind: `${name}()`, line: lineOf(arg), code: call.text.slice(0, 80), value: arg })
            }
        }
        if (name === "sleep" && ancestor(call, ["while_statement", "for_statement"])) {
            uses.push({ kind: "polling_loop", line: lineOf(call), code: call.text.slice(0, 80) })
        }
    }
    return uses
}

export default {
    id: "tests",
    title: "Tests added or edited, and their timing",
    tools: ["git"],
    async run(pr) {
        const tests = []
        const flags = []
        for (const file of pr.files) {
            if (!file.path.endsWith(".py") || !isTest(file.path) || file.status === "deleted") {
                continue
            }
            const text = pr.read(file.path)
            const tree = await parsePython(file.path, text)
            const touched = touchedLines(file)
            const fileConstants = topLevelAssignments(tree)
            const imports = importedNames(tree)
            for (const fn of findAll(tree.rootNode, "function_definition")) {
                const name = nameOf(fn)
                if (!name.startsWith("test")) {
                    continue
                }
                const start = lineOf(fn)
                const end = endLineOf(fn)
                const changed = [...touched].filter((line) => line >= start && line <= end)
                if (!changed.length) {
                    continue
                }
                const timing = timingUses(fn).map(({ value, ...use }) => {
                    if (!value) {
                        return use
                    }
                    if (value.type === "integer" || value.type === "float") {
                        return { ...use, source: "literal", number: value.text }
                    }
                    const root = value.text.split(".")[0]
                    if (fileConstants.has(root)) {
                        return { ...use, source: "this test file", number: fileConstants.get(root).value, definedAt: fileConstants.get(root).line }
                    }
                    if (imports.has(root)) {
                        return { ...use, source: /constants$/.test(imports.get(root)) ? "constants module" : `imported from ${imports.get(root)}` }
                    }
                    return { ...use, source: "expression" }
                })
                const magicNumbers = findAll(fn, ["integer", "float"])
                    .filter((number) => !trivialNumbers.has(number.text) && !ancestor(number, "subscript"))
                    .map((number) => ({ line: lineOf(number), number: number.text }))
                const entry = { file: file.path, name, line: start, added: touched.has(start), timing, magicNumbers }
                tests.push(entry)
                for (const use of timing) {
                    if (use.source === "literal" || use.source === "this test file" || use.kind === "polling_loop") {
                        const where = use.source === "this test file" ? ` (set to ${use.number} at line ${use.definedAt} of the test file, not in constants.py)` : ""
                        flags.push({
                            key: `${file.path}:${name}:${use.code}`,
                            file: file.path,
                            line: use.line,
                            message: `${name} depends on the clock: \`${use.code}\`${where}. Wait on an event (process exits, pipe closes, message arrives) instead; if a timeout must stay, it goes on the exception list with why.`,
                        })
                    }
                }
            }
        }
        const timed = tests.filter((test) => test.timing.length)
        return {
            data: {
                added: tests.filter((test) => test.added).map((test) => `${test.file}::${test.name}`),
                edited: tests.filter((test) => !test.added).map((test) => `${test.file}::${test.name}`),
                tests,
            },
            flags,
            exceptionRules: timed.length
                ? [`Tests that use timeouts, sleeps or polling: ${timed.map((test) => `${test.file}::${test.name}`).join(", ")}. Each one goes on the list with why it can't wait on an event instead. Testing that a timeout fires is not a reason for a short hardcoded timeout.`]
                : [],
        }
    },
}
