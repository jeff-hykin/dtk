// Tests the PR adds or edits, and their clock-dependent parts: sleeps, timeouts, polling, timing numbers not in constants.
import { isTest, touchedLines } from "../context.js"
import { ancestor, calleeName, endLineOf, findAll, importedNames, kids, lineOf, nameOf, parsePython, topLevelAssignments } from "../python_ast.js"
import { isRustTestFunction, parseRust, rustCallee, rustName } from "../rust_ast.js"

const timingCalls = /^(sleep|wait|wait_for|wait_until|poll|poll_until|until|retry|join|result|get|monotonic|perf_counter|time)$/
const timingKeyword = /timeout|interval|delay|deadline|period|poll|retries|retry|backoff|wait|_hz$|^hz$|rate|seconds|_s$|_ms$/i
const clockReads = /^(time|monotonic|perf_counter)$/
const trivialNumbers = new Set(["0", "1", "2", "-1", "0.0", "1.0"])
// a timeout of 0 gives up at once: it doesn't wait on the clock
const isZero = (use) => use.number !== undefined && /^0+(\.0*)?$/.test(String(use.number).replace(/_/g, ""))

// os.path.join(a, b), posixpath.join(...), "sep".join(parts): building a string, not waiting on a thread
const isPathOrStringJoin = (call, args) => args.filter((arg) => arg.type !== "," && arg.type !== "(" && arg.type !== ")").length !== 1 || /(path|^["'].*["']|\bstr)\.join$/.test(kids(call)[0]?.text ?? "")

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
            } else if (["sleep", "wait", "wait_for", "join"].includes(name) && ["integer", "float", "identifier", "attribute"].includes(arg.type) && !(name === "join" && isPathOrStringJoin(call, args))) {
                uses.push({ kind: `${name}()`, line: lineOf(arg), code: call.text.slice(0, 80), value: arg })
            }
        }
        if (name === "sleep" && ancestor(call, ["while_statement", "for_statement"])) {
            uses.push({ kind: "polling_loop", line: lineOf(call), code: call.text.slice(0, 80) })
        }
    }
    return uses
}

const rustTiming = new Set(["sleep", "timeout", "recv_timeout", "wait_timeout", "from_millis", "from_secs", "from_secs_f32", "from_secs_f64", "from_micros", "from_nanos", "interval"])

async function rustTests(pr, tests, flags) {
    for (const file of pr.files) {
        if (!file.path.endsWith(".rs") || file.status === "deleted") {
            continue
        }
        const tree = await parseRust(file.path, pr.read(file.path))
        const touched = touchedLines(file)
        const fileConstants = new Map(findAll(tree.rootNode, ["const_item", "static_item"]).map((item) => [rustName(item), { line: lineOf(item), value: kids(item).at(-2)?.text ?? "" }]))
        for (const fn of findAll(tree.rootNode, "function_item").filter(isRustTestFunction)) {
            const start = lineOf(fn)
            const end = endLineOf(fn)
            if (![...touched].some((line) => line >= start && line <= end)) {
                continue
            }
            const name = rustName(fn)
            const timing = []
            for (const call of findAll(fn, "call_expression").filter((each) => rustTiming.has(rustCallee(each)))) {
                const args = kids(kids(call).find((child) => child.type === "arguments") ?? { children: [] })
                const value = args.find((arg) => ["integer_literal", "float_literal", "identifier", "scoped_identifier"].includes(arg.type))
                const use = { kind: `${rustCallee(call)}()`, line: lineOf(call), code: call.text.slice(0, 80) }
                if (!value) {
                    timing.push(use)
                } else if (/_literal$/.test(value.type)) {
                    timing.push({ ...use, source: "literal", number: value.text })
                } else if (fileConstants.has(value.text)) {
                    timing.push({ ...use, source: "this test file", number: fileConstants.get(value.text).value, definedAt: fileConstants.get(value.text).line })
                } else {
                    timing.push({ ...use, source: "expression" })
                }
            }
            timing.splice(0, timing.length, ...timing.filter((use) => !isZero(use)))
            const magicNumbers = findAll(fn, ["integer_literal", "float_literal"])
                .filter((number) => !trivialNumbers.has(number.text.replace(/_/g, "")) && !ancestor(number, "index_expression"))
                .map((number) => ({ line: lineOf(number), number: number.text }))
            tests.push({ file: file.path, name, line: start, added: touched.has(start), timing, magicNumbers })
            for (const use of timing.filter((each) => each.source === "literal" || each.source === "this test file")) {
                const where = use.source === "this test file" ? ` (set to ${use.number} at line ${use.definedAt}, not in a constants module)` : ""
                flags.push({
                    key: `${file.path}:${name}:${use.code}`,
                    file: file.path,
                    line: use.line,
                    message: `${name} depends on the clock: \`${use.code}\`${where}. Wait on an event (a channel message, a task finishing) instead; if a timeout must stay, it goes on the exception list with why.`,
                })
            }
        }
    }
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
                timing.splice(0, timing.length, ...timing.filter((use) => !isZero(use)))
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
        await rustTests(pr, tests, flags)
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
