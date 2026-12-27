import { Command } from "jsr:@cliffy/command@1.0.0-rc.7"
import { DtkError } from "../errors.js"
import { loadChecks } from "../pr_check/checks.js"
import { address, recordExceptionReview, runChecks, sections, unaddress } from "../pr_check/run.js"
import { toolWorks, tools } from "../pr_check/tools.js"

const list = (value) => value.split(",").map((each) => each.trim()).filter(Boolean)

export default new Command()
    .name("pr_check")
    .description(
        "Agentless checks on a PR (CI, greptile, core edits, modules, blueprints, tests' timing, constants, dead code, ...),\n" +
            "as JSON. Per-PR records live in ~/.local/share/dimos/prs/<number>/ ($DIMOS_PR_DIR).",
    )
    .arguments("[pr:string]")
    .option("--only <sections:string>", `Print only these output sections, comma separated: ${sections.join(", ")}`)
    .option("--checks <ids:string>", "Run only these checkers (comma separated; see --list)")
    .option("--address <ids:string>", "Mark these message ids addressed (needs --reason); they stay hidden until their code changes")
    .option("--reason <text:string>", "Why the messages being addressed don't need a code change")
    .option("--unaddress <ids:string>", "Show these message ids again")
    .option("--exception-review <verdict:string>", "Record the exception-list reviewer's verdict (pass or fail) for the list as it is now")
    .option("--note <text:string>", "A note to keep with --exception-review")
    .option("--by <who:string>", "Who reviewed it (default agent; only the PR guard's independent reviewer passes a list)", { default: "agent" })
    .option("--list", "List the checkers and the CLI tools they need")
    .option("--tools", "Check that every CLI tool the checkers need answers --help")
    .example("everything", "dtk pr_check https://github.com/dimensionalOS/dimos/pull/5613")
    .example("just what to fix", "dtk pr_check 5613 --only github,messages")
    .example("a false positive", "dtk pr_check 5613 --address constants-1a2b3c4d --reason \"0.25 is the sensor's datasheet value\"")
    .action(async (options, pr) => {
        if (options.list) {
            const { checks, errors } = await loadChecks()
            for (const check of checks) {
                console.log(`${check.id.padEnd(18)} ${check.title}${check.tools?.length ? `  [${check.tools.join(", ")}]` : ""}${check.source ? `  (${check.source})` : ""}`)
            }
            for (const error of errors) {
                console.log(`ERROR ${error}`)
            }
            return
        }
        if (options.tools) {
            for (const [name, tool] of Object.entries(tools)) {
                const works = await toolWorks(name)
                console.log(`${works === true ? "ok  " : tool.optional ? "skip" : "FAIL"} ${name.padEnd(6)} ${works === true ? tool.why : tool.optional ? `not installed (optional: ${tool.optional})` : works}`)
            }
            return
        }
        if (!pr) {
            throw new DtkError("dtk pr_check: give a PR url or number (or --list / --tools)")
        }
        if (options.address) {
            if (!options.reason) {
                throw new DtkError("dtk pr_check: --address needs --reason")
            }
            console.log(JSON.stringify(address(pr, list(options.address), options.reason), null, 1))
            return
        }
        if (options.unaddress) {
            unaddress(pr, list(options.unaddress))
            return
        }
        if (options.exceptionReview) {
            if (!["pass", "fail"].includes(options.exceptionReview)) {
                throw new DtkError("dtk pr_check: --exception-review is pass or fail")
            }
            console.log(JSON.stringify(await recordExceptionReview(pr, options.exceptionReview, options.note, options.by), null, 1))
            return
        }
        const output = await runChecks(pr, { only: options.checks ? list(options.checks) : null })
        const wanted = options.only ? list(options.only) : null
        const unknown = (wanted ?? []).filter((section) => !sections.includes(section) && section !== "addressed")
        if (unknown.length) {
            throw new DtkError(`dtk pr_check: no section ${unknown.join(", ")} (have: ${sections.join(", ")}, addressed)`)
        }
        const shown = wanted ? Object.fromEntries(wanted.map((section) => [section, output[section]])) : output
        console.log(JSON.stringify(shown, null, 1))
    })
