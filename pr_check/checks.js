// The agentless checkers in run order; add one as pr_check/checks/<id>.js plus a line here, or list it in dtk's config (skill: pr_check_add_check).
import { configRelative, loadConfig } from "../config.js"
import github from "./checks/github.js"
import prDescription from "./checks/pr_description.js"
import linesChanged from "./checks/lines_changed.js"
import coreEdits from "./checks/core_edits.js"
import modules from "./checks/modules.js"
import blueprints from "./checks/blueprints.js"
import tests from "./checks/tests.js"
import comments from "./checks/comments.js"
import constants from "./checks/constants.js"
import deadCode from "./checks/dead_code.js"
import hygiene from "./checks/hygiene.js"
import polling from "./checks/polling.js"
import swallowed from "./checks/swallowed.js"
import oneLineFunctions from "./checks/one_line_functions.js"
import pins from "./checks/pins.js"
import rustSdkRepins from "./checks/rust_sdk_repins.js"
import messageTypes from "./checks/message_types.js"
import frameNames from "./checks/frame_names.js"

export const builtinChecks = [
    github,
    prDescription,
    linesChanged,
    coreEdits,
    modules,
    blueprints,
    tests,
    comments,
    constants,
    deadCode,
    hygiene,
    polling,
    swallowed,
    oneLineFunctions,
    pins,
    rustSdkRepins,
    messageTypes,
    frameNames,
]

/** The built-in checkers, then those from the config's pr_check.checkers (files or folders), minus pr_check.disabled. */
export async function loadChecks() {
    const config = loadConfig().pr_check ?? {}
    const extra = []
    const errors = []
    for (const entry of config.checkers ?? []) {
        const location = configRelative(entry)
        let files = [location]
        try {
            if (!/^[a-z]+:\/\//.test(location) && Deno.statSync(location).isDirectory) {
                files = [...Deno.readDirSync(location)].filter((each) => each.isFile && each.name.endsWith(".js")).map((each) => `${location}/${each.name}`).sort()
            }
        } catch (error) {
            errors.push(`config checker ${entry}: ${error.message}`)
            continue
        }
        for (const file of files) {
            try {
                const check = (await import(/^[a-z]+:\/\//.test(file) ? file : `file://${file}`)).default
                if (!check?.id || typeof check.run !== "function") {
                    throw new Error("its default export needs an id and a run(pr)")
                }
                extra.push({ ...check, source: file })
            } catch (error) {
                errors.push(`config checker ${file}: ${error.message}`)
            }
        }
    }
    const disabled = new Set(config.disabled ?? [])
    return { checks: [...builtinChecks, ...extra].filter((check) => !disabled.has(check.id)), errors }
}
