// The agentless checkers, in the order they run. Add one: write pr_check/checks/<id>.js (see the pr_check_add_check
// skill) and add it here; remove one by deleting its line.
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

export const checks = [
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
]
