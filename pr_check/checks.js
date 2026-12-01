// The agentless checkers in run order; add one as pr_check/checks/<id>.js plus a line here (skill: pr_check_add_check).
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
import messageTypes from "./checks/message_types.js"
import frameNames from "./checks/frame_names.js"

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
    polling,
    swallowed,
    oneLineFunctions,
    pins,
    messageTypes,
    frameNames,
]
