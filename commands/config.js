import { Command } from "jsr:@cliffy/command@1.0.0-rc.7"
import { configPath, loadConfig } from "../config.js"
import { dim } from "../style.js"

const example = {
    pr_check: {
        checkers: ["~/my_checkers/", "~/other/one_checker.js"],
        disabled: ["frame_names"],
    },
}

export default new Command()
    .name("config")
    .description(`Show dtk's config file (${configPath}, or $DTK_CONFIG)`)
    .action(() => {
        console.log(configPath)
        console.log(JSON.stringify(loadConfig(), null, 4))
        console.log(dim(`keys it reads:\n${JSON.stringify(example, null, 4)}`))
        console.log(dim("pr_check.checkers: extra checker files or folders of them (each like pr_check/checks/*.js); pr_check.disabled: checker ids to skip"))
    })
