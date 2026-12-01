import { Command } from "jsr:@cliffy/command@1.0.0-rc.7"
import $ from "jsr:@david/dax@0.42.0"
import { DtkError } from "../errors.js"
import { dimstackPath } from "../config.js"
import { dim } from "../style.js"

// Claude Code skills dtk installs, from the team's dimstack repo (skills/<author>/<name>/)
const skills = {
    pr_review_self: "skills/jeff-hykin/pr_review_self",
    pr_review_other_ppl: "skills/jeff-hykin/pr_review_other_ppl",
    check_exceptions: "skills/jeff-hykin/check_exceptions",
    mod_info: "skills/jeff-hykin/mod_info",
    pr_check_add_check: "skills/jeff-hykin/pr_check_add_check",
    dimos_messages: "skills/jeff-hykin/dimos_messages",
}
const skillsDir = `${Deno.env.get("HOME")}/.claude/skills`

/** Clones dimstack the first time (it's private: needs `gh auth login`), pulls it after. */
async function dimstack({ pull }) {
    const path = dimstackPath()
    try {
        Deno.statSync(`${path}/.git`)
    } catch {
        const cloned = await $`gh repo clone dimensionalOS/dimstack ${path} -- -q`.noThrow()
        if (cloned.code !== 0) {
            throw new DtkError(`dtk: couldn't clone dimensionalOS/dimstack (private: \`gh auth login\` with access to dimensionalOS)`)
        }
        return path
    }
    if (pull) {
        const pulled = await $`git -C ${path} pull -q --ff-only`.quiet().noThrow()
        if (pulled.code !== 0) {
            console.error(dim(`dtk: couldn't update ${path} (local changes?); using it as it is`))
        }
    }
    return path
}

const read = (path) => {
    try {
        return Deno.readTextFileSync(path)
    } catch {
        return null
    }
}

const install = new Command()
    .description("Install (or update) the team's Claude Code skills from dimstack into ~/.claude/skills")
    .arguments("[names...:string]")
    .action(async (_, ...names) => {
        const unknown = names.filter((name) => !skills[name])
        if (unknown.length) {
            throw new DtkError(`dtk: no such skill: ${unknown.join(", ")} (have: ${Object.keys(skills).join(", ")})`)
        }
        const root = await dimstack({ pull: true })
        for (const name of names.length ? names : Object.keys(skills)) {
            const source = `${root}/${skills[name]}`
            const text = read(`${source}/SKILL.md`)
            if (text === null) {
                console.log(`${name}: missing from ${source}`)
                continue
            }
            const before = read(`${skillsDir}/${name}/SKILL.md`)
            await $`mkdir -p ${skillsDir}/${name}`
            await $`cp -R ${source}/. ${skillsDir}/${name}/`
            console.log(`${name}: ${before === null ? "installed" : before === text ? "unchanged" : "updated"}`)
        }
        console.log(dim(`from ${root}, into ${skillsDir}; a running Claude Code session picks them up on its next turn`))
    })

export default new Command()
    .name("skills")
    .description(`The team's Claude Code skills from dimstack (${Object.keys(skills).join(", ")})`)
    .action(async () => {
        const root = await dimstack({ pull: false })
        for (const [name, path] of Object.entries(skills)) {
            const installed = read(`${skillsDir}/${name}/SKILL.md`)
            const state = installed === null ? "not installed" : installed === read(`${root}/${path}/SKILL.md`) ? "installed" : "out of date"
            console.log(`${name.padEnd(22)} ${state}`)
        }
        console.log(dim(`dtk skills install [name...] installs or updates them (from ${root})`))
    })
    .command("install", install)
