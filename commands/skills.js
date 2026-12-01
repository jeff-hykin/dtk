import { Command } from "jsr:@cliffy/command@1.0.0-rc.7"
import { DtkError } from "../errors.js"
import { dim } from "../style.js"

// Claude Code skills shipped in ../skills/<name>/SKILL.md
const skillNames = ["pr_review_self", "pr_review_other_ppl", "check_exceptions", "mod_info", "pr_check_add_check", "dimos_messages"]

const skillsDir = `${Deno.env.get("HOME")}/.claude/skills`

async function skillSource(name) {
    // fetch reads file: and https: alike, so this works from a checkout or a remote install
    const response = await fetch(new URL(`../skills/${name}/SKILL.md`, import.meta.url))
    if (!response.ok) {
        throw new DtkError(`dtk: could not fetch skill ${name} (${response.status})`)
    }
    return await response.text()
}

function installedText(name) {
    try {
        return Deno.readTextFileSync(`${skillsDir}/${name}/SKILL.md`)
    } catch {
        return null
    }
}

const install = new Command()
    .description("Install (or update) dtk's Claude Code skills into ~/.claude/skills")
    .arguments("[names...:string]")
    .action(async (_, ...names) => {
        const unknown = names.filter((name) => !skillNames.includes(name))
        if (unknown.length > 0) {
            throw new DtkError(`dtk: no such skill: ${unknown.join(", ")} (have: ${skillNames.join(", ")})`)
        }
        for (const name of names.length > 0 ? names : skillNames) {
            const text = await skillSource(name)
            const before = installedText(name)
            Deno.mkdirSync(`${skillsDir}/${name}`, { recursive: true })
            Deno.writeTextFileSync(`${skillsDir}/${name}/SKILL.md`, text)
            const state = before === null ? "installed" : before === text ? "unchanged" : "updated"
            console.log(`${name}: ${state}`)
        }
        console.log(dim(`in ${skillsDir}; a running Claude Code session picks them up on its next turn`))
    })

export default new Command()
    .name("skills")
    .description("Claude Code skills for dimos work (pr_review_self, pr_review_other_ppl, check_exceptions, mod_info, pr_check_add_check, dimos_messages)")
    .action(async () => {
        for (const name of skillNames) {
            const before = installedText(name)
            const state = before === null ? "not installed" : before === await skillSource(name) ? "installed" : "out of date"
            console.log(`${name.padEnd(18)} ${state}`)
        }
        console.log(dim("dtk skills install [name...] installs or updates them"))
    })
    .command("install", install)
