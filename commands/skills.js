import { Command } from "jsr:@cliffy/command@1.0.0-rc.7"
import { DtkError } from "../errors.js"
import { dimstack } from "../config.js"
import { dim } from "../style.js"

// Claude Code skills dtk installs: every skill folder in the team's dimstack repo under skills/jeff-hykin/
const skillsFolder = "skills/jeff-hykin"
const skillsIn = (root) => Object.fromEntries([...Deno.readDirSync(`${root}/${skillsFolder}`)].filter((each) => each.isDirectory).map((each) => [each.name, `${skillsFolder}/${each.name}`]).sort())
const skillsDir = `${Deno.env.get("HOME")}/.claude/skills`

// the folder's contents into target (dax's built-in cp nests the folder itself inside an existing target)
const copyInto = (source, target) => {
    Deno.mkdirSync(target, { recursive: true })
    for (const entry of Deno.readDirSync(source)) {
        if (entry.isDirectory) {
            copyInto(`${source}/${entry.name}`, `${target}/${entry.name}`)
        } else {
            Deno.copyFileSync(`${source}/${entry.name}`, `${target}/${entry.name}`)
        }
    }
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
        const root = await dimstack({ pull: true })
        const skills = skillsIn(root)
        const unknown = names.filter((name) => !skills[name])
        if (unknown.length) {
            throw new DtkError(`dtk: no such skill: ${unknown.join(", ")} (have: ${Object.keys(skills).join(", ")})`)
        }
        for (const name of names.length ? names : Object.keys(skills)) {
            const source = `${root}/${skills[name]}`
            const text = read(`${source}/SKILL.md`)
            if (text === null) {
                console.log(`${name}: missing from ${source}`)
                continue
            }
            const before = read(`${skillsDir}/${name}/SKILL.md`)
            copyInto(source, `${skillsDir}/${name}`)
            console.log(`${name}: ${before === null ? "installed" : before === text ? "unchanged" : "updated"}`)
        }
        console.log(dim(`from ${root}, into ${skillsDir}; a running Claude Code session picks them up on its next turn`))
    })

export default new Command()
    .name("skills")
    .description("The team's Claude Code skills from dimstack (every folder in skills/jeff-hykin/)")
    .action(async () => {
        const root = await dimstack({ pull: false })
        for (const [name, path] of Object.entries(skillsIn(root))) {
            const installed = read(`${skillsDir}/${name}/SKILL.md`)
            const state = installed === null ? "not installed" : installed === read(`${root}/${path}/SKILL.md`) ? "installed" : "out of date"
            console.log(`${name.padEnd(22)} ${state}`)
        }
        console.log(dim(`dtk skills install [name...] installs or updates them (from ${root})`))
    })
    .command("install", install)
