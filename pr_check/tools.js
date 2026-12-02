// The CLI tools checks depend on. Each must answer `--help`: that both documents it and proves it still exists.
import $ from "jsr:@david/dax@0.42.0"

export const tools = {
    gh: { help: ["gh", "--help"], why: "PR metadata, CI status and review threads" },
    git: { help: ["git", "--help"], why: "fetching the PR and diffing it against its base" },
    uvx: { help: ["uvx", "--help"], why: "running vulture (dead code) without installing it" },
    deno: { help: ["deno", "--help"], why: "dtk itself" },
    cargo: { help: ["cargo", "--help"], why: "rustc's dead_code warnings (cargo check, in the background)", optional: "without it, Rust dead code is a name search" },
}

const answers = new Map()

/** Does `tool --help` work? Cached for the run. */
export async function toolWorks(name) {
    if (!answers.has(name)) {
        const tool = tools[name]
        if (!tool) {
            answers.set(name, `unknown tool ${name} (add it to pr_check/tools.js)`)
        } else {
            const result = await $`${tool.help}`.quiet().noThrow()
            answers.set(name, result.code === 0 ? true : `\`${tool.help.join(" ")}\` failed (exit ${result.code})`)
        }
    }
    return answers.get(name)
}
