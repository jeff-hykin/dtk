// pr_check's checkers live in dimstack (verifiers/jeff-hykin/pr_check/, one file each) and any folders listed in dtk's config (skill: pr_check_add_check).
import { configRelative, dimstack, loadConfig } from "../config.js"

/** dimstack's checker folder; a clone from before the move to verifiers/jeff-hykin/ still has them at verifiers/pr_check/. */
async function dimstackCheckers() {
    const root = await dimstack()
    for (const folder of ["verifiers/jeff-hykin/pr_check", "verifiers/pr_check"]) {
        try {
            if (Deno.statSync(`${root}/${folder}`).isDirectory) {
                return `${root}/${folder}/`
            }
        } catch {
            continue
        }
    }
    return `${root}/verifiers/jeff-hykin/pr_check/`
}

/** Every checker from the config's pr_check.checkers (files, folders or URLs; default: dimstack's), minus pr_check.disabled. */
export async function loadChecks() {
    const config = loadConfig().pr_check ?? {}
    const sources = config.checkers ?? [await dimstackCheckers()]
    const checks = []
    const errors = []
    for (const entry of sources) {
        const location = configRelative(entry)
        let files = [location]
        try {
            if (!/^[a-z]+:\/\//.test(location) && Deno.statSync(location).isDirectory) {
                files = [...Deno.readDirSync(location)].filter((each) => each.isFile && each.name.endsWith(".js")).map((each) => `${location.replace(/\/$/, "")}/${each.name}`).sort()
            }
        } catch (error) {
            errors.push(`checkers ${entry}: ${error.message}`)
            continue
        }
        for (const file of files) {
            try {
                const check = (await import(/^[a-z]+:\/\//.test(file) ? file : `file://${file}`)).default
                if (!check?.id || typeof check.run !== "function") {
                    throw new Error("its default export needs an id and a run(pr, helpers)")
                }
                checks.push({ ...check, source: file })
            } catch (error) {
                errors.push(`checker ${file}: ${error.message}`)
            }
        }
    }
    const disabled = new Set(config.disabled ?? [])
    return { checks: checks.filter((check) => !disabled.has(check.id)), errors }
}
