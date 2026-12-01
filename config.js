// dtk's one config file: ~/.config/dtk/config.json, or $DTK_CONFIG. Missing means defaults.
import { DtkError } from "./errors.js"

const home = Deno.env.get("HOME") ?? ""
export const configPath = Deno.env.get("DTK_CONFIG") ?? `${home}/.config/dtk/config.json`

export function loadConfig() {
    let text
    try {
        text = Deno.readTextFileSync(configPath)
    } catch {
        return {}
    }
    try {
        return JSON.parse(text)
    } catch (error) {
        throw new DtkError(`dtk: ${configPath} isn't valid json: ${error.message}`)
    }
}

/** A path from the config: `~` is home, a relative path is relative to the config file. */
export function configRelative(path) {
    if (/^[a-z]+:\/\//.test(path)) {
        return path
    }
    if (path.startsWith("~/")) {
        return `${home}/${path.slice(2)}`
    }
    return path.startsWith("/") ? path : `${configPath.replace(/\/[^/]*$/, "")}/${path}`
}

/** Where the dimstack clone (team skills and PR checkers) lives: config `dimstack`, else dtk's cache. */
export function dimstackPath() {
    const configured = loadConfig().dimstack
    return configured ? configRelative(configured) : `${Deno.env.get("DTK_CACHE") ?? `${home}/.cache/dtk`}/dimstack`
}
