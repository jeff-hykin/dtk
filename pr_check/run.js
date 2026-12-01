// Runs the checkers on one PR and assembles the structured output; also the per-PR records (addressed flags, the
// exception list's review).
import { checks } from "./checks.js"
import { loadPr, parsePrRef, prDirOf } from "./context.js"
import { toolWorks } from "./tools.js"

export const sections = ["summary", "github", "skills", "messages", "exception_list", "checks", "errors"]

const readJson = (path, fallback) => {
    try {
        return JSON.parse(Deno.readTextFileSync(path))
    } catch {
        return fallback
    }
}

async function hash(text) {
    const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(text))
    return [...new Uint8Array(digest)].map((byte) => byte.toString(16).padStart(2, "0")).join("")
}

export const addressedPath = (dir) => `${dir}/addressed.json`
export const exceptionListPath = (dir) => `${dir}/exception_list.md`
const reviewPath = (dir) => `${dir}/exception_list.review.json`
const rulesPath = (dir) => `${dir}/exception_rules.md`

/** Marks flags addressed (false positive, or handled another way) for this PR; they stay hidden until their code changes. */
export function address(ref, ids, reason) {
    const dir = prDirOf(parsePrRef(ref))
    const addressed = readJson(addressedPath(dir), {})
    const last = readJson(`${dir}/output.json`, null)
    const known = new Map((last?.messages ?? []).map((message) => [message.id, message]))
    for (const id of ids) {
        addressed[id] = { reason, at: new Date().toISOString(), message: known.get(id)?.message ?? null }
    }
    Deno.mkdirSync(dir, { recursive: true })
    Deno.writeTextFileSync(addressedPath(dir), JSON.stringify(addressed, null, 1))
    return ids.map((id) => ({ id, known: known.has(id) }))
}

export function unaddress(ref, ids) {
    const dir = prDirOf(parsePrRef(ref))
    const addressed = readJson(addressedPath(dir), {})
    for (const id of ids) {
        delete addressed[id]
    }
    Deno.writeTextFileSync(addressedPath(dir), JSON.stringify(addressed, null, 1))
}

/** Records the exception-list reviewer's verdict for the list as it is now, at the PR head the last run saw. */
export async function recordExceptionReview(ref, verdict, note) {
    const dir = prDirOf(parsePrRef(ref))
    const list = Deno.readTextFileSync(exceptionListPath(dir))
    const last = readJson(`${dir}/output.json`, null)
    const record = { verdict, note: note ?? null, listHash: await hash(list), head: last?.summary?.head ?? null, at: new Date().toISOString() }
    Deno.writeTextFileSync(reviewPath(dir), JSON.stringify(record, null, 1))
    return record
}

async function exceptionListStatus(pr, rules) {
    const path = exceptionListPath(pr.dir)
    const base = `Rules and format: the check_exceptions skill. This PR's own rules from pr_check:`
    Deno.writeTextFileSync(rulesPath(pr.dir), [base, ...(rules.length ? rules.map((rule) => `- ${rule}`) : ["- (none)"])].join("\n") + "\n")
    let list = null
    try {
        list = Deno.readTextFileSync(path)
    } catch {
        // missing
    }
    const legacy = `${Deno.env.get("HOME")}/.local/share/cbg/guards/exceptions/${pr.number}.md`
    const status = { path, rulesPath: rulesPath(pr.dir), exists: list !== null, state: "missing", review: null }
    try {
        Deno.statSync(legacy)
        status.legacyPath = legacy
    } catch {
        // none
    }
    if (list === null) {
        return status
    }
    const review = readJson(reviewPath(pr.dir), null)
    status.review = review
    if (!review) {
        status.state = "unreviewed"
    } else if (review.listHash !== await hash(list)) {
        status.state = "stale: the list changed after its review"
    } else if (review.head && review.head !== pr.head) {
        status.state = "stale: commits since its review"
    } else {
        status.state = review.verdict === "pass" ? "passed" : "failed"
    }
    return status
}

/** Runs every checker (or `only` of them) on the PR. Never throws for a checker's failure: those go in `errors`. */
export async function runChecks(ref, { only = null } = {}) {
    const output = { summary: {}, github: null, skills: [], messages: [], addressed: [], exception_list: null, checks: {}, errors: [] }
    let pr
    try {
        pr = await loadPr(ref)
    } catch (error) {
        output.errors.push({ check: "load", message: String(error?.message ?? error) })
        return output
    }
    const addressed = readJson(addressedPath(pr.dir), {})
    const skills = new Set()
    const rules = []
    for (const check of checks) {
        if (only && !only.includes(check.id)) {
            continue
        }
        const missing = []
        for (const tool of check.tools ?? []) {
            const works = await toolWorks(tool)
            if (works !== true) {
                missing.push(works)
            }
        }
        if (missing.length) {
            output.checks[check.id] = { status: "error" }
            output.errors.push({ check: check.id, message: `needs ${missing.join("; ")}` })
            continue
        }
        try {
            const result = (await check.run(pr)) ?? {}
            output.checks[check.id] = { status: "ok", title: check.title, ...(result.data ?? {}) }
            for (const error of result.errors ?? result.data?.errors ?? []) {
                output.errors.push({ check: check.id, message: error })
            }
            if (result.github) {
                output.github = result.github
            }
            for (const skill of result.skills ?? []) {
                skills.add(skill)
            }
            rules.push(...(result.exceptionRules ?? []))
            for (const flag of result.flags ?? []) {
                const id = `${check.id}-${(await hash(`${check.id}\0${flag.key ?? flag.message}`)).slice(0, 8)}`
                const message = { id, check: check.id, file: flag.file ?? null, line: flag.line ?? null, message: flag.message }
                if (addressed[id]) {
                    output.addressed.push({ ...message, reason: addressed[id].reason })
                } else {
                    output.messages.push(message)
                }
            }
        } catch (error) {
            output.checks[check.id] = { status: "error" }
            output.errors.push({ check: check.id, message: String(error?.stack ?? error).split("\n").slice(0, 4).join(" | ") })
        }
    }
    try {
        output.exception_list = await exceptionListStatus(pr, rules)
        if (output.exception_list.state !== "passed") {
            skills.add("check_exceptions")
        }
    } catch (error) {
        output.errors.push({ check: "exception_list", message: String(error?.message ?? error) })
    }
    output.skills = [...skills]
    output.summary = {
        pr: pr.meta.url,
        branch: pr.meta.headRefName,
        base: pr.meta.baseRefName,
        head: pr.head,
        dir: pr.dir,
        checkout: pr.worktree,
        github: output.github ? (output.github.passed ? "passing" : output.github.ciRunning && !output.github.failures.length ? "ci running" : "failing") : "not checked",
        messages: output.messages.length,
        addressed: output.addressed.length,
        exception_list: output.exception_list?.state ?? "unknown",
        errors: output.errors.length,
    }
    if (!only) {
        Deno.writeTextFileSync(`${pr.dir}/output.json`, JSON.stringify(output, null, 1))
    }
    return output
}
