import { Command } from "jsr:@cliffy/command@1.0.0-rc.7"
import $ from "jsr:@david/dax@0.42.0"
import { parse as parseYaml, parseDocument } from "npm:yaml@2.9.1"
import { DtkError } from "../errors.js"
import { cacheDir } from "../tool_store.js"
import { bold, dim, green, pad, red, yellow } from "../style.js"

// The App Store's built-in catalog lives in Desktop's source; the repo is private, so gh reads it
const catalogRepo = "dimensionalOS/dimos-desktop"
const catalogPath = "src/apps/catalog.yaml"
const appsDir = `${cacheDir}/apps`

async function catalogEntries() {
    const viaGh = await $`gh api repos/${catalogRepo}/contents/${catalogPath} -H ${"Accept: application/vnd.github.raw"}`.quiet().noThrow()
    if (viaGh.code === 0) {
        return parseYaml(viaGh.stdout)
    }
    const raw = await fetch(`https://raw.githubusercontent.com/${catalogRepo}/HEAD/${catalogPath}`).catch(() => null)
    if (raw?.ok) {
        return parseYaml(await raw.text())
    }
    const local = await fetch("http://127.0.0.1:5555/gateways/desktop/info/store").catch(() => null)
    if (local?.ok) {
        return (await local.json()).entries
    }
    throw new DtkError(`dtk apps: couldn't read the App Store catalog (${catalogRepo}/${catalogPath} needs \`gh auth login\`, or a running Desktop)`)
}

const repoOf = (url) => url.replace(/^https:\/\/github\.com\//, "").replace(/\.git$/, "").replace(/\/$/, "")

/** Every app repo: the catalog's plus `extra` (owner/name), with GitHub's canonical name and default branch, archived ones dropped. */
async function appRepos(extra = []) {
    const wanted = [
        ...(await catalogEntries()).filter((entry) => entry.url.startsWith("https://github.com/")).map((entry) => ({ name: entry.name, title: entry.title, repo: repoOf(entry.url) })),
        ...extra.map((repo) => ({ name: repo.split("/").pop(), title: "", repo })),
    ]
    const looked = await Promise.all(wanted.map(async (app) => {
        const info = await $`gh api repos/${app.repo} --jq ${"[.full_name, .default_branch, .archived] | @tsv"}`.quiet().noThrow()
        if (info.code !== 0) {
            console.error(yellow(`${app.repo}: gh can't see it, skipped`))
            return null
        }
        const [repo, branch, archived] = info.stdout.trim().split("\t")
        return { ...app, repo, branch, archived: archived === "true", dirName: repo.split("/").pop() }
    }))
    const seen = new Set()
    return looked.filter((app) => {
        if (!app || app.archived || seen.has(app.repo)) {
            return false
        }
        seen.add(app.repo)
        return true
    })
}

const indent = (text, by = "    ") => text.trimEnd().split("\n").map((line) => by + line).join("\n")

/** One app: a clean checkout of its default branch, the command, its diff, the app check, and (with push) the commit. */
async function eachApp(app, command, options) {
    const dir = `${appsDir}/${app.dirName}`
    const git = (...args) => $`git -C ${dir} ${args}`.quiet().noThrow()
    const result = { app, lines: [] }
    if (!$.path(`${dir}/.git`).existsSync()) {
        $.path(appsDir).mkdirSync()
        const cloned = await $`gh repo clone ${app.repo} ${dir} -- -q`.quiet().noThrow()
        if (cloned.code !== 0) {
            return { ...result, state: "error", detail: `clone failed: ${cloned.stderr.trim()}` }
        }
    }
    // the cache is ours, so it always starts from exactly the remote's default branch
    const fetched = await git("fetch", "-q", "origin", app.branch)
    if (fetched.code !== 0) {
        return { ...result, state: "error", detail: `fetch failed: ${fetched.stderr.trim()}` }
    }
    await git("checkout", "-q", "-B", app.branch, `origin/${app.branch}`)
    await git("reset", "-q", "--hard", `origin/${app.branch}`)
    await git("clean", "-qfd")

    const ran = await new Deno.Command(command[0], {
        args: command.slice(1),
        cwd: dir,
        env: { DTK_APP_NAME: app.name, DTK_APP_REPO: app.repo, DTK_APPS_CALLER_CWD: Deno.cwd() },
        stdin: "null",
        stdout: "piped",
        stderr: "piped",
    }).output().catch((error) => ({ code: 127, stdout: new TextEncoder().encode(""), stderr: new TextEncoder().encode(String(error.message)) }))
    const output = new TextDecoder().decode(ran.stdout) + new TextDecoder().decode(ran.stderr)
    if (output.trim()) {
        result.lines.push(indent(output))
    }
    if (ran.code !== 0) {
        return { ...result, state: "error", detail: `command exited ${ran.code}` }
    }

    await git("add", "-A")
    const stat = (await git("diff", "--cached", "--stat")).stdout.trim()
    if (!stat) {
        return { ...result, state: "unchanged" }
    }
    result.lines.push(indent(stat))
    if (options.diff) {
        result.lines.push(indent((await git("diff", "--cached")).stdout))
    }

    let checked = null
    if (options.checker) {
        const check = await $`${options.checker} app check .`.cwd(dir).quiet().noThrow()
        checked = check.code === 0
        result.lines.push(`    app check: ${checked ? green("pass") : red("FAIL")}`)
        if (!checked) {
            result.lines.push(indent(check.stdout + check.stderr, "      "))
        }
    }
    if (!options.push) {
        return { ...result, state: checked === false ? "check failed" : "changed" }
    }
    if (checked === false && !options.skipCheck) {
        return { ...result, state: "refused", detail: "app check failed (--skip-check to push anyway)" }
    }
    const committed = await git("commit", "-q", "-m", options.message)
    if (committed.code !== 0) {
        return { ...result, state: "error", detail: `commit failed: ${committed.stderr.trim()}` }
    }
    let pushed = await git("push", "-q", "origin", `HEAD:${app.branch}`)
    if (pushed.code !== 0) {
        // someone pushed meanwhile: replay ours on top, never force
        const rebased = await git("pull", "-q", "--rebase", "origin", app.branch)
        pushed = rebased.code === 0 ? await git("push", "-q", "origin", `HEAD:${app.branch}`) : rebased
    }
    if (pushed.code !== 0) {
        return { ...result, state: "error", detail: `push failed: ${pushed.stderr.trim()}` }
    }
    const sha = (await git("rev-parse", "HEAD")).stdout.trim()
    return { ...result, state: "pushed", detail: `https://github.com/${app.repo}/commit/${sha}` }
}

const stateColor = { pushed: green, changed: green, unchanged: dim, "check failed": red, refused: red, error: red }

const list = new Command()
    .description("The DimOS Desktop app repos (the App Store catalog) and their default branch; archived ones skipped")
    .option("--repo <owner/name:string>", "Also include this repo (repeatable)", { collect: true })
    .option("--json", "Print JSON")
    .action(async (options) => {
        const apps = await appRepos(options.repo ?? [])
        if (options.json) {
            console.log(JSON.stringify(apps.map(({ name, title, repo, branch }) => ({ name, title, repo, branch })), null, 4))
            return
        }
        for (const app of apps) {
            console.log(`${pad(app.name, 18)} ${pad(app.repo, 34)} ${pad(app.branch, 7)} ${dim(app.title)}`)
        }
    })

const each = new Command()
    .description(
        "Run a command in every app repo (a clean checkout of its default branch in the cache), then show each diff and its `dimos-desktop app check`. " +
            "A dry run unless --push, which commits and pushes to the default branch.",
    )
    .arguments("[command...:string]")
    .option("--push", "Commit with -m and push to each repo's default branch (never forced)")
    .option("-m, --message <message:string>", "The commit message (required with --push)")
    .option("--only <names:string[]>", "Only these apps (catalog name or repo name, comma separated)")
    .option("--repo <owner/name:string>", "Also include this repo (repeatable)", { collect: true })
    .option("--diff", "Show the full diff, not just --stat")
    .option("--skip-check", "Push even when `dimos-desktop app check` fails")
    .example("dry run", "dtk apps each -- sh -c 'echo \"# test\" >> dimos.yaml'")
    .example("edit dimos.yaml everywhere", "dtk apps each --diff -- dtk apps yaml-edit fix.js")
    .example("then push it", "dtk apps each --push -m 'dimos.yaml: ...' -- dtk apps yaml-edit fix.js")
    .action(async function (options, ...words) {
        // cliffy keeps everything after `--` aside, so `-- sh -c '...'` arrives here untouched
        const command = [...words, ...this.getLiteralArgs()]
        if (command.length === 0) {
            throw new DtkError("dtk apps each: need a command, e.g. dtk apps each -- sh -c '...'")
        }
        if (options.push && !options.message) {
            throw new DtkError("dtk apps each: --push needs -m MESSAGE")
        }
        let apps = await appRepos(options.repo ?? [])
        if (options.only) {
            const unknown = options.only.filter((name) => !apps.some((app) => app.name === name || app.dirName === name))
            if (unknown.length) {
                throw new DtkError(`dtk apps each: no such app: ${unknown.join(", ")} (have: ${apps.map((app) => app.name).join(", ")})`)
            }
            apps = apps.filter((app) => options.only.includes(app.name) || options.only.includes(app.dirName))
        }
        const checker = await $.which("dimos-desktop")
        if (!checker) {
            console.error(yellow("dimos-desktop isn't on PATH, so no app check"))
        }
        // each repo is its own checkout, so they all run at once; each prints as a block when done
        const results = await Promise.all(apps.map(async (app) => {
            const result = await eachApp(app, command, { ...options, checker })
            const color = stateColor[result.state]
            console.log(`${bold(app.name)} ${dim(`${app.repo}@${app.branch}`)}  ${color(result.state)}${result.detail ? `  ${result.detail}` : ""}`)
            for (const line of result.lines) {
                console.log(line)
            }
            return result
        }))
        console.log("")
        for (const { app, state, detail } of results) {
            console.log(`${pad(app.name, 18)} ${pad(stateColor[state](state), 13)} ${detail ?? ""}`)
        }
        if (!options.push && results.some((result) => result.state === "changed" || result.state === "check failed")) {
            console.log(dim(`dry run: checkouts in ${appsDir}; add --push -m "..." to commit and push`))
        }
        if (results.some((result) => ["error", "refused", "check failed"].includes(result.state))) {
            Deno.exit(1)
        }
    })

const yamlEdit = new Command()
    .description(
        "Edit ./dimos.yaml with a script, keeping its comments and layout. The script default-exports `(doc, app) => {}`; " +
            "`doc` is a `yaml` Document (doc.setIn([...], v), doc.getIn, doc.deleteIn), `app` is {name, repo, path}. Meant for `dtk apps each -- dtk apps yaml-edit <script.js>`.",
    )
    .arguments("<script:string> [file:string]")
    .action(async (_, script, file = "dimos.yaml") => {
        // under `dtk apps each` the cwd is the app's repo, so a relative script is relative to where each was run
        const base = Deno.env.get("DTK_APPS_CALLER_CWD") ?? Deno.cwd()
        const scriptPath = $.path(base).resolve(script)
        const edit = (await import(scriptPath.toFileUrl().href)).default
        if (typeof edit !== "function") {
            throw new DtkError(`dtk apps yaml-edit: ${scriptPath} must default-export a function (doc, app) => {}`)
        }
        const text = Deno.readTextFileSync(file)
        const doc = parseDocument(text)
        if (doc.errors.length) {
            throw new DtkError(`dtk apps yaml-edit: ${file} doesn't parse: ${doc.errors[0].message}`)
        }
        // re-serialising reflows the whole file, so only the edit's own lines are carried back onto the original
        const indent = Number(text.match(/^( +)\S/m)?.[1].length ?? 2)
        const serialise = () => doc.toString({ indent, lineWidth: 0, flowCollectionPadding: false })
        const untouched = serialise()
        await edit(doc, { name: Deno.env.get("DTK_APP_NAME"), repo: Deno.env.get("DTK_APP_REPO"), path: $.path(file).resolve().toString() })
        const edited = serialise()
        if (edited === untouched) {
            return
        }
        const scratch = $.path(Deno.makeTempDirSync({ prefix: "dtk_yaml_edit_" }))
        try {
            scratch.join("original").writeTextSync(text)
            scratch.join("untouched").writeTextSync(untouched)
            scratch.join("edited").writeTextSync(edited)
            const merge = (...flags) => $`git merge-file -p ${flags} ${scratch.join("original")} ${scratch.join("untouched")} ${scratch.join("edited")}`.quiet().noThrow()
            let merged = await merge()
            if (merged.code !== 0) {
                // the edit sits next to lines the serialiser reflows: only those overlapping lines take the reformatted text
                merged = await merge("--theirs")
                console.error(`dtk apps yaml-edit: a few lines of ${file} next to the edit are reformatted`)
            }
            Deno.writeTextFileSync(file, merged.stdout)
        } finally {
            scratch.removeSync({ recursive: true })
        }
    })

export default new Command()
    .name("apps")
    .description("The DimOS Desktop app repos: list them, or run one change across all of them")
    .action(function () {
        this.showHelp()
    })
    .command("list", list)
    .command("each", each)
    .command("yaml-edit", yamlEdit)
