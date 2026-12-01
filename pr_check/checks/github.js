// GitHub's own state: failing CI, unresolved greptile threads, merge conflicts, a missing backport label, draft.
import $ from "jsr:@david/dax@0.42.0"

// not real failures: fail-fast cancels siblings, code-scanning crashes can't be rerun, coverage is advice
const ignoredChecks = /^(fail-fast|Analyze \(|codecov\/)/
const failed = ["FAILURE", "ERROR", "TIMED_OUT", "STARTUP_FAILURE", "ACTION_REQUIRED"]
const running = ["IN_PROGRESS", "QUEUED", "PENDING", "WAITING", "REQUESTED", "EXPECTED"]

export default {
    id: "github",
    title: "CI, greptile, conflicts and labels on GitHub",
    tools: ["gh"],
    async run(pr) {
        const failures = []
        const pending = []
        for (const check of pr.meta.statusCheckRollup ?? []) {
            const name = check.name ?? check.context
            const state = check.conclusion || check.state || check.status
            if (ignoredChecks.test(name)) {
                continue
            }
            if (failed.includes(state)) {
                failures.push({ kind: "ci", name, url: check.detailsUrl ?? check.targetUrl ?? null, message: `${name}: ${state.toLowerCase()}` })
            } else if (running.includes(check.status) || running.includes(state)) {
                pending.push(name)
            }
        }
        const threads = await $`gh api graphql -F owner=${pr.owner} -F repo=${pr.repo} -F number=${pr.number} -f query=${
            "query($owner:String!,$repo:String!,$number:Int!){repository(owner:$owner,name:$repo){pullRequest(number:$number){reviewThreads(first:100){nodes{isResolved isOutdated comments(first:1){nodes{author{login} body url path line}}}}}}}"
        }`.quiet().json()
        const greptile = threads.data.repository.pullRequest.reviewThreads.nodes
            .filter((thread) => /greptile/i.test(thread.comments.nodes[0]?.author?.login ?? ""))
        for (const thread of greptile.filter((each) => !each.isResolved)) {
            const comment = thread.comments.nodes[0]
            failures.push({
                kind: "greptile",
                name: `${comment.path}:${comment.line ?? "?"}`,
                url: comment.url,
                message: comment.body.replace(/<[^>]+>/g, "").split("\n").find((line) => line.trim())?.slice(0, 200) ?? "",
                outdated: thread.isOutdated,
            })
        }
        if (pr.meta.mergeable === "CONFLICTING") {
            failures.push({ kind: "conflict", name: pr.meta.baseRefName, url: pr.meta.url, message: `conflicts with ${pr.meta.baseRefName}: merge it in` })
        }
        const labels = pr.meta.labels.map((label) => label.name)
        if (pr.slug === "dimensionalOS/dimos" && pr.meta.baseRefName === "main" && !labels.includes("backport:skip")) {
            failures.push({ kind: "label", name: "backport:skip", url: pr.meta.url, message: "add the backport:skip label" })
        }
        return {
            github: { passed: failures.length === 0 && pending.length === 0, ciRunning: pending.length > 0, pending, failures },
            data: {
                draft: pr.meta.isDraft,
                mergeable: pr.meta.mergeable,
                labels,
                greptile: { total: greptile.length, unresolved: greptile.filter((each) => !each.isResolved).length },
            },
        }
    },
}
