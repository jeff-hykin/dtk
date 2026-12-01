// The PR description: one sentence on WHY, then short Before/After bullets, nothing else (dimos's template headings and
// the ticked CLA line are allowed).
const allowedHeadings = /^##\s+(Why do we need this\?|What is this feature\?)\s*$/i

export default {
    id: "pr_description",
    title: "PR description is a why sentence plus Before/After bullets",
    tools: [],
    run(pr) {
        const body = (pr.meta.body ?? "").replace(/<!--[\s\S]*?-->/g, "").trim()
        const lines = body.split("\n").map((line) => line.trim())
        const problems = []
        const extraHeadings = lines.filter((line) => /^#{1,6}\s/.test(line) && !allowedHeadings.test(line))
        if (extraHeadings.length) {
            problems.push(`extra sections: ${extraHeadings.join(", ")}`)
        }
        const prose = lines.filter((line) => line && !/^#{1,6}\s|^[-*]\s|^\[|^- \[/.test(line))
        const why = prose[0] ?? ""
        if (!why) {
            problems.push("no sentence saying why the change is needed")
        } else if ((why.match(/[.!?](\s|$)/g) ?? []).length > 2 || prose.length > 2) {
            problems.push("the why is more than one or two short sentences")
        }
        const bullets = lines.filter((line) => /^[-*]\s/.test(line) && !/^- \[[ xX]\]/.test(line))
        const before = bullets.filter((line) => /^[-*]\s+Before:/i.test(line)).length
        const after = bullets.filter((line) => /^[-*]\s+After:/i.test(line)).length
        if (!before || !after) {
            problems.push("no Before:/After: bullets")
        }
        if (bullets.length > before + after + bullets.filter((line) => /^[-*]\s+Not done yet:/i.test(line)).length) {
            problems.push("bullets other than Before:/After:/Not done yet:")
        }
        if (pr.slug === "dimensionalOS/dimos" && !/- \[[xX]\] I have read and approved the \[CLA\]/.test(body)) {
            problems.push("the CLA box isn't ticked")
        }
        return {
            data: { ok: problems.length === 0, problems, why },
            flags: problems.map((problem) => ({ key: `description:${problem.split(":")[0]}`, message: `PR description: ${problem}` })),
        }
    },
}
