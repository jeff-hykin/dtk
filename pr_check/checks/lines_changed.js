// How big the change is, leaving out lockfiles and tests.
import { isLockfile, isTest } from "../context.js"

export default {
    id: "lines_changed",
    title: "Lines changed outside lockfiles and tests",
    tools: ["git"],
    run(pr) {
        const kinds = { code: { added: 0, removed: 0, files: 0 }, test: { added: 0, removed: 0, files: 0 }, lockfile: { added: 0, removed: 0, files: 0 } }
        for (const file of pr.files) {
            const kind = isLockfile(file.path) ? "lockfile" : isTest(file.path) ? "test" : "code"
            kinds[kind].added += file.addedCount ?? file.added.size
            kinds[kind].removed += file.removedCount ?? file.removed
            kinds[kind].files += 1
        }
        return { data: { added: kinds.code.added, removed: kinds.code.removed, total: kinds.code.added + kinds.code.removed, ...kinds } }
    },
}
