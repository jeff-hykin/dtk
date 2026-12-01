// Edits to shared machinery (module system, transports, memory, specs, shared native libs): justified on the exception list, not flagged.
import { corePatterns, isCore, isLockfile, isTest } from "../context.js"

export default {
    id: "core_edits",
    title: "Core files edited",
    tools: ["git"],
    run(pr) {
        const files = pr.files.filter((file) => (isCore(file.path) || isCore(file.oldPath)) && !isLockfile(file.path)).map((file) => ({
            path: file.path,
            status: file.status,
            test: isTest(file.path),
            added: file.addedCount ?? file.added.size,
            removed: file.removedCount ?? file.removed,
        }))
        const nonTest = files.filter((file) => !file.test)
        return {
            data: { edited: nonTest.length > 0, files, corePatterns: corePatterns.map(String) },
            exceptionRules: nonTest.length
                ? [`This PR edits core (${nonTest.map((file) => file.path).join(", ")}). Each core file must be its own item, FIRST on the list, saying what breaks without the edit and why it can't live outside core. "It was convenient" is not a reason; a core edit is only allowed when it solves a general problem for many modules.`]
                : [],
            skills: nonTest.length ? ["check_exceptions"] : [],
            context: nonTest.length
                ? [`This PR edits core: ${nonTest.map((file) => file.path).join(", ")}. Core edits should be avoided: move the change out of core if you can. Each one that stays must be justified FIRST on the exception list (what breaks without it, and why it can't live outside core).`]
                : [],
        }
    },
}
