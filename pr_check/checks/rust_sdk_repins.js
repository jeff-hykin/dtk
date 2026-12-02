// A PR that edits the shared Rust module library gets every Rust module repinned to its branch by the autofix bot: expected, not an exception.
export const rustSdk = /^native\/rust\/dimos-module(-macros)?\//
export const editsRustSdk = (pr) => pr.files.some((file) => rustSdk.test(file.path) || rustSdk.test(file.oldPath ?? ""))
// a Cargo pin of the dimos repo's Rust library (dimos-module or its macros)
export const isRustSdkPin = (text) => /dimos-module/.test(text) && /github\.com[/:]dimensionalOS\/dimos\b/i.test(text)

export default {
    id: "rust_sdk_repins",
    title: "Rust modules repinned to this branch (the shared Rust library changed)",
    tools: [],
    run(pr) {
        const repinned = editsRustSdk(pr) ? pr.files.filter((file) => /(^|\/)Cargo\.(toml|lock)$/.test(file.path) && [...file.added.values()].some(isRustSdkPin)).map((file) => file.path) : []
        return {
            data: { editsRustSdk: editsRustSdk(pr), repinned },
            context: repinned.length
                ? [`This PR edits the shared Rust module library (native/rust/dimos-module), so the autofix bot repins every Rust module (${repinned.length} Cargo files) to this branch on each push, and they move to main's commit when the PR merges. That's expected: don't put those pins on the exception list.`]
                : [],
        }
    },
}
