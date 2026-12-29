// Real-vs-sim before/after sliders, one per viewframe. Plain JS, no build.
//
//     mountViewframeSliders(container, data)
//
// data = {
//     viewframes: [{ name, why, real: "img/x_real.jpg", sim: "img/x_sim.jpg" | null, voxels: "img/x_vox.jpg" | null, alongM }],
//     simNote: "text shown where there is no sim render",
// }
// Left of the divider = real, right = sim (or the voxel render, toggled per card or for all). Drag anywhere on the
// image (mouse or touch); vertical swipes still scroll the page. Returns { setPanel(kind), setBright(on) }.

/** @param {HTMLElement} container @param {any} data */
function mountViewframeSliders(container, data) {
    const cards = []
    const style = document.createElement("style")
    style.textContent = `
        .vfs-list { display: grid; gap: 28px }
        .vfs-card { display: grid; gap: 8px; min-width: 0 }
        .vfs-head { display: flex; flex-wrap: wrap; align-items: baseline; gap: 4px 12px }
        .vfs-name { font: 600 15px/1.3 var(--vfs-mono, ui-monospace, monospace); color: var(--vfs-ink, inherit) }
        .vfs-why { color: var(--vfs-muted, #777); font-size: 14px; line-height: 1.4; flex: 1 1 260px }
        .vfs-toggle { display: inline-flex; border: 1px solid var(--vfs-line, #8884); border-radius: 6px; overflow: hidden }
        .vfs-toggle button { font: 500 12px/1 var(--vfs-mono, ui-monospace, monospace); padding: 7px 10px; border: 0;
            background: transparent; color: var(--vfs-muted, #777); cursor: pointer }
        .vfs-toggle button[aria-pressed="true"] { background: var(--vfs-accent, #e8a33d); color: var(--vfs-on-accent, #111) }
        .vfs-toggle button:focus-visible { outline: 2px solid var(--vfs-accent, #e8a33d); outline-offset: -2px }
        .vfs-stage { position: relative; width: 100%; max-width: 100%; aspect-ratio: 1280 / 800; overflow: hidden;
            background: #000; border-radius: 4px; touch-action: pan-y; user-select: none; -webkit-user-select: none; cursor: ew-resize }
        .vfs-stage img, .vfs-stage .vfs-empty { position: absolute; inset: 0; width: 100%; height: 100%; display: block;
            pointer-events: none; -webkit-user-drag: none }
        .vfs-stage [hidden] { display: none }
        .vfs-stage.bright img { filter: brightness(1.7) contrast(1.05) }
        .vfs-real { clip-path: inset(0 calc(100% - var(--x, 50%)) 0 0) }
        .vfs-empty { display: grid; place-items: center; padding: 0 0 0 50%; text-align: center; color: #ccc; font-size: 13px;
            background: repeating-linear-gradient(135deg, #1b1d22 0 14px, #23262c 14px 28px) }
        .vfs-empty span { max-width: 22em; padding: 0 16px }
        .vfs-bar { position: absolute; top: 0; bottom: 0; left: var(--x, 50%); width: 2px; margin-left: -1px;
            background: #fff; box-shadow: 0 0 0 1px #0006; pointer-events: none }
        .vfs-knob { position: absolute; top: 50%; left: 50%; width: 30px; height: 30px; margin: -15px 0 0 -15px; border-radius: 50%;
            background: #fff; box-shadow: 0 1px 4px #0008; display: grid; place-items: center; font: 700 13px/1 sans-serif; color: #222 }
        .vfs-tag { position: absolute; top: 8px; padding: 3px 7px; border-radius: 4px; background: #000a; color: #fff;
            font: 500 11px/1.2 var(--vfs-mono, ui-monospace, monospace); pointer-events: none; letter-spacing: .04em }
        .vfs-tag.left { left: 8px } .vfs-tag.right { right: 8px }
    `
    container.appendChild(style)
    const list = document.createElement("div")
    list.className = "vfs-list"
    container.appendChild(list)

    for (const view of data.viewframes) {
        const card = document.createElement("section")
        card.className = "vfs-card"
        card.id = view.name
        const head = document.createElement("div")
        head.className = "vfs-head"
        const name = document.createElement("div")
        name.className = "vfs-name"
        name.textContent = view.name
        const why = document.createElement("div")
        why.className = "vfs-why"
        why.textContent = view.why + (view.alongM != null ? ` (${Math.round(view.alongM)} m into the walk)` : "")
        const toggle = document.createElement("div")
        toggle.className = "vfs-toggle"
        toggle.setAttribute("role", "group")
        toggle.setAttribute("aria-label", "right side shows")
        const simButton = document.createElement("button")
        simButton.type = "button"
        simButton.textContent = "sim"
        const voxButton = document.createElement("button")
        voxButton.type = "button"
        voxButton.textContent = "voxels"
        toggle.append(simButton, voxButton)
        head.append(name, toggle, why)

        const stage = document.createElement("div")
        stage.className = "vfs-stage"
        const right = document.createElement("img")
        right.alt = ""
        right.loading = "lazy"
        right.decoding = "async"
        const empty = document.createElement("div")
        empty.className = "vfs-empty"
        const emptyText = document.createElement("span")
        emptyText.textContent = data.simNote || "no sim render yet"
        empty.appendChild(emptyText)
        const real = document.createElement("img")
        real.className = "vfs-real"
        real.alt = `real camera image, ${view.name}`
        real.loading = "lazy"
        real.decoding = "async"
        real.src = view.real
        const bar = document.createElement("div")
        bar.className = "vfs-bar"
        const knob = document.createElement("div")
        knob.className = "vfs-knob"
        knob.textContent = "\u2194"
        bar.appendChild(knob)
        const tagLeft = document.createElement("div")
        tagLeft.className = "vfs-tag left"
        tagLeft.textContent = "REAL"
        const tagRight = document.createElement("div")
        tagRight.className = "vfs-tag right"
        stage.append(right, empty, real, bar, tagLeft, tagRight)
        card.append(head, stage)
        list.appendChild(card)

        const setPanel = (kind) => {
            const source = kind === "sim" ? view.sim : view.voxels
            simButton.setAttribute("aria-pressed", String(kind === "sim"))
            voxButton.setAttribute("aria-pressed", String(kind !== "sim"))
            tagRight.textContent = kind === "sim" ? "SIM" : "VOXELS"
            if (source) {
                right.src = source
                right.hidden = false
                empty.hidden = true
            } else {
                right.hidden = true
                empty.hidden = false
                emptyText.textContent = kind === "sim" ? (data.simNote || "no sim render yet") : "no voxel render"
            }
        }
        simButton.addEventListener("click", () => setPanel("sim"))
        voxButton.addEventListener("click", () => setPanel("voxels"))
        setPanel(view.sim ? "sim" : "voxels")

        let dragging = false
        const moveTo = (clientX) => {
            const box = stage.getBoundingClientRect()
            const fraction = Math.min(1, Math.max(0, (clientX - box.left) / box.width))
            stage.style.setProperty("--x", `${(fraction * 100).toFixed(2)}%`)
        }
        stage.addEventListener("pointerdown", (event) => {
            dragging = true
            moveTo(event.clientX)
            try {
                stage.setPointerCapture(event.pointerId)
            } catch (error) {
                // capture is optional
            }
        })
        stage.addEventListener("pointermove", (event) => {
            if (dragging) {
                moveTo(event.clientX)
            }
        })
        for (const type of ["pointerup", "pointercancel", "lostpointercapture"]) {
            stage.addEventListener(type, () => {
                dragging = false
            })
        }
        stage.tabIndex = 0
        stage.setAttribute("aria-label", `${view.name}: left/right arrows move the divider`)
        stage.addEventListener("keydown", (event) => {
            if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") {
                return
            }
            const now = parseFloat(stage.style.getPropertyValue("--x") || "50")
            const next = Math.min(100, Math.max(0, now + (event.key === "ArrowLeft" ? -5 : 5)))
            stage.style.setProperty("--x", `${next}%`)
            event.preventDefault()
        })
        cards.push({ setPanel, stage })
    }

    return {
        setPanel(kind) {
            for (const card of cards) {
                card.setPanel(kind)
            }
        },
        setBright(on) {
            for (const card of cards) {
                card.stage.classList.toggle("bright", on)
            }
        },
    }
}

if (typeof window !== "undefined") {
    window.mountViewframeSliders = mountViewframeSliders
}
