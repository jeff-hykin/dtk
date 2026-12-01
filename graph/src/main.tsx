// `dtk graph`'s page: dimos-react's BlueprintGraph (what Desktop's Launcher draws) over the data dtk inlines in #graph-data,
// plus the blueprint's wiring warnings and a module's calls, skills and RPCs on click.
import { useState } from "react"
import { createRoot } from "react-dom/client"
import { Alert, AppProvider, Badge, memorySource, Panel, Row, Text } from "dimos-react"
import { BlueprintGraph } from "dimos-react/graph"

interface Ref { module: string; ref: string; spec: string; optional: boolean; target?: string; outside?: string; error?: string }
interface Stream { name: string; type: string; direction: string; wire: string }
interface Module {
    id: string; label: string; class: string; doc: string; file?: string; line?: number
    streams: Stream[]; rpcs: string[]; skills: string[]; config: Record<string, string>
}
interface Graph { blueprint: string; modules: Record<string, Module>; refs: Ref[]; global_config: Record<string, string> }

const graph: Graph = JSON.parse(document.getElementById("graph-data")!.textContent!)
const modules = Object.values(graph.modules)
const label = (id: string) => graph.modules[id]?.label ?? id

// topic -> its writers and readers
const topics = new Map<string, { type: string; writers: string[]; readers: string[] }>()
for (const module of modules) {
    for (const stream of module.streams) {
        const topic = topics.get(stream.wire) ?? { type: stream.type, writers: [], readers: [] }
        topics.set(stream.wire, topic)
        if (stream.direction !== "in") {
            topic.writers.push(module.id)
        }
        if (stream.direction !== "out") {
            topic.readers.push(module.id)
        }
    }
}

const warnings: { tone: "warn" | "danger"; text: string }[] = []
for (const [name, topic] of topics) {
    // tf is one shared tree that many modules add frames to
    if (topic.writers.length > 1 && !topic.type.endsWith("TFMessage")) {
        warnings.push({ tone: "warn", text: `${name} is written by ${topic.writers.map(label).join(", ")}` })
    }
    if (topic.writers.length === 0 && !name.startsWith("_")) {
        warnings.push({ tone: "danger", text: `${name} is read by ${topic.readers.map(label).join(", ")}, but nothing writes it` })
    }
}
const loose = (pick: (topic: { writers: string[]; readers: string[] }) => boolean) =>
    [...topics].filter(([name, topic]) => !name.startsWith("_") && pick(topic))
for (const [output, outputTopic] of loose((topic) => topic.readers.length === 0)) {
    for (const [input, inputTopic] of loose((topic) => topic.writers.length === 0)) {
        if (outputTopic.type === inputTopic.type) {
            warnings.push({ tone: "warn", text: `misspelling? ${output} (nothing reads it) and ${input} (nothing writes it) are both ${outputTopic.type}` })
        }
    }
}
for (const ref of graph.refs) {
    if (ref.error) {
        warnings.push({ tone: "danger", text: `${label(ref.module)}.${ref.ref}: ${ref.error}` })
    } else if (!ref.target && !ref.outside && !ref.optional) {
        warnings.push({ tone: "danger", text: `${label(ref.module)}.${ref.ref} needs a ${ref.spec}, and nothing in the blueprint provides one` })
    }
}

function List({ title, items }: { title: string; items: React.ReactNode[] }) {
    if (!items.length) {
        return null
    }
    return (
        <div style={{ marginTop: 12 }}>
            <Text small muted as="div" style={{ textTransform: "uppercase", letterSpacing: ".06em", marginBottom: 4 }}>{title}</Text>
            {items.map((item, index) => <Text mono small as="div" key={index} style={{ padding: "1px 0", overflowWrap: "anywhere" }}>{item}</Text>)}
        </div>
    )
}

function ModuleCard({ id, onPick, onClose }: { id: string; onPick: (id: string) => void; onClose: () => void }) {
    const module = graph.modules[id]
    const jump = (target: string) => (
        <a href="#" onClick={(event) => { event.preventDefault(); onPick(target) }}>{label(target)}</a>
    )
    const calls = graph.refs.filter((ref) => ref.module === id).map((ref) => (
        <>{ref.ref} <Text muted>{ref.spec}</Text> → {ref.target ? jump(ref.target) : <Text muted>{ref.outside ?? ref.error ?? "nothing provides it"}</Text>}</>
    ))
    const calledBy = graph.refs.filter((ref) => ref.target === id).map((ref) => <>{jump(ref.module)}.{ref.ref}</>)
    const plainRpcs = module.rpcs.filter((rpc) => !module.skills.includes(rpc))
    const config = Object.entries(module.config).filter(([key]) => key !== "instance_name").map(([key, value]) => <>{key} = <Text muted>{value}</Text></>)
    return (
        <Panel
            title={module.label}
            actions={<button className="dr-btn" onClick={onClose} aria-label="Close">×</button>}
            style={{ position: "absolute", top: 52, right: 12, width: "min(380px, calc(100% - 24px))", maxHeight: "calc(100% - 64px)", overflowY: "auto", zIndex: 5 }}
        >
            {module.doc && <Text muted small as="div">{module.doc}</Text>}
            {module.file && (
                <Text mono small as="div" style={{ marginTop: 6, overflowWrap: "anywhere" }}>
                    <a href={`vscode://file/${encodeURI(module.file)}:${module.line}`}>{module.class}</a>
                </Text>
            )}
            <List title="Calls" items={calls} />
            <List title="Called by" items={calledBy} />
            <List title="Skills" items={module.skills} />
            <List title="RPCs" items={plainRpcs} />
            <List title="Set in the blueprint" items={config} />
        </Panel>
    )
}

function Page() {
    const [picked, setPicked] = useState<string | null>(null)
    const [showWarnings, setShowWarnings] = useState(false)
    const calls = graph.refs.filter((ref) => ref.target).length
    return (
        <div style={{ display: "flex", flexDirection: "column", height: "100vh", background: "var(--bg)", color: "var(--fg)" }}>
            <Row gap={12} wrap style={{ padding: "10px 16px" }}>
                <Text mono>{graph.blueprint}</Text>
                <Text muted small>{modules.length} modules · {topics.size} topics · {calls} calls</Text>
                {warnings.length > 0 && (
                    <a href="#" onClick={(event) => { event.preventDefault(); setShowWarnings(!showWarnings) }}>
                        <Badge tone="warn">{warnings.length} wiring warning{warnings.length === 1 ? "" : "s"}</Badge>
                    </a>
                )}
            </Row>
            {showWarnings && warnings.length > 0 && (
                <div style={{ padding: "0 16px 10px", maxHeight: "30vh", overflowY: "auto" }}>
                    <Alert tone="warn" onClose={() => setShowWarnings(false)}>
                        {warnings.map((warning, index) => <Text small as="div" tone={warning.tone} key={index}>{warning.text}</Text>)}
                    </Alert>
                </div>
            )}
            <div style={{ position: "relative", flex: 1, minHeight: 0, display: "flex" }}>
                <BlueprintGraph
                    blueprint={graph.blueprint}
                    modules={modules.map((module) => ({ name: module.id, class: module.class, streams: module.streams }))}
                    onModule={setPicked}
                    // no Desktop behind a local file to remember the layout pick in
                    rememberLayout={false}
                    aria-label={`${graph.blueprint} module graph`}
                    style={{ flex: 1, minHeight: 0 }}
                />
                {picked && <ModuleCard id={picked} onPick={setPicked} onClose={() => setPicked(null)} />}
            </div>
        </div>
    )
}

createRoot(document.getElementById("root")!).render(
    <AppProvider source={memorySource({ topics: [] })} url={false}>
        <Page />
    </AppProvider>,
)
