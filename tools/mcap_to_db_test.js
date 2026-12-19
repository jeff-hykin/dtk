import { Database } from "jsr:@db/sqlite@0.12"
import { McapWriter } from "https://esm.sh/@mcap/core@2.1.7"
import { PoseStamped } from "https://esm.sh/jsr/@dimos/msgs@0.1.4/geometry_msgs"
import { Odometry } from "https://esm.sh/jsr/@dimos/msgs@0.1.4/nav_msgs"

const check = (a, b) => {
    if (JSON.stringify(a) !== JSON.stringify(b)) {
        throw new Error(`expected ${JSON.stringify(b)}, got ${JSON.stringify(a)}`)
    }
}

class CdrBuilder {
    constructor() {
        this.buf = new Uint8Array(2048)
        this.view = new DataView(this.buf.buffer)
        this.buf.set([0, 1, 0, 0])
        this.at = 4
    }
    align(w) {
        this.at += (w - ((this.at - 4) % w)) % w
    }
    u8(v) {
        this.buf[this.at++] = v
    }
    i32(v) {
        this.align(4)
        this.view.setInt32(this.at, v, true)
        this.at += 4
    }
    u32(v) {
        this.align(4)
        this.view.setUint32(this.at, v, true)
        this.at += 4
    }
    f32(v) {
        this.align(4)
        this.view.setFloat32(this.at, v, true)
        this.at += 4
    }
    f64(v) {
        this.align(8)
        this.view.setFloat64(this.at, v, true)
        this.at += 8
    }
    str(s) {
        const bytes = new TextEncoder().encode(s)
        this.u32(bytes.length + 1)
        this.buf.set(bytes, this.at)
        this.at += bytes.length + 1
    }
    header(sec, ns, frameId) {
        this.i32(sec)
        this.u32(ns)
        this.str(frameId)
    }
    done() {
        return this.buf.slice(0, this.at)
    }
}

const cdrPose = (ns, frameId, vals) => {
    const b = new CdrBuilder()
    b.header(1700, ns, frameId)
    vals.forEach((v) => b.f64(v))
    return b.done()
}
const cdrOdom = (ns, frameId, childId, vals) => {
    const b = new CdrBuilder()
    b.header(1700, ns, frameId)
    b.str(childId)
    vals.forEach((v) => b.f64(v))
    return b.done()
}
const cdrCloud = (ns) => {
    const b = new CdrBuilder()
    b.header(1700, ns, "laser")
    ;[1, 1, 3].forEach((v) => b.u32(v))
    ;["x", "y", "z"].forEach((n, i) => (b.str(n), b.u32(i * 4), b.u8(7), b.u32(1)))
    b.u8(0)
    ;[12, 12, 12].forEach((v) => b.u32(v))
    ;[1, 2, 3].forEach((v) => b.f32(v))
    b.u8(1)
    return b.done()
}

async function runCase(dir, name, messages, extraArgs, inspect) {
    const mcapPath = `${dir}/${name}.mcap`, dbPath = `${dir}/${name}.db`
    const chunks = []
    let pos = 0n
    const writer = new McapWriter({
        writable: {
            position: () => pos,
            write: (b) => (chunks.push(b.slice()), pos += BigInt(b.byteLength), Promise.resolve()),
        },
    })
    await writer.start({ profile: "ros2", library: "test" })
    const schemas = new Map(), channels = new Map()
    let seq = 1
    for (const [topic, schema, logNs, data] of messages) {
        if (!schemas.has(schema)) {
            schemas.set(
                schema,
                await writer.registerSchema({
                    name: schema,
                    encoding: "ros2msg",
                    data: new Uint8Array([10]),
                }),
            )
        }
        if (!channels.has(topic)) {
            channels.set(
                topic,
                await writer.registerChannel({
                    topic,
                    messageEncoding: "cdr",
                    schemaId: schemas.get(schema),
                    metadata: new Map(),
                }),
            )
        }
        await writer.addMessage({
            channelId: channels.get(topic),
            sequence: seq++,
            logTime: logNs,
            publishTime: logNs,
            data,
        })
    }
    await writer.end()
    const file = await Deno.open(mcapPath, { write: true, create: true, truncate: true })
    for (const chunk of chunks) await file.write(chunk)
    file.close()

    const script = new URL("./mcap_to_db.js", import.meta.url).pathname
    const flags =
        "run --no-config --allow-read --allow-write --allow-env --allow-ffi --unstable-ffi --cached-only"
    const res = await new Deno.Command(Deno.execPath(), {
        args: [...flags.split(" "), script, mcapPath, dbPath, ...extraArgs],
    }).output()
    check(res.code, 0)
    const db = new Database(dbPath, { readonly: true })
    try {
        inspect(db, new TextDecoder().decode(res.stdout))
    } finally {
        db.close()
    }
}

Deno.test("mcap_to_db converts PoseStamped and Odometry and gates --trim-to-odom on genuine odometry", async () => {
    const dir = await Deno.makeTempDir({ prefix: "mcap_to_db_pose_" })
    try {
        const goalPose = [3.5, -0.75, 0.25, 0.0, 0.0, 0.6, 0.8]
        const odomPose = [-1.25, 2.5, 0.5, 0.6, 0.0, 0.0, 0.8]
        const extra = Array.from({ length: 78 }, (_, i) => i * 0.25)
        const cols = ["pose_x", "pose_y", "pose_z", "pose_qx", "pose_qy", "pose_qz", "pose_qw"]
        const POSE = "geometry_msgs/msg/PoseStamped",
            ODOM = "nav_msgs/msg/Odometry",
            CLOUD = "sensor_msgs/msg/PointCloud2"
        const logAt = (ns) => 1709_000_000_000n + BigInt(ns)
        const tsOf = (db, s) =>
            db.prepare(`SELECT ts FROM "${s}" ORDER BY id`).all().map((r) => r.ts)

        // 1. Default conversion preserves /goal, early + late /lidar, PoseStamped /odom, and ROS /wheel_odom
        await runCase(
            dir,
            "full",
            [
                ["/goal", POSE, logAt(0), cdrPose(0, "map", goalPose)],
                ["/lidar", CLOUD, logAt(125_000_000), cdrCloud(125_000_000)],
                ["/odom", POSE, logAt(250_000_000), cdrPose(250_000_500, "world", odomPose)],
                [
                    "/wheel_odom",
                    ODOM,
                    logAt(250_001_000),
                    cdrOdom(250_000_500, "world", "base_link", [...odomPose, ...extra]),
                ],
                ["/lidar", CLOUD, logAt(375_000_000), cdrCloud(375_000_000)],
            ],
            [],
            (db) => {
                const streams = db.prepare("SELECT name, config FROM _streams ORDER BY name").all()
                check(
                    Object.fromEntries(
                        streams.map((r) => [r.name, JSON.parse(r.config).payload_module]),
                    ),
                    {
                        goal: "dimos.msgs.geometry_msgs.PoseStamped.PoseStamped",
                        lidar: "dimos.msgs.sensor_msgs.PointCloud2.PointCloud2",
                        odom: "dimos.msgs.geometry_msgs.PoseStamped.PoseStamped",
                        wheel_odom: "dimos.msgs.nav_msgs.Odometry.Odometry",
                    },
                )
                check(tsOf(db, "lidar"), [1700.125, 1700.375])
                const odomTs = 1700 + 250_000_500 / 1e9
                for (
                    const [name, Type, ts, frame, ns, pose, getPose] of [
                        ["goal", PoseStamped, 1700, "map", 0, goalPose, (m) => m.pose],
                        [
                            "odom",
                            PoseStamped,
                            odomTs,
                            "world",
                            250_000_500,
                            odomPose,
                            (m) => m.pose,
                        ],
                        [
                            "wheel_odom",
                            Odometry,
                            odomTs,
                            "world",
                            250_000_500,
                            odomPose,
                            (m) => m.pose.pose,
                        ],
                    ]
                ) {
                    const row = db.prepare(`SELECT id, ts, ${cols.join(", ")} FROM "${name}"`).get()
                    check([row.ts, ...cols.map((k) => row[k])], [ts, ...pose])
                    const rt = db.prepare(
                        `SELECT x_min, x_max, y_min, y_max, z_min, z_max FROM "${name}_rtree" WHERE id = ?`,
                    ).get(row.id)
                    check([rt.x_min, rt.x_max, rt.y_min, rt.y_max, rt.z_min, rt.z_max], [
                        pose[0],
                        pose[0],
                        pose[1],
                        pose[1],
                        pose[2],
                        pose[2],
                    ])
                    const msg = Type.decode(
                        new Uint8Array(
                            db.prepare(`SELECT data FROM "${name}_blob" WHERE id = ?`).get(row.id)
                                .data,
                        ),
                    )
                    check([msg.header.stamp.sec, msg.header.stamp.nsec, msg.header.frame_id], [
                        1700,
                        ns,
                        frame,
                    ])
                    const p = getPose(msg)
                    check([
                        ...["x", "y", "z"].map((k) => p.position[k]),
                        ...["x", "y", "z", "w"].map((k) => p.orientation[k]),
                    ], pose)
                    if (name === "wheel_odom") {
                        const tw = [
                            ...["x", "y", "z"].map((k) => msg.twist.twist.linear[k]),
                            ...["x", "y", "z"].map((k) => msg.twist.twist.angular[k]),
                        ]
                        check([
                            msg.child_frame_id,
                            ...msg.pose.covariance,
                            ...tw,
                            ...msg.twist.covariance,
                        ], ["base_link", ...extra])
                    }
                }
            },
        )

        // 2. --trim-to-odom: /goal at +0 ms before ROS Odometry /odom at +250 ms drops +125 ms scan
        await runCase(
            dir,
            "ros_trim",
            [
                ["/goal", POSE, logAt(0), cdrPose(0, "world", goalPose)],
                ["/lidar", CLOUD, logAt(125_000_000), cdrCloud(125_000_000)],
                [
                    "/odom",
                    ODOM,
                    logAt(250_000_000),
                    cdrOdom(250_000_000, "world", "base_link", [...odomPose, ...extra]),
                ],
                ["/lidar", CLOUD, logAt(375_000_000), cdrCloud(375_000_000)],
            ],
            ["--trim-to-odom"],
            (db) => {
                check([tsOf(db, "goal"), tsOf(db, "odom"), tsOf(db, "lidar")], [[1700], [1700.25], [
                    1700.375,
                ]])
            },
        )

        // 3. --trim-to-odom: Controller PoseStamped /odom (and mapped go2_odom) starts trim window while /goal does not
        await runCase(
            dir,
            "ctrl_trim",
            [
                ["/goal", POSE, logAt(0), cdrPose(0, "world", goalPose)],
                ["/lidar", CLOUD, logAt(125_000_000), cdrCloud(125_000_000)],
                ["/odom", POSE, logAt(250_000_000), cdrPose(250_000_000, "world", odomPose)],
                ["/lidar", CLOUD, logAt(375_000_000), cdrCloud(375_000_000)],
            ],
            ["--trim-to-odom"],
            (db) => {
                check([tsOf(db, "goal"), tsOf(db, "odom"), tsOf(db, "lidar")], [[1700], [1700.25], [
                    1700.375,
                ]])
            },
        )
        await runCase(dir, "map_trim", [
            ["/nav/target", POSE, logAt(0), cdrPose(0, "world", goalPose)],
            ["/lidar", CLOUD, logAt(125_000_000), cdrCloud(125_000_000)],
            ["/robot/pose", POSE, logAt(250_000_000), cdrPose(250_000_000, "world", odomPose)],
            ["/lidar", CLOUD, logAt(375_000_000), cdrCloud(375_000_000)],
        ], [
            "--trim-to-odom",
            "--map",
            "/nav/target=goal",
            "--map",
            "/lidar=lidar",
            "--map",
            "/robot/pose=go2_odom",
        ], (db) => {
            check([tsOf(db, "goal"), tsOf(db, "go2_odom"), tsOf(db, "lidar")], [[1700], [1700.25], [
                1700.375,
            ]])
        })

        // 4. Goal-only & no-odom inputs: pure /goal converts cleanly, and --trim-to-odom without odometry never trims
        await runCase(
            dir,
            "goal_only",
            [["/goal", POSE, logAt(0), cdrPose(0, "world", goalPose)]],
            [],
            (db) => {
                check(tsOf(db, "goal"), [1700])
            },
        )
        await runCase(
            dir,
            "no_odom_trim",
            [
                ["/goal", POSE, logAt(0), cdrPose(0, "world", goalPose)],
                ["/lidar", CLOUD, logAt(125_000_000), cdrCloud(125_000_000)],
            ],
            ["--trim-to-odom"],
            (db, stdout) => {
                check(stdout.includes("trimmed "), false)
                check([tsOf(db, "goal"), tsOf(db, "lidar")], [[1700], [1700.125]])
            },
        )
    } finally {
        await Deno.remove(dir, { recursive: true })
    }
})
