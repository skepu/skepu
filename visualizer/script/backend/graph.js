// graph.js — Directed graph: construction, analysis, serialization.
// Browser/Worker compatible ES module.  Ported from backend/graph.py.
'use strict';

import {
    Node, ComputationNode, CallNode, ExternalNode, RegionNode, FusedNode,
    AllocationNode, DeallocationNode, SnapshotNode, UpdateNode, ScalarNode, TransferNode, CommunicationNode, CompileNode, ForwardNode, SyncNode,
} from './node.js';
import { ElwiseEdge, ProxyEdge, SetupEdge, VirtualAliasEdge } from './edge.js';

// ── Backend → memory-space map ────────────────────────────────────────────────

const BACKEND_TO_MEMSPACE = {
    'CPU':    'CPU',
    'OpenMP': 'CPU',
    'OpenCL': 'GPU (OpenCL)',
    'CUDA':   'GPU (CUDA)',
    // Metal uses host memory: one memory space, no transfers
    'Metal':  'CPU',
};

const ALL_MEMSPACES = [...new Set(Object.values(BACKEND_TO_MEMSPACE))];

// The gathered copy of a container of an MPI program (the host reads it, and a random access argument of a skeleton) is a memory space of
// its own, next to the tiles that the processes have (the memory spaces of their backends). It is not in ALL_MEMSPACES: a write of a
// container makes the copy out of date, as it does in the program.
const REPLICA = 'MPI replica';

function makeMemSpaceDict() {
    const d = { ANY: null, [REPLICA]: null };
    for (const ms of ALL_MEMSPACES) d[ms] = null;
    return d;
}

// ── GraphSettings ─────────────────────────────────────────────────────────────

export class GraphSettings {
    constructor() {
        this.updates       = true;
        this.transfers     = true;
        this.compiles      = true;   // the builds of OpenCL kernels (kernel_compile events), and their setup edges to the calls
        this.copyTimes     = false;  // a transfer lasts as long as its copy, not the call of the host
        this.syncs         = false;  // where the host waited for a device (synchronization events) as nodes
        this.forwards      = false;  // the forwarding of random streams (prng_forward events) as nodes between a stream and the calls that draw from it
        this.communications = true;   // the collective operations of an MPI program
        this.internalData  = false;  // nodes for the temporaries of SkePU, as for other containers
        this.antideps      = true;
        this.allocations   = true;
        this.deallocations = true;
        this.snapshots     = false;  // the snapshots of containers (snapshot events) as nodes: the snapshot is always part of the node that made the data
        this.regions       = true;
        this.scalars       = true;
        this.synthesizeRootRegion = true;
        this.mode          = 'dependence-dag';   // or 'program-tree'; without one toCytoscape() emits no edges
    }
}

// ── DirectedGraph ─────────────────────────────────────────────────────────────

export class DirectedGraph {

    constructor() {
        this._nodes = [];
        this._dependenceEdges = [];
        this._treeEdges = [];

        this._labelByID      = {};
        this.scalarValues    = new Map();   // object id of a scalar -> its value (a number, or 'nan', 'inf', '-inf')
        this._nodeLabelIndex = {};
        this._nodeIdIndex    = {};
        this._edgeIdIndex    = {};

        // Keyed by object_id; auto-vivified to makeMemSpaceDict() on first access.
        this._forwardedStreams   = new Set();     // the ids of the streams that forward nodes write: a call only reads them
        this._allocationNodes    = new Map();     // object id -> the allocation node that is in the graph (a node that a call draws random numbers from is a stream)
        this._latestProducerOfID = {};
        this._latestConsumerOfID = {};

        // Version counter per object_id (defaultdict(int) equivalent).
        this.update_versions = {};

        // Virtual container registry.
        this._virtual_containers    = {};
        this._virtual_id_for_object = {};

        // Decorative edges never affect layout or DAG analysis.
        this._decorative_edges = [];

        this._noteEdges = [];   // they take part in the layout, in every mode

        // comesBefore memo: Map<Node, Map<Node, boolean>> using object identity.
        this.comesBeforeCache = new Map();

        // Set by computeEquivalenceClasses():
        //   regions mode  → Map<RegionNode, Array<Array<Node>>>
        //   flat mode     → Array<Array<Node>>
        this.equivalenceClasses = null;

        this.settings    = new GraphSettings();
        this._trace_index = 0;

        this._rootRegionNode = null;

        // Per graph, so that the identifiers of two graphs do not depend on each other.
        this._regionCounter = 0;      // persistentRegionId of the regions: region_1, region_2, ...
        this._keyCounts     = new Map();   // trace index -> number of nodes made for that event
        this._rootPhase     = false;  // true while the synthesized root region is made
    }

    // ── Auto-vivification helpers ─────────────────────────────────────────────

    _producerEntry(id) {
        if (!this._latestProducerOfID[id]) this._latestProducerOfID[id] = makeMemSpaceDict();
        return this._latestProducerOfID[id];
    }

    _consumerEntry(id) {
        if (!this._latestConsumerOfID[id]) this._latestConsumerOfID[id] = makeMemSpaceDict();
        return this._latestConsumerOfID[id];
    }

    // ── Node / edge registry ──────────────────────────────────────────────────

    addNode(node) {
        this._nodes.push(node);
        this._nodeIdIndex[node.id]       = node;
        this._nodeLabelIndex[node.label] = node;
    }

    /** Undo addNode — called by conditional constructors (AllocationNode etc.)
     *  when a node should be silently skipped rather than registered. */
    _removeNode(node) {
        const idx = this._nodes.indexOf(node);
        if (idx !== -1) this._nodes.splice(idx, 1);
        delete this._nodeIdIndex[node.id];
        if (this._nodeLabelIndex[node.label] === node)
            delete this._nodeLabelIndex[node.label];
        // Also detach from parent region if it was nested during super().
        if (node.region) {
            const i = node.region.nestedNodes ? node.region.nestedNodes.indexOf(node) : -1;
            if (i !== -1) node.region.nestedNodes.splice(i, 1);
        }
    }

    addDependenceEdge(edge) {
        const src = this._nodeIdIndex[edge.source.id];
        const tgt = this._nodeIdIndex[edge.target.id];
        src.addOutgoingEdge(edge);
        tgt.addIncomingEdge(edge);
        this._dependenceEdges.push(edge);
        this._edgeIdIndex[edge.id] = edge;
    }

    addTreeEdge(edge) {
        this._treeEdges.push(edge);
    }

    addDecorativeEdge(edge) {
        this._decorative_edges.push(edge);
    }

    // ── Notes ───────────────────────────────────────────────────────────

    addNoteEdge(edge)  { this._noteEdges.push(edge); }
    getNoteNode(id)    { return this._nodes.find(n => n.noteId === id) ?? null; }

    removeNoteNode(node) {
        this._removeNode(node);
        this._noteEdges = this._noteEdges.filter(e => e.target !== node);
    }

    /** The elements of a note that is added to a graph that is already shown, as toCytoscape() gives them. */
    noteElements(node) {
        const data = node.toCytoscape();
        if (this.settings.mode === 'program-tree') data.parent = undefined;
        const edge = this._noteEdges.find(e => e.target === node);
        return { node: { data }, edge: edge ? { data: edge.toCytoscape() } : null };
    }

    getNodeById(id)          { return this._nodeIdIndex[id]; }
    getEdgeById(id)          { return this._edgeIdIndex[id]; }
    getNodeByLabel(label)    { return this._nodeLabelIndex[label]; }

    setLabelForID(label, id) { this._labelByID[id] = label; }
    labelForID(id)           { return this._labelByID[id] ?? ''; }
    depthByLabel(label)      { return this._nodeLabelIndex[label]?.depth ?? 0; }

    newVersionNumberForID(id) {
        if (!this.update_versions[id]) this.update_versions[id] = 0;
        return ++this.update_versions[id];
    }

    setCurrentTraceIndex(index) { this._trace_index = index; }
    currentTraceIndex()         { return this._trace_index; }

    nextRegionNumber()          { return ++this._regionCounter; }

    /**
     * A key for the node that is made now, which is the same whenever the graph is made again
     * from the same events with the same settings (the ids of nodes are random): 'e<n>' for the
     * first node of event n, 'e<n>.<k>' for the k-th further one (a call makes nodes for its
     * outputs too), 'root' for the synthesized root region.
     */
    newNodeKey() {
        if (this._rootPhase) return 'root';
        const t = this._trace_index;
        const k = this._keyCounts.get(t) ?? 0;
        this._keyCounts.set(t, k + 1);
        return k === 0 ? 'e' + t : `e${t}.${k}`;
    }
    
    getAllNodes()          { return this._nodes; }
    getRootNodes()         { return this._nodes.filter(n => n.getIncomingEdges().length === 0); }
    getLeafNodes()         { return this._nodes.filter(n => n.getOutgoingEdges().length === 0); }
    getGlobalRegionNodes() { return this._nodes.filter(n => !n.region); }
    getGlobalFreeNodes()   { return this._nodes.filter(n => !n.region && !(n instanceof RegionNode)); }
    getAllRegions()        { return this._nodes.filter(n => n instanceof RegionNode); }
    setRootRegion(node)    { this._rootRegionNode = node; }
    getRootRegion()        { return this._rootRegionNode; }

    // ── Memory-space tracking ─────────────────────────────────────────────────

    writeToID(id, node, backend) {
        this.readFromID(id, node, backend);
        const e = this._producerEntry(id);
        e['ANY'] = node;
        e[REPLICA] = null;   // the gathered copy of an MPI program is out of date
        if (backend === 'ALL') {
            for (const ms of ALL_MEMSPACES) e[ms] = node;
        } else {
            const ms = BACKEND_TO_MEMSPACE[backend];
            if (ms !== undefined) e[ms] = node;
        }
    }

    readFromID(id, node, backend) {
        const e = this._consumerEntry(id);
        e['ANY'] = node;
        if (backend === 'ALL') {
            for (const ms of ALL_MEMSPACES) e[ms] = node;
        } else {
            const ms = BACKEND_TO_MEMSPACE[backend];
            if (ms !== undefined) e[ms] = node;
        }
    }

    /** The node made the gathered copy of the container (a gather, a broadcast): what reads the copy depends on it, what reads the tiles does not. */
    writeReplica(id, node) {
        this._producerEntry(id)[REPLICA] = node;
    }

    /** The node that made the gathered copy of the container, if there is a valid one. */
    replicaProducerForID(id) {
        const e = this._latestProducerOfID[id];
        return e ? e[REPLICA] : null;
    }

    transferIDMemspace(objectId, sourceBackend, targetBackend) {
        const e   = this._producerEntry(objectId);
        const src = BACKEND_TO_MEMSPACE[sourceBackend];
        const tgt = BACKEND_TO_MEMSPACE[targetBackend];
        e[tgt] = e[src] ?? null;
    }

    producerForID(id, backend = 'ANY') {
        const e = this._latestProducerOfID[id];
        if (!e) return null;
        const ms = (backend !== 'ANY') ? (BACKEND_TO_MEMSPACE[backend] ?? 'ANY') : 'ANY';
        return e[ms] ?? null;
    }

    accessorForID(id, backend = 'ANY') {
        const e = this._latestConsumerOfID[id];
        if (!e) return null;
        const ms = (backend !== 'ANY') ? (BACKEND_TO_MEMSPACE[backend] ?? 'ANY') : 'ANY';
        return e[ms] ?? null;
    }

    // ── Snapshot & virtual containers ─────────────────────────────────────────

    attachSnapshot(objectId, dataFile, totalOrder = null) {
        const e    = this._latestProducerOfID[objectId];
        let node   = e ? e['ANY'] : null;
        // A transfer does not change the data. On a device the snapshot reads the container, so the transfer to the host comes just
        // before it, and is the latest producer: the snapshot is of what the transfer moved, which a node before it made.
        while (node instanceof TransferNode || node instanceof SyncNode) node = node._incoming[0]?.source ?? null;
        if (node instanceof UpdateNode) {
            node.hasSnapshot = true;
            node.snapshotDataFiles.push([totalOrder, dataFile]);
        }
    }

    registerVirtualContainer(virtualId, label, objectIds) {
        this._virtual_containers[virtualId] = { label, object_ids: objectIds };
        for (const oid of objectIds) this._virtual_id_for_object[oid] = virtualId;
    }

    createVirtualAliasEdges(createEdges = true) {
        for (const [virtualId, info] of Object.entries(this._virtual_containers)) {
            const { label, object_ids } = info;
            const objIdSet = new Set(object_ids);
            const members = this._nodes
                .filter(n => n instanceof UpdateNode && objIdSet.has(n.objectId))
                .sort((a, b) => a.totalOrder - b.totalOrder);
            if (members.length < 2) continue;
            for (const n of members) n.virtualId = virtualId;
            if (createEdges) {
                for (let i = 0; i < members.length - 1; i++)
                    new VirtualAliasEdge(this, members[i], members[i + 1], label);
            }
        }
    }

    /**
     * The tree of the program tree mode. The root is the region around the program; inner nodes are regions. The events of a region form chains that
     * start at the region, in trace order; a nested region ends the current chain, so later events start a new chain from the region. Visiting depth
     * first, children in order, replays the trace. Parents are in treeParents.
     * A fusion group is not a region here: a fusion node is an event of the region of its calls.
     */
    buildProgramTree() {
        const root = this.getRootRegion();
        const container = n => {
            let r = n.region;
            while (r && !(r instanceof RegionNode)) r = r.region;
            return r ?? root;
        };
        const position = new Map(this._nodes.map((n, i) => [n, i]));   // a fusion node is made after its calls; it goes where the first of them is
        const ordered = [...this._nodes].sort((a, b) => a.totalOrder - b.totalOrder || position.get(a) - position.get(b));
        const tail = new Map();   // region -> last node of its current chain (the region itself at the start)
        for (const n of this._nodes) n.treeParents = [];
        for (const n of ordered) {
            if (n === root) continue;
            const region = container(n);
            if (n instanceof RegionNode) {
                if (region) {
                    n.treeParents.push(region);
                    tail.delete(region);   // the next event of the region starts a new chain from the region
                }
                continue;
            }
            const before = tail.has(region) ? tail.get(region) : region;
            if (before) n.treeParents.push(before);
            tail.set(region, n);
        }
    }

    pruneEmptyRegions() {
        let changed = true;
        while (changed) {
            changed = false;
            const toRemove = new Set(
                this._nodes.filter(n => n instanceof RegionNode && n.nestedNodes.length === 0)
            );
            if (toRemove.size === 0) break;
            changed = true;
            this._nodes = this._nodes.filter(n => !toRemove.has(n));
            for (const node of toRemove) {
                delete this._nodeIdIndex[node.id];
                if (this._nodeLabelIndex[node.label] === node)
                    delete this._nodeLabelIndex[node.label];
                if (node.region?.nestedNodes) {
                    const i = node.region.nestedNodes.indexOf(node);
                    if (i !== -1) node.region.nestedNodes.splice(i, 1);
                }
            }
        }
    }

    // ── Graph analysis ────────────────────────────────────────────────────────

    nodePrecedes(n1, n2) {
        for (const e of n2.getIncomingEdges())
            if (e.source === n1) return true;
        return false;
    }

    comesBefore(n1, n2) {
        const inner = this.comesBeforeCache.get(n1);
        if (inner?.has(n2)) return inner.get(n2);

        let result;
        if (n1 === n2) {
            result = false;
        } else if (this.nodePrecedes(n1, n2)) {
            result = true;
        } else if (this.nodePrecedes(n2, n1)) {
            result = false;
        } else {
            result = false;
            for (const edge of n2.getIncomingEdges()) {
                if (this.comesBefore(n1, edge.source)) { result = true; break; }
            }
        }

        if (!this.comesBeforeCache.has(n1)) this.comesBeforeCache.set(n1, new Map());
        this.comesBeforeCache.get(n1).set(n2, result);
        return result;
    }

    computeEquivalenceClasses() {
        const eqClassesHelper = (nodes) => {
            const classes = [];
            for (const node of nodes) {
                let placed = false;
                for (const cls of classes) {
                    let compatible = true;
                    for (const other of cls) {
                        if (this.comesBefore(node, other) || this.comesBefore(other, node)) {
                            compatible = false; break;
                        }
                    }
                    if (compatible) { cls.push(node); placed = true; break; }
                }
                if (!placed) classes.push([node]);
            }
            return classes;
        };

        if (!this.settings.regions) {
            this.equivalenceClasses = eqClassesHelper(this.getGlobalFreeNodes());
        } else {
            this.equivalenceClasses = new Map();
            for (const region of this.getAllRegions())
                this.equivalenceClasses.set(region, eqClassesHelper(region.getDirectChildren()));
        }
    }

    /**
     * The key path of a node names it among the nodes of the program: the regions around it, its type and its label
     * (and for an external access its line). Nodes with the same key path are the iterations of one operation when
     * iterations are aggregated. With byLocation the file and line of a node are part of it too, so that the same
     * name called from different places stays apart.
     */
    computeKeyPaths(byLocation = false) {
        const helper = (node, keypath) => {
            const where = (byLocation && 'file' in node) ? '@' + node.file + ':' + node.line : '';
            node.keypath = keypath + '->' + node.type + '_' + node.label + '_' +  node.keypathDiscriminator + where;
            if (node instanceof RegionNode) {
                for (const nested of node.nestedNodes)
                    helper(nested, node.keypath);
            }
        };
        for (const node of this.getGlobalRegionNodes()) helper(node, '[global]');
    }

    computeDepths() {
        for (const node of this._nodes) node.depth = 0;
        const inDeg = new Map(this._nodes.map(n => [n, n.getIncomingEdges().length]));
        const queue = this._nodes.filter(n => inDeg.get(n) === 0);
        for (let i = 0; i < queue.length; i++) {
            const node = queue[i];
            for (const child of node.getChildNodes()) {
                child.depth = Math.max(child.depth, node.depth + 1);
                inDeg.set(child, inDeg.get(child) - 1);
                if (inDeg.get(child) === 0) queue.push(child);
            }
        }
    }

    findCriticalPath() {
        let deepest = null;
        for (const node of this._nodes) {
            if (node.type === 'region') continue;
            if (!deepest || node.depth > deepest.depth) deepest = node;
        }
        let cur = deepest;
        while (cur) {
            cur.isCriticalPath = true;
            let maxDepth = -1, maxEdge = null, next = null;
            for (const edge of cur.getIncomingEdges()) {
                const p = edge.source;
                if (p.depth > maxDepth) { maxDepth = p.depth; maxEdge = edge; next = p; }
            }
            if (maxEdge) { maxEdge.isCriticalPath = true; cur = next; }
            else break;
        }
    }

    // Superseded by fusion.js (the views call applyFusion() in pipeline.js): this heuristic ignores
    // write-after-read hazards, element counts, backends, PRNG streams and the fusable patterns, and
    // its parallel part is never run. Kept with its tests until it is removed; see mcp/FUSION.md.
    findFusions() {
        this.findParallelFusions();
        return this.findSerialFusions();
    }

    findParallelFusions() {
        const findInClass = (eqClass, region) => {
            let fused = null, root = null;
            for (const node of eqClass) {
                if (!(node instanceof CallNode) || node.pattern !== 'Map') continue;
                if (!root) { root = node; continue; }
                if (!fused) {
                    fused = new FusedNode(this, 'Parallel Fusion', node.totalOrder, region);
                    fused.fusionPattern = 'Map';
                    if (root.region?.nestedNodes) {
                        const i = root.region.nestedNodes.indexOf(root);
                        if (i !== -1) root.region.nestedNodes.splice(i, 1);
                    }
                    root.fused = fused; root.region = fused;
                    fused.elementSizes.push(root.elements);
                }
                if (node.region?.nestedNodes) {
                    const i = node.region.nestedNodes.indexOf(node);
                    if (i !== -1) node.region.nestedNodes.splice(i, 1);
                }
                node.fused = fused; node.region = fused;
                fused.elementSizes.push(node.elements);
            }
        };

        if (this.settings.regions && this.equivalenceClasses instanceof Map) {
            for (const [region, classes] of this.equivalenceClasses)
                for (const cls of classes) findInClass(cls, region);
        } else if (Array.isArray(this.equivalenceClasses)) {
            for (const cls of this.equivalenceClasses) findInClass(cls, null);
        }
        return [];
    }

    findSerialFusions() {
        const seen    = new Set();
        const fusions = [];

        const helper = (node, fused) => {
            let candidate;

            if (!(node instanceof CallNode)) {
                candidate = (node instanceof UpdateNode) ? node.fused !== null : false;
            } else {
                candidate = !(fused !== null && node.pattern !== 'Map');
            }

            if (candidate) {
                for (const edge of node.getIncomingEdges()) {
                    if (!(edge instanceof ElwiseEdge)) continue;
                    const parent = edge.source;
                    if (!(parent instanceof CallNode) && !(parent instanceof UpdateNode)) continue;

                    // Fan-out check
                    if (parent instanceof UpdateNode) {
                        if (parent.getOutgoingEdges().length > 1) continue;
                    } else {
                        const sameLabel = parent.getOutgoingEdges().filter(
                            e => e instanceof ElwiseEdge && e.label === edge.label
                        ).length;
                        if (sameLabel > 1) continue;
                    }

                    if (!(parent instanceof UpdateNode)) continue;

                    const incoming = parent.getIncomingEdges();
                    if (!incoming.length) continue;
                    const upstream = incoming[0].source;

                    const pairKey = node.id + '|' + upstream.id;
                    if (!seen.has(pairKey)) {
                        seen.add(pairKey);
                        fusions.push([node.id, upstream.id]);
                    }

                    fused = node.fused || fused || parent.fused;
                    if (!fused) {
                        fused = new FusedNode(this, 'Serial Fusion', node.totalOrder, node.region);
                        fused.fusionPattern = node.pattern;
                    }

                    node.fused   = fused;
                    parent.fused = fused;

                    if (node.region instanceof RegionNode) {
                        const i = node.region.nestedNodes.indexOf(node);
                        if (i !== -1) node.region.nestedNodes.splice(i, 1);
                    }
                    node.region = fused;

                    if (parent.region instanceof RegionNode) {
                        const i = parent.region.nestedNodes.indexOf(parent);
                        if (i !== -1) parent.region.nestedNodes.splice(i, 1);
                    }
                    parent.region = fused;

                    helper(upstream, fused);
                }
            } else {
                for (const edge of node.getIncomingEdges()) {
                    if (!(edge instanceof ElwiseEdge)) continue;
                    if (!edge.source.fused) helper(edge.source, null);
                }
            }
        };

        for (const node of this.getLeafNodes()) helper(node, null);

        // Second pass: reduction sinks unreachable from leaves via ElwiseEdges.
        for (const node of this.getAllNodes()) {
            if (node instanceof CallNode && !node.fused) {
                if (!node.getOutgoingEdges().some(e => e instanceof ElwiseEdge))
                    helper(node, null);
            }
        }

        return fusions;
    }

    coalesceIterations(byLocation = false) {
        this.computeKeyPaths(byLocation);

        // Group nodes by keypath.
        const groups = new Map();
        for (const node of this._nodes) {
            if (!groups.has(node.keypath)) groups.set(node.keypath, []);
            groups.get(node.keypath).push(node);
        }

        const canonical = new Map();
        for (const [kp, grp] of groups) canonical.set(kp, grp[0]);

        const canonicalByID = new Map();

        const restIds = new Set();
        for (const [kp, nodes] of groups) {
            const can = canonical.get(kp);
            for (let i = 1; i < nodes.length; i++) {
                const node = nodes[i];
                restIds.add(node.id);
                canonicalByID.set(node.id, can);
                can.iterationCount += 1;
                can.totalOrders.push(node.totalOrder);
                can.traceIndices.push(node.traceIndex);
                // Where each iteration ran in the source (index as totalOrders): the nodes of one key path
                // can come from different lines, e.g. a skeleton instance called from several places.
                if ('file' in node) {
                    can.locations ??= [{ file: can.file, line: can.line }];
                    can.locations.push({ file: node.file, line: node.line });
                }
                if (node.durations) can.durations.push(...node.durations);
                if (node.counterSets) can.counterSets.push(...node.counterSets);
                if (node.forwardCounts) can.forwardCounts.push(...node.forwardCounts);
                if (node.intervals) can.intervals.push(...node.intervals);
                if (node.copies) can.copies.push(...node.copies);
                if (node.moved) can.moved.push(...node.moved);
                if (node.hostDurations) (can.hostDurations ??= []).push(...node.hostDurations);
                if (node.timestamps) can.timestamps.push(...node.timestamps);
                if (node.rankDatas) can.rankDatas.push(...node.rankDatas);
                if (node.rankSummaries) can.rankSummaries.push(...node.rankSummaries);
                if (node.snapshotDataFiles) can.snapshotDataFiles.push(...node.snapshotDataFiles);
                if (node.scalarValues) can.scalarValues.push(...node.scalarValues);
                if (node instanceof RegionNode) {
                    can.regionIntervals.push(...node.regionIntervals);
                    can.memberRegionIds.push(...node.memberRegionIds);
                    if (node.regionStart != null) {
                        if (can.regionStart == null) {
                            can.regionStart = node.regionStart;
                            can.regionEnd   = node.regionEnd;
                        } else {
                            can.regionStart = Math.min(can.regionStart, node.regionStart);
                            can.regionEnd   = Math.max(can.regionEnd,   node.regionEnd);
                        }
                    }
                }
                for (const edge of node.getIncomingEdges())
                    edge.target = canonical.get(edge.target.keypath);
                for (const edge of node.getOutgoingEdges())
                    edge.source = canonical.get(edge.source.keypath);
            }
        }

        this._nodes = this._nodes.filter(n => !restIds.has(n.id));

        // Fix stale region/fused pointers.
        const survivingIds = new Set(this._nodes.map(n => n.id));
        for (const node of this._nodes) {
            if (node.region && !survivingIds.has(node.region.id))
                node.region = canonical.get(node.region.keypath) ?? node.region;
            if (node.fused && !survivingIds.has(node.fused.id))
                node.fused = canonical.get(node.fused.keypath) ?? node.fused;
        }

        // Deduplicate edges with identical (source, target).
        const seen = new Map();
        const deduped = [];
        for (const edge of this._dependenceEdges) {
            const key = edge.source.id + '|' + edge.target.id;
            if (!seen.has(key)) { seen.set(key, edge); deduped.push(edge); }
            else seen.get(key).iterationCount += 1;
        }
        this._dependenceEdges = deduped;
    }

    toSubscript(val) {
      return ('' + val).replace(/[0-9]/g, d => '₀₁₂₃₄₅₆₇₈₉'[d]);
    }

    // The instances of a region (the iterations of a loop have the same label) are numbered; a region that
    // has only one instance has no number.
    numberRegionLabels() {
        const total = {}, counts = {};
        for (const node of this._nodes)
            if (node instanceof RegionNode) total[node.keypath] = (total[node.keypath] ?? 0) + 1;
        for (const node of this._nodes) {
            if (!(node instanceof RegionNode)) continue;
            counts[node.keypath] = (counts[node.keypath] ?? 0) + 1;
            if (total[node.keypath] > 1)
                node.label = node.label + this.toSubscript(counts[node.keypath]);
        }
    }

    // ── Factory ───────────────────────────────────────────────────────────────

    static fromEvents(events, settings = null) {
        const g = new DirectedGraph();
        if (settings !== null) g.settings = settings;

        // The values of the scalars (events before the call that outputs them): the later one is the value of the id
        for (const ev of events)
            if (ev.type === 'scalar_value') g.scalarValues.set(ev.object_id, ev.value);

        if (g.settings.synthesizeRootRegion) {
            g._rootPhase = true;
            g.setRootRegion(new RegionNode(g, { label: "[global]" }, 0));
            g._rootPhase = false;
        }

        // A collective that a call makes after its work (the results go back to their owners) is recorded before the call
        // (the call is recorded when it ends): it is made after the call node, which it then reads the output of.
        const after = new Map();    // seq of the call -> [[event, index]]
        const before = new Map();   // seq of the call -> [collective nodes made before its work]
        const makeCommunication = (ev, index, order) => {
            g.setCurrentTraceIndex(index);
            return g.settings.communications ? new CommunicationNode(g, ev, order) : null;
        };
        // The collectives of a call are part of it: what it needs from them (the container that it gets is gathered first, also when it only writes it)
        // and what it gives to them (a collective that combines its partial results has no container). The edges are those that the data of the
        // containers did not already make.
        const link = (from, to) => {
            if (from && to && !to.getIncomingEdges().some(e => e.source === from))
                new ProxyEdge(g, from.label, from, to);
        };
        const giveScalarsTo = (call, comm, ev) => {
            for (const e of [...call.getOutgoingEdges()]) {
                if (!(e.target instanceof ScalarNode) || e.source !== call) continue;
                call.getOutgoingEdges().splice(call.getOutgoingEdges().indexOf(e), 1);
                e.source = comm;
                comm.addOutgoingEdge(e);
                e.target.totalOrder = comm.totalOrder + 1;
                e.target.totalOrders = [e.target.totalOrder];
            }
            if (!g.settings.updates)
                for (const id of ev.outputs ?? []) g.writeToID(id, comm, 'ALL');
        };
        // The builds of the kernels of an instance (before its first call: they are made when the instance is) are what the call needs first
        const builds = new Map();   // id of the instance -> [build nodes that have no call yet]
        const setUp = (call, ev) => {
            for (const b of builds.get(ev.object_id) ?? []) new SetupEdge(g, b.label, b, call);
            builds.delete(ev.object_id);
        };
        const callMade = (node, ev, order) => {
            if (ev.seq == null) return;
            for (const c of before.get(ev.seq) ?? []) link(c, node);
            before.delete(ev.seq);
            (after.get(ev.seq) ?? []).forEach(([c, ci], k) => {
                const made = makeCommunication(c, ci, order + 2 + k);
                link(node, made);
                // The collective that combines the partial results of a call (it has no container) is where the scalar result comes from
                if (made && !(c.object_ids ?? []).length && node.hasScalarOutput?.()) giveScalarsTo(node, made, ev);
            });
            after.delete(ev.seq);
        };

        for (let i = 0; i < events.length; i++) {
            const ev = events[i];
            g.setCurrentTraceIndex(i);
            const order = (i + 1) * 100;
            const t = ev.type;
            if (t === 'communication') {
                if (ev.seq && ev.phase === 'after') {
                    if (!after.has(ev.seq)) after.set(ev.seq, []);
                    after.get(ev.seq).push([ev, i]);
                } else {
                    const made = makeCommunication(ev, i, order);
                    if (made && ev.seq && ev.phase === 'before') {
                        if (!before.has(ev.seq)) before.set(ev.seq, []);
                        before.get(ev.seq).push(made);
                    }
                }
            }
            // an skepu::external call is a call too, and gives its containers back to their owners after it
            else if (t === 'skeleton_call')     { const call = new CallNode(g, ev, order); setUp(call, ev); callMade(call, ev, order); }
            else if (t === 'external')          callMade(new ExternalNode(g, ev, order), ev, order);
            else if (t === 'allocation')        new AllocationNode(g, ev, order);
            else if (t === 'deallocation')      new DeallocationNode(g, ev, order);
            else if (t === 'element_access')    ScalarNode.fromEventData(g, ev, order, ev.region ?? null);
            // a copy of a container (copy constructor, assignment): host code that reads one container and writes another
            else if (t === 'copy')              new ExternalNode(g, { ...ev, type: 'external', label: `copy of ${g.labelForID(ev.source)}`,
                                                    elwise_inputs: [ev.source], proxy_inputs: [], scalar_inputs: [], outputs: [ev.object_id], file: '', line: 0 }, order);
            else if (t === 'transfer')          new TransferNode(g, ev, order);
            else if (t === 'prng_forward')      new ForwardNode(g, ev, order);
            else if (t === 'synchronization')   new SyncNode(g, ev, order);
            else if (t === 'kernel_compile') {
                const build = new CompileNode(g, ev, order);
                if (build.type === 'compile' && ev.object_id != null) {
                    if (!builds.has(ev.object_id)) builds.set(ev.object_id, []);
                    builds.get(ev.object_id).push(build);
                }
            }
            else if (t === 'region')            new RegionNode(g, ev, order);
            else if (t === 'snapshot')          { g.attachSnapshot(ev.object_id, ev.data_file, order); new SnapshotNode(g, ev, order); }
            else if (t === 'virtual_container') g.registerVirtualContainer(ev.virtual_id, ev.label, ev.object_ids);
        }
        // collectives of a call that is not in the trace
        for (const list of after.values())
            for (const [c, ci] of list) makeCommunication(c, ci, (ci + 1) * 100);

        return g;
    }

    // ── Serialization ─────────────────────────────────────────────────────────

    /**
     * What is collapsed: the regions that are not expanded (all are expanded with expandAll) and the
     * fusion nodes named in collapsedFusionPids (fusion nodes start expanded). A node is hidden if
     * any region or fusion node around it is collapsed.
     */
    _collapseState(expandedPids, expandAll, collapsedFusionPids) {
        const pidSet = new Set(expandedPids ?? []);
        const allPids = this._nodes.filter(n => n instanceof RegionNode).map(n => n.persistentRegionId);
        const allFusionPids = this._nodes.filter(n => n instanceof FusedNode && n.persistentFusionId).map(n => n.persistentFusionId);
        const collapsedPids = expandAll ? new Set() : new Set(allPids.filter(p => !pidSet.has(p)));
        const collapsedFusions = new Set(collapsedFusionPids ?? []);

        const collapsedNode = r =>
            (r instanceof RegionNode && r !== this._rootRegionNode && collapsedPids.has(r.persistentRegionId)) ||
            (r instanceof FusedNode && collapsedFusions.has(r.persistentFusionId));
        const ancestorCollapsed = node => {
            for (let r = node.region; r; r = r.region) if (collapsedNode(r)) return true;
            return false;
        };
        // The nesting of what can be collapsed: id -> id of the region or fusion node around it, or null.
        const idOf = n => n instanceof RegionNode ? n.persistentRegionId : (n instanceof FusedNode ? n.persistentFusionId : null);
        const parents = {};
        for (const n of this._nodes) {
            const id = idOf(n);
            if (!id) continue;
            let p = n.region;
            while (p && !idOf(p)) p = p.region;
            parents[id] = p ? idOf(p) : null;
        }
        return { allPids, allFusionPids, parents, collapsedNode, ancestorCollapsed };
    }

    toTimelineAndBadges(expandedPids = null, expandAll = false, collapsedFusionPids = null) {
        const { ancestorCollapsed } = this._collapseState(expandedPids, expandAll, collapsedFusionPids);
        const visibleIds = new Set(this._nodes.filter(n => !ancestorCollapsed(n)).map(n => n.id));

        const tl = [], sb = [];
        for (const node of this._nodes) {
            const hidden = !visibleIds.has(node.id);
            const t = node.toTimeline();
            // repeat: what the iterations of an operation share
            if (t !== null) { t.repeat = node.keypath; if (hidden) t.hidden = true; tl.push({ data: t }); }
            const b = node.toSourceBadge();
            if (b !== null) { if (hidden) b.hidden = true; sb.push({ data: b }); }
        }
        return [tl, sb];
    }

    /** Returns [nodes, edges, ids of the regions, ids of the fusion nodes, nesting of both] in the form of Cytoscape. */
    toCytoscape(expandedPids = null, expandAll = false, collapsedFusionPids = null) {
        const { allPids, allFusionPids, parents, collapsedNode, ancestorCollapsed } =
            this._collapseState(expandedPids, expandAll, collapsedFusionPids);

        const visibleIds = new Set(this._nodes.filter(n => !ancestorCollapsed(n)).map(n => n.id));

        const effectiveEndpoint = (node) => {
            if (visibleIds.has(node.id)) return [node.id, false];
            let r = node.region;
            while (r) {
                if (visibleIds.has(r.id)) return [r.id, true];
                r = r.region;
            }
            return [null, true];
        };

        const emitEdges = (edgeList, cyEdges, seenPromoted) => {
            for (const edge of edgeList) {
                const [srcId, srcP] = effectiveEndpoint(edge.source);
                const [tgtId, tgtP] = effectiveEndpoint(edge.target);
                if (!srcId || !tgtId) continue;
                if (srcId === tgtId && (srcP || tgtP)) continue;
                if (!srcP && !tgtP) {
                    cyEdges.push({ data: edge.toCytoscape() });
                } else {
                    const d = edge.toCytoscape();
                    d.source = srcId; d.target = tgtId;
                    const key = `${srcId}|${tgtId}|${d.type ?? ''}|${d.access_mode ?? ''}`;
                    if (seenPromoted.has(key)) continue;
                    seenPromoted.add(key);
                    d.id = crypto.randomUUID();
                    cyEdges.push({ data: d });
                }
            }
        };

        const cyNodes = [], cyEdges = [];
        for (const node of this._nodes) {
            if (!visibleIds.has(node.id)) continue;
            const d = node.toCytoscape();
            if (collapsedNode(node)) d.collapsed = true;
            cyNodes.push({ data: d });
        }

        const seenP = new Set();

        if (this.settings.mode == 'dependence-dag')
        {
          emitEdges(this._dependenceEdges,  cyEdges, seenP);
          emitEdges(this._decorative_edges, cyEdges, seenP);
        }
        else if (this.settings.mode == 'program-tree')
        {
        //  emitEdges(this._treeEdges,        cyEdges, seenP);
  
          for (const item of cyNodes) {
            item.data.parent = undefined;
            if (item.data.type == "region")
              item.data.type = "tree-region";
          }
  
          // Tree edge (buildProgramTree) from the parent of a node, if both are shown (merged loop iterations give several parents: one edge)
          const seenTree = new Set();
          for (const node of this._nodes) {
            if (!visibleIds.has(node.id)) continue;
            for (const parent of node.treeParents) {
              if (!visibleIds.has(parent.id) || seenTree.has(parent.id + '>' + node.id)) continue;
              seenTree.add(parent.id + '>' + node.id);
              cyEdges.push({ data: { id: crypto.randomUUID(), source: parent.id, target: node.id, type: 'tree-edge' } });
            }
          }
        }

        for (const edge of this._noteEdges)
            if (visibleIds.has(edge.source.id) && visibleIds.has(edge.target.id)) cyEdges.push({ data: edge.toCytoscape() });

        return [cyNodes, cyEdges, allPids, allFusionPids, parents];
    }

    summary() {
        console.log(`Nodes: ${this._nodes.length}, Edges: ${this._dependenceEdges.length}`);
    }
}
