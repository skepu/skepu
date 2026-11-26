// notes.js — the user's notes on nodes. Graphs are rebuilt from the events for each view, so a note names its node by what all graphs share.
'use strict';

import { NoteNode, anchorLabel } from './node.js';
import { NOTE_TINTS } from '../graph_style.js';

/** The SHA-256 of the text of a trace, in hexadecimal: what its notes are kept under apart from it (session_store.js). */
export async function traceMark(text) {
    const hash = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(text));
    return [...new Uint8Array(hash)].map(byte => byte.toString(16).padStart(2, '0')).join('');
}

/** What names `node` in any graph of the trace. */
export function anchorOf(graph, node) {
    if (node === graph.getRootRegion()) return { root: true, label: node.label };
    if (node.type === 'fusion') return { fusion: node.persistentFusionId, label: node.label };
    return { type: node.type, label: node.label, traceIndex: node.traceIndex };
}

/** The node of `graph` that `anchor` names, or null. A node of merged iterations answers to the anchor of each of them. */
export function findAnchor(graph, anchor) {
    const root = graph.getRootRegion();
    if (anchor.root) return root;
    if (anchor.fusion) return graph.getAllNodes().find(n => n.persistentFusionId === anchor.fusion) ?? null;
    const made = graph.getAllNodes().filter(n => n !== root && n.type === anchor.type && n.traceIndices.includes(anchor.traceIndex));
    // the nodes of the outputs of one event differ in their labels; a region's label can change, as it is numbered only without merging
    return made.length > 1 ? made.find(n => n.label === anchor.label) ?? null : made[0] ?? null;
}

/** What a trace file has of a note, from `entry`: { anchor, text, tint }; null if it is not one. */
function read(entry) {
    const { anchor, text, tint } = entry ?? {};
    if (!anchor || typeof anchor !== 'object' || typeof text !== 'string') return null;
    return { anchor, text, tint: Object.hasOwn(NOTE_TINTS, tint) ? tint : 'neutral' };
}

/**
 * The notes of a trace: { id, uid, anchor, text, tint }. `id`: the note's node in this page; `uid`: persistent. A method's `graph` is the
 * shown one, which it also changes.
 */
export class Notes {
    constructor() {
        this._notes = new Map();
        this._count = 0;   // not reset by clear(): an id is never used again
    }

    clear() { this._notes.clear(); }

    _store(uid, note) {
        const stored = { id: 'note-' + ++this._count, uid, ...note };
        this._notes.set(stored.id, stored);
        return stored;
    }

    /** Copies of the notes, in the order that they were added in; `of` is the label of the node. */
    list() { return [...this._notes.values()].map(note => ({ ...note, of: anchorLabel(note.anchor) })); }

    /** The notes as a trace file has them: { uid, anchor, text, tint }. */
    saved() { return [...this._notes.keys()].map(id => this.entry(id)); }

    /** A note as a trace file has it, or null. */
    entry(id) {
        const note = this._notes.get(id);
        if (!note) return null;
        const { uid, anchor, text, tint } = note;
        return { uid, anchor, text, tint };
    }

    /** Adds the notes of a trace file; what is not a note is left out. One without a uid gets that of its place in the file. */
    load(saved) {
        saved.forEach((entry, i) => {
            const note = read(entry);
            if (note) this._store(typeof entry.uid === 'string' ? entry.uid : 'file-' + i, note);
        });
    }

    /** Makes the changes { uid: note, or null for a removed one } to the notes of a file. For a trace that has no graph yet. */
    merge(changes) {
        for (const [uid, entry] of Object.entries(changes)) {
            const old = [...this._notes.values()].find(note => note.uid === uid), note = read(entry);
            if (entry === null) this._notes.delete(old?.id);
            else if (old) Object.assign(old, note);
            else if (note) this._store(uid, note);
        }
    }

    /** A new, empty note of a node, or of the program (`nodeId` null); returns its node. */
    add(graph, nodeId) {
        const program = nodeId == null;
        const node = program ? graph.getRootRegion() : graph.getNodeById(nodeId);
        if (!program && (!node || node.type === 'note')) throw new Error('No node for a note: ' + nodeId);
        const anchor = program ? { root: true } : anchorOf(graph, node);
        const note = this._store(crypto.randomUUID(), { anchor, text: '', tint: 'neutral' });
        return new NoteNode(graph, note, node);
    }

    /** Changes the text, the tint or both. Returns whether there is such a note. */
    set(graph, id, { text, tint }) {
        const note = this._notes.get(id);
        if (!note) return false;
        const changes = Object.fromEntries(Object.entries({ text, tint }).filter(([, v]) => v !== undefined));
        Object.assign(note, changes);
        Object.assign(graph.getNoteNode(id) ?? {}, changes);
        return true;
    }

    /** Returns whether there was such a note. */
    remove(graph, id) {
        const node = graph.getNoteNode(id);
        if (node) graph.removeNoteNode(node);
        return this._notes.delete(id);
    }

    /** Adds the notes whose nodes a new graph has; the others are kept for later graphs. */
    apply(graph) {
        for (const note of this._notes.values()) {
            const anchor = findAnchor(graph, note.anchor);
            if (anchor || note.anchor.root) new NoteNode(graph, note, anchor);
        }
    }
}
