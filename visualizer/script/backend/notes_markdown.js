// notes_markdown.js — the notes of a trace as a Markdown document, in sections that nest as the regions of the program do.
'use strict';

import { findAnchor } from './notes.js';
import { RegionNode } from './node.js';

const MARKS = { red: '🔴', orange: '🟠', yellow: '🟡', green: '🟢', blue: '🔵', purple: '🟣' };

// an underscore within a word is no markup
const escape = text => String(text).replace(/[\\`*\[\]<>]|(?<![A-Za-z0-9])_|_(?![A-Za-z0-9])/g, '\\$&');

/** The regions around a node, from the outermost. */
function regionsOf(node) {
    const regions = [];
    for (let r = node.region; r; r = r.region) if (r instanceof RegionNode) regions.unshift(r);
    return regions;
}

/** What names the node of a note in its section: its label, which of the nodes of that label it is, its kind unless it is a call, and its place. */
function subject(graph, node) {
    if (node instanceof RegionNode) return '**This region**';
    const section = regionsOf(node).at(-1);
    const alike = graph.getAllNodes().filter(n => n.type === node.type && n.label === node.label && regionsOf(n).at(-1) === section);
    let text = `**${escape(node.label)}**`;
    if (alike.length > 1) text += ` #${alike.indexOf(node) + 1}`;
    if (node.type !== 'skeleton_call') text += ` (${node.type.replaceAll('_', ' ')})`;
    if (node.file && node.line > 0) text += ` · \`${node.file}:${node.line}\``;
    return text;
}

function item(name, { text, tint }) {
    const body = text.trim() || '*Empty note*';
    return `- ${MARKS[tint] ? MARKS[tint] + ' ' : ''}${name}\n\n` + body.split('\n').map(line => line.trim() ? '  ' + line : '').join('\n') + '\n';
}

/**
 * `graph`: every node of the trace, one for each iteration; `notes`: { anchor, text, tint }. A note on a region is the first of its section; the others
 * are in the order of the trace. A region has a section if it or a region in it has a note.
 */
export function notesMarkdown(graph, notes, traceName) {
    const section = region => ({ region, notes: [], below: new Map() });
    const top = section(null), lost = [];
    for (const note of notes) {
        const node = findAnchor(graph, note.anchor);
        if (note.anchor.root) top.notes.push({ order: 0, text: item('**Program**', note) });
        else if (!node) lost.push(item(`**${escape(note.anchor.label ?? '')}**`, note));
        else {
            let at = top;
            for (const region of [...regionsOf(node), ...(node instanceof RegionNode ? [node] : [])]) {
                if (!at.below.has(region)) at.below.set(region, section(region));
                at = at.below.get(region);
            }
            at.notes.push({ order: node.totalOrder, text: item(subject(graph, node), note) });
        }
    }

    const blocks = [`# Notes: \`${traceName}\`\n`];
    const write = (at, level) => {
        if (at.region) blocks.push(`${'#'.repeat(Math.min(level, 6))} ${escape(at.region.label)}\n`);
        blocks.push(...at.notes.sort((a, b) => a.order - b.order).map(n => n.text));
        for (const inner of [...at.below.values()].sort((a, b) => a.region.totalOrder - b.region.totalOrder)) write(inner, level + 1);
    };
    write(top, 1);
    if (lost.length) blocks.push('## Not in the trace\n', ...lost);
    return blocks.join('\n');
}
