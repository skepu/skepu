// Which lines of a file a graph node marks. Editor-free, for tests (tests/unit/test_node_lines.js).

export interface NodeData {
	id: string;
	type: string;
	file?: string;
	line?: number;
	trace_index?: number;
	iteration_count?: number;
	total_order?: number;
	total_orders?: number[];
}

/**
 * The nodes that mark a line of a source file: those that have a gutter badge in the viewer (SOURCE_TYPES of script/badges.js, which
 * tests/unit/test_node_lines.js compares this with). The viewer shows the regions only if the setting says so.
 */
export const SOURCE_NODE_TYPES = ['skeleton_call', 'external', 'region', 'snapshot', 'allocation'];

/** The nodes of the graph that get a badge or a lens: as in the viewer (badgeNodesToShow of script/badges.js), the regions only if they are shown. */
export function nodesWithBadges<T extends { data: { type: string } }>(nodes: T[], showRegions: boolean): T[] {
	return showRegions ? nodes : nodes.filter(n => n.data.type !== 'region');
}

/**
 * What can be compared of the path of a file in a trace: the path as the compiler had it, which is relative to the directory that the program was
 * compiled in for a file that was found by a relative include (".//..//skepu-headers/src/skepu-lib/io.hpp"). Doubled and "." parts go, and so do
 * the ".." at the start of a relative path (they are where the program was compiled, which is not known here); an absolute path stays absolute.
 */
export function traceSuffix(path: string): string {
	const normal = path.replace(/\\/g, '/');
	const absolute = normal.startsWith('/') || /^[A-Za-z]:\//.test(normal);
	const parts: string[] = [];
	for (const part of normal.split('/')) {
		if (part === '' || part === '.') continue;
		if (part === '..') {
			if (parts.length && parts[parts.length - 1] !== '..') parts.pop();
			else if (!absolute) parts.push('..');
			continue;
		}
		parts.push(part);
	}
	while (!absolute && parts[0] === '..') parts.shift();
	return (normal.startsWith('/') ? '/' : '') + parts.join('/');
}

/** Whether a file path ends with a trace source path at a name boundary (o.cpp is not the end of foo.cpp). */
export function pathEndsWith(path: string, end: string): boolean {
	const p = path.replace(/\\/g, '/'), e = end.replace(/\\/g, '/');
	if (!e || !p.endsWith(e)) return false;
	return e.startsWith('/') || p.length === e.length || p[p.length - e.length - 1] === '/';
}

/**
 * The first and last line (0-based) a node marks in the file, or null if none. In the trace file: the lines of the node's event. In a source file: the
 * line of the node (a skeleton call, an `external`, a region, a snapshot or an allocation) in that file; an event may have no file or line (an `external` made without
 * C++20 has neither) and is then in no file.
 */
export function linesOfNode(data: NodeData, fileName: string, isTraceFile: boolean, traceLineRanges: number[][]): [number, number] | null {
	if (isTraceFile) {
		const range = data.trace_index === undefined ? undefined : traceLineRanges[data.trace_index];
		return range ? [Math.max(0, range[0] - 1), Math.max(0, range[1] - 1)] : null;
	}
	if (!SOURCE_NODE_TYPES.includes(data.type)) return null;
	if (!data.file || !pathEndsWith(fileName, traceSuffix(data.file))) return null;
	if (!Number.isInteger(data.line) || (data.line as number) < 1) return null;
	return [(data.line as number) - 1, (data.line as number) - 1];
}


/** A node marked at a line of a file. */
export interface LineBadge {
	nodeID: string;
	line: number;
	count: number;
}

/** What a lens at a line shows and selects: the nodes that are marked there, in the order of the graph. */
export interface LineLens {
	line: number;
	nodeIDs: string[];
	count: number;
}

/** One lens for each line that has badges: it selects the nodes of the line one after the other. `count` is the iteration count of a single node. */
export function lensesOfBadges(badges: LineBadge[]): LineLens[] {
	const lenses = new Map<number, LineLens>();
	for (const badge of badges) {
		const lens = lenses.get(badge.line);
		if (lens) lens.nodeIDs.push(badge.nodeID);
		else lenses.set(badge.line, { line: badge.line, nodeIDs: [badge.nodeID], count: badge.count });
	}
	return [...lenses.values()];
}

/** The title of a lens: the iteration count for one node, the number of nodes for several. */
export function lensTitle(lens: LineLens): string {
	return lens.nodeIDs.length === 1 ? `${lens.count} | Highlight Node` : `${lens.nodeIDs.length} nodes | Highlight Next`;
}

/** The index of the node that a click on a lens selects, after `previous` (undefined: the first click). */
export function nextNodeIndex(previous: number | undefined, count: number): number {
	return previous === undefined ? 0 : (previous + 1) % count;
}

/** What one open trace has at a line: its lens (from lensesOfBadges), and the name of the trace for the tooltip. */
export interface SessionLens extends LineLens {
	sessionId: number;
	trace: string;
}

/** The lens of a line in a file: one for all the open traces that have badges there. A click signals each of them. */
export interface MergedLens {
	line: number;
	targets: SessionLens[];
}

/** One lens for each line, with the lenses of all the traces that have one there, in the order of the traces. */
export function mergeLenses(perTrace: { sessionId: number; trace: string; lenses: LineLens[] }[]): MergedLens[] {
	const merged = new Map<number, MergedLens>();
	for (const { sessionId, trace, lenses } of perTrace)
		for (const lens of lenses) {
			const entry = merged.get(lens.line);
			const target = { ...lens, sessionId, trace };
			if (entry) entry.targets.push(target);
			else merged.set(lens.line, { line: lens.line, targets: [target] });
		}
	return [...merged.values()];
}

/** The title of a merged lens: that of the lens if one trace has it; else what each trace has (the iteration count of a single node, else the number of nodes). */
export function mergedTitle(lens: MergedLens): string {
	if (lens.targets.length === 1) return lensTitle(lens.targets[0]);
	const parts = lens.targets.map(t => t.nodeIDs.length === 1 ? String(t.count) : `${t.nodeIDs.length} nodes`);
	return `${parts.join(' · ')} | Highlight in ${lens.targets.length} traces`;
}

/** The tooltip of a merged lens: a line for each trace, which says which number is which. Nothing for one trace. */
export function mergedTooltip(lens: MergedLens): string | undefined {
	if (lens.targets.length === 1) return undefined;
	return lens.targets.map(t => `${t.trace}: ${t.nodeIDs.length === 1 ? `${t.count} iterations` : `${t.nodeIDs.length} nodes`}`).join('\n');
}

/** A place in a source file as the traces name it, for comparing: the file as the end of a path (traceSuffix), and the line (from 1). */
export function placeKey(file: string, line: number): string {
	return `${traceSuffix(file)}:${line}`;
}

/** Whether a node of a trace is at a place; the traces may name the same file in different ways. */
function isAt(data: NodeData, file: string, line: number): boolean {
	return SOURCE_NODE_TYPES.includes(data.type) && !!data.file && data.line === line
		&& (pathEndsWith(data.file, traceSuffix(file)) || pathEndsWith(file, traceSuffix(data.file)));
}

/** The first node (of the types that have a place in the source) of a trace at a place. */
export function nodeAtPlace(nodes: NodeData[], file: string, line: number): NodeData | undefined {
	return nodes.find(data => isAt(data, file, line));
}

/** One execution of the code at a place: a node of a trace stands for `iteration_count` of them (aggregated), `iter` of them is this one. */
export interface Execution {
	nodeId: string;
	iter: number;
	order: number;
}

/**
 * The executions of the code at a place in a trace, in program order. The same program traced twice has the same executions at a place, in the same order, whichever
 * way the nodes are made (aggregated or not), so the position in this list says which execution is meant in another trace.
 */
export function executionsAt(nodes: NodeData[], file: string, line: number): Execution[] {
	const found: Execution[] = [];
	for (const data of nodes) {
		if (!isAt(data, file, line)) continue;
		const orders = data.total_orders?.length ? data.total_orders : [data.total_order ?? data.trace_index ?? 0];
		const count = Math.max(1, data.iteration_count ?? 1, orders.length);
		for (let iter = 0; iter < count; iter++) found.push({ nodeId: data.id, iter, order: orders[iter] ?? orders[orders.length - 1] + iter / 1e6 });
	}
	return found.sort((a, b) => a.order - b.order);
}

/** The position of an execution (a node and its iteration) in the executions at a place; 0 if it is not there. */
export function ordinalOf(executions: Execution[], nodeId: string, iter: number): number {
	const at = executions.findIndex(e => e.nodeId === nodeId && e.iter === iter);
	return at < 0 ? 0 : at;
}

/** The execution in another trace that is the same as the one at position `ordinal` here: the same position, or the last if that trace has fewer. */
export function matchingExecution(executions: Execution[], ordinal: number): Execution | undefined {
	return executions[Math.min(Math.max(0, ordinal), executions.length - 1)];
}
