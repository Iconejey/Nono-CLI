import fs from 'fs';
import path from 'path';
import { exec } from 'child_process';
import { formatWithPrettier, getLineDiff, getFileDiffText } from './format_diff.js';
import { runNodeSyntaxCheck } from './execution.js';
import { runProjectDryRun } from '../utils/system.js';
import { formatProgressLine } from '../utils/terminal.js';

function updateProgress(raw_text, color) {
	const line = formatProgressLine(raw_text, color);
	console.log(line);
}

export function listDirectoryStructure({ directory_path, depth = 2 }) {
	const abs_path = path.resolve(directory_path);

	function recurse(dir, current_depth = 1) {
		if (!fs.existsSync(dir)) throw new Error(`Directory does not exist: ${dir}`);

		const stat = fs.statSync(dir);
		if (!stat.isDirectory()) throw new Error(`Path is not a directory: ${dir}`);

		const items = fs.readdirSync(dir);
		const result = [];

		for (const item of items) {
			if (item === '.git' || item === 'node_modules' || item === '.cache') {
				continue;
			}
			const item_path = path.join(dir, item);
			const item_stat = fs.statSync(item_path);
			const is_dir = item_stat.isDirectory();

			const entry = {
				name: item,
				path: path.relative(process.cwd(), item_path),
				type: is_dir ? 'directory' : 'file'
			};

			if (is_dir && current_depth < depth) {
				try {
					entry.children = recurse(item_path, current_depth + 1);
				} catch (e) {
					entry.error = e.message;
				}
			}
			result.push(entry);
		}
		return result;
	}

	return { files: recurse(abs_path, 1) };
}

export function viewFileContents({ file_path, start_line, end_line }) {
	const abs_path = path.resolve(file_path);
	if (!fs.existsSync(abs_path)) {
		throw new Error(`File does not exist: ${file_path}`);
	}
	const stat = fs.statSync(abs_path);
	if (!stat.isFile()) {
		throw new Error(`Path is not a file: ${file_path}`);
	}

	const content = fs.readFileSync(abs_path, 'utf8');
	const lines = content.split(/\r?\n/);

	const start = start_line ? Math.max(1, start_line) : 1;
	const end = end_line ? Math.min(lines.length, end_line) : lines.length;

	const sliced_lines = lines.slice(start - 1, end);
	let raw_content = sliced_lines.join('\n');
	let is_truncated = false;
	const max_chars = 30000;
	if (raw_content.length > max_chars) {
		raw_content = raw_content.slice(0, max_chars) + '\n[... Content truncated to prevent excessive token usage ...]';
		is_truncated = true;
	}

	return {
		file_path,
		total_lines: lines.length,
		start_line: start,
		end_line: end,
		is_truncated,
		content: raw_content
	};
}

export async function writeFile({ file_path, content }) {
	const abs_path = path.resolve(file_path);
	const dir = path.dirname(abs_path);
	if (!fs.existsSync(dir)) {
		fs.mkdirSync(dir, { recursive: true });
	}
	const old_content = fs.existsSync(abs_path) ? fs.readFileSync(abs_path, 'utf8') : '';
	fs.writeFileSync(abs_path, content, 'utf8');

	formatWithPrettier(abs_path);

	const final_content = fs.readFileSync(abs_path, 'utf8');
	const { deleted, added } = getLineDiff(old_content, final_content);
	updateProgress(`• Writing ${path.basename(file_path)} \x1b[31m-${deleted}\x1b[90m \x1b[32m+${added}\x1b[90m`);

	const diff_text = await getFileDiffText(old_content, final_content, file_path);

	const lint_result = runProjectDryRun(abs_path);
	const node_check = runNodeSyntaxCheck(abs_path);
	return {
		file_path,
		status: 'success',
		diff: diff_text,
		...(node_check ? { node_check } : {}),
		...lint_result
	};
}

function adaptIndentation(replace_lines, search_lines, target_lines) {
	let search_base = '';
	let target_base = '';
	for (let i = 0; i < search_lines.length; i++) {
		if (search_lines[i].trim().length > 0) {
			search_base = search_lines[i].match(/^\s*/)[0];
			target_base = target_lines[i].match(/^\s*/)[0];
			break;
		}
	}

	const target_uses_tabs = target_base.includes('\t');
	const search_uses_tabs = search_base.includes('\t');

	if (target_uses_tabs === search_uses_tabs && search_base === target_base) return replace_lines.join('\n');

	let indent_unit = 4;
	if (!search_uses_tabs && target_uses_tabs) {
		const space_count = search_base.length;
		const tab_count = target_base.length || 1;
		if (space_count > 0 && space_count % tab_count === 0) indent_unit = space_count / tab_count;
	} else if (search_uses_tabs && !target_uses_tabs) {
		const tab_count = search_base.length;
		const space_count = target_base.length || 4;
		if (tab_count > 0 && space_count % tab_count === 0) indent_unit = space_count / tab_count;
	}

	return replace_lines
		.map(line => {
			if (!line.trim()) return line;
			const line_indent = line.match(/^\s*/)[0];
			const code = line.slice(line_indent.length);

			if (!search_uses_tabs && target_uses_tabs) {
				let num_spaces = 0;
				for (const char of line_indent) {
					num_spaces += char === '\t' ? indent_unit : 1;
				}
				const tabs = '\t'.repeat(Math.floor(num_spaces / indent_unit));
				const rem_spaces = ' '.repeat(num_spaces % indent_unit);
				return tabs + rem_spaces + code;
			} else if (search_uses_tabs && !target_uses_tabs) {
				let num_spaces = 0;
				for (const char of line_indent) {
					num_spaces += char === '\t' ? indent_unit : 1;
				}
				return ' '.repeat(num_spaces) + code;
			}

			return line;
		})
		.join('\n');
}

export async function patchFile({ file_path, search_block, replace_block }) {
	if (typeof search_block !== 'string' || search_block.length === 0) throw new Error('Missing search_block parameter for patch_file');
	if (typeof replace_block !== 'string') throw new Error('Missing replace_block parameter for patch_file');
	const abs_path = path.resolve(file_path);
	if (!fs.existsSync(abs_path)) {
		throw new Error(`File does not exist: ${file_path}`);
	}
	const old_content = fs.readFileSync(abs_path, 'utf8');

	const normalized_content = old_content.replace(/\r\n/g, '\n');
	const normalized_search = search_block.replace(/\r\n/g, '\n');
	const normalized_replace = replace_block.replace(/\r\n/g, '\n');

	if (normalized_search === normalized_replace) throw new Error(`search_block and replace_block are identical. No changes were made to file: ${file_path}`);

	const index = normalized_content.indexOf(normalized_search);
	let patched_content = '';

	if (index !== -1) {
		const last_index = normalized_content.lastIndexOf(normalized_search);
		if (index !== last_index) {
			throw new Error(`Search block is not unique. It appears multiple times in file: ${file_path}`);
		}
		patched_content = normalized_content.slice(0, index) + normalized_replace + normalized_content.slice(index + normalized_search.length);
	} else {
		const content_lines = normalized_content.split('\n');
		const search_lines = normalized_search.split('\n');
		const replace_lines = normalized_replace.split('\n');

		const matches = [];
		for (let i = 0; i <= content_lines.length - search_lines.length; i++) {
			let is_match = true;
			for (let k = 0; k < search_lines.length; k++) {
				if (content_lines[i + k].trim() !== search_lines[k].trim()) {
					is_match = false;
					break;
				}
			}
			if (is_match) matches.push(i);
		}

		if (matches.length === 0) {
			const file_has_tabs = normalized_content.includes('\t');
			const search_has_tabs = normalized_search.includes('\t');
			let diag = '';
			if (file_has_tabs !== search_has_tabs) {
				diag = ` Note: Target file ${file_has_tabs ? 'uses TAB' : 'uses SPACE'} indentation, but search_block ${search_has_tabs ? 'uses TAB' : 'uses SPACE'} indentation.`;
			}
			throw new Error(`Search block not found in file: ${file_path}.${diag} Please view file contents to verify exact content.`);
		}

		if (matches.length > 1) {
			throw new Error(`Search block is not unique. Found ${matches.length} matches with flexible whitespace in file: ${file_path}`);
		}

		const matched_start = matches[0];
		const target_lines = content_lines.slice(matched_start, matched_start + search_lines.length);
		const adapted_replace = adaptIndentation(replace_lines, search_lines, target_lines);

		content_lines.splice(matched_start, search_lines.length, adapted_replace);
		patched_content = content_lines.join('\n');
	}

	fs.writeFileSync(abs_path, patched_content, 'utf8');

	formatWithPrettier(abs_path);

	const final_content = fs.readFileSync(abs_path, 'utf8');
	const { deleted, added } = getLineDiff(old_content, final_content);
	updateProgress(`• Patching ${path.basename(file_path)} \x1b[31m-${deleted}\x1b[90m \x1b[32m+${added}\x1b[90m`);

	const diff_text = await getFileDiffText(old_content, final_content, file_path);

	const lint_result = runProjectDryRun(abs_path);
	const node_check = runNodeSyntaxCheck(abs_path);
	return {
		file_path,
		status: 'success',
		diff: diff_text,
		...(node_check ? { node_check } : {}),
		...lint_result
	};
}

export function searchGrep({ pattern, directory_path }) {
	return new Promise(resolve => {
		const search_dir = directory_path ? path.resolve(directory_path) : process.cwd();
		const cmd = `/usr/bin/rg -n --no-heading --color=never --max-count=100 ${JSON.stringify(pattern)} ${JSON.stringify(search_dir)}`;

		exec(cmd, { timeout: 10000 }, (error, stdout, stderr) => {
			if (error && error.code !== 1) {
				// 1 means no matches
				resolve({
					status: 'error',
					error: stderr || error.message
				});
			} else {
				const max_chars = 30000;
				let matches = stdout.trim() || 'No matches found.';
				let is_truncated = false;
				if (matches.length > max_chars) {
					matches = matches.slice(0, max_chars) + '\n[... Matches truncated to prevent excessive token usage ...]';
					is_truncated = true;
				}
				resolve({
					status: 'success',
					is_truncated,
					matches: matches
				});
			}
		});
	});
}
