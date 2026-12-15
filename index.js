#!/usr/bin/env node

import fs from 'fs';
import path from 'path';
import os from 'os';
import { fileURLToPath } from 'url';
import { exec, execSync, spawn, spawnSync } from 'child_process';
import readline from 'readline';
import dotenv from 'dotenv';
import { generateChimeWav, playChime } from './src/utils/sound.js';
import { convertToOpenAIMessages, cleanModelText, convertToGeminiResponse, convertGeminiToolsToOpenAI, pruneHistory, sanitizeHistory, cleanThinkingFromMessage } from './src/utils/llm.js';
import { writeDetails, getDetailsPath, setDetailsPath } from './src/utils/logger.js';
import { loadCustomTheme, getCustomTheme } from './src/utils/theme.js';
import { formatK, stripAnsi, getPRNameFromPPID, formatElapsedTime, formatProgressLine, formatToolCallProgress, processInlineStyles, formatTable, spawnInNewTerminalTab } from './src/utils/terminal.js';
import { formatCodeWithPrettier, formatMarkdownForTerminal, formatTodoListToMarkdown } from './src/utils/markdown.js';
import { findProjectRoot, getKittyScreenText, readTerminalBuffer, runProjectDryRun, isHighImpactCommand, getOSDescription, findNonoFiles } from './src/utils/system.js';
import { findCorrespondingCall, matchesTarget, discardSpecificOutput, discardLastSteps } from './src/utils/history.js';

import { listDirectoryStructure, viewFileContents, writeFile, patchFile, searchGrep } from './src/tools/fs.js';
import { getPrettierFlagsFromVSCode, hasProjectPrettierConfig, formatWithPrettier, getLineDiff, getFileDiffText, isIgnoredFile, viewFileGitDiff } from './src/tools/format_diff.js';
import { executeSystemCommand, runNodeScript, runNodeSyntaxCheck } from './src/tools/execution.js';

// Load environment variables from the directory of this script or fallback locations
const dir_name = path.dirname(fileURLToPath(import.meta.url));
process.env.DOTENV_LOG_LEVEL = 'none';
process.env.DOTENVX_LOG_LEVEL = 'none';
dotenv.config({ path: path.join(process.cwd(), '.env'), quiet: true });
dotenv.config({
	path: path.join(os.homedir(), '.config', 'nono', '.env'),
	quiet: true
});
dotenv.config({ path: path.join(dir_name, '.env'), quiet: true });

// Detect forceVllm early so we can configure clients accordingly
const vllm_idx_early = process.argv.indexOf('--vllm');
const force_vllm = vllm_idx_early !== -1;
if (force_vllm) process.argv.splice(vllm_idx_early, 1);

// Detect verbose arg early
const verbose_idx = process.argv.indexOf('--verbose');
export const verbose = verbose_idx !== -1;
if (verbose) process.argv.splice(verbose_idx, 1);

const vllm_api_key = process.env.VLLM_API_KEY;
const vllm_base_url = process.env.VLLM_BASE_URL;
const vllm_stat_url = process.env.VLLM_STAT_URL;
const vllm_temperature = process.env.VLLM_TEMPERATURE ? parseFloat(process.env.VLLM_TEMPERATURE) : 0.1;
const vllm_presence_penalty = process.env.VLLM_PRESENCE_PENALTY ? parseFloat(process.env.VLLM_PRESENCE_PENALTY) : 0.0;
const vllm_repetition_penalty = process.env.VLLM_REPETITION_PENALTY ? parseFloat(process.env.VLLM_REPETITION_PENALTY) : 1.0;
const vllm_top_p = process.env.VLLM_TOP_P ? parseFloat(process.env.VLLM_TOP_P) : 0.95;
const vllm_top_k = process.env.VLLM_TOP_K ? parseInt(process.env.VLLM_TOP_K, 10) : 20;
const vllm_min_p = process.env.VLLM_MIN_P ? parseFloat(process.env.VLLM_MIN_P) : 0.05;
const has_vllm_env = !!vllm_base_url;
const use_vllm = force_vllm;

const api_key = process.env.GEMINI_API_KEY;
const model_name = process.env.GEMINI_MODEL || 'gemini-3.5-flash';
const default_volume = process.env.NONO_VOLUME ? parseFloat(process.env.NONO_VOLUME) : 0.6;
const volume_scale = isNaN(default_volume) ? 0.6 : Math.max(0, Math.min(1, default_volume));
const default_large_output_detection_limit = process.env.LARGE_OUTPUT_DETECTION_LIMIT ? parseInt(process.env.LARGE_OUTPUT_DETECTION_LIMIT, 10) : 1000;
const large_output_detection_limit = isNaN(default_large_output_detection_limit) ? 1000 : default_large_output_detection_limit;
const default_large_output_turns = process.env.LARGE_OUTPUT_TURNS ? parseInt(process.env.LARGE_OUTPUT_TURNS, 10) : 4;
const large_output_turns = isNaN(default_large_output_turns) ? 4 : default_large_output_turns;
const default_large_output_truncation_limit = process.env.LARGE_OUTPUT_TRUNCATION_LIMIT ? parseInt(process.env.LARGE_OUTPUT_TRUNCATION_LIMIT, 10) : 25000;
const large_output_truncation_limit = isNaN(default_large_output_truncation_limit) ? 25000 : default_large_output_truncation_limit;
const default_thought_limit = process.env.NONO_THOUGHT_LIMIT ? parseInt(process.env.NONO_THOUGHT_LIMIT, 10) : 120;
export const thought_limit = isNaN(default_thought_limit) ? 120 : default_thought_limit;

let is_pr_review = false;
let active_large_outputs = [];
let pendingPrIssues = [];
let prReviewFinished = false;

if (!use_vllm && !api_key && !['--details', '--help', '-h', '--summarize-background', '--raw', '--resume', '--list-instructions', '--add-instructions'].includes(process.argv[2])) {
	console.error('\x1b[31mError: GEMINI_API_KEY is not set.\x1b[0m');
	console.error('Please configure your GEMINI_API_KEY in a .env file.');
	process.exit(1);
}

if (use_vllm && !vllm_base_url && !['--details', '--help', '-h', '--summarize-background', '--raw', '--resume', '--list-instructions', '--add-instructions'].includes(process.argv[2])) {
	console.error('\x1b[31mError: VLLM_BASE_URL is not set.\x1b[0m');
	console.error('Please configure your VLLM_BASE_URL in a .env file to use --vllm.');
	process.exit(1);
}

let ai = null;
async function ensureAiInitialized() {
	if (ai) return;
	const key = api_key || process.env.GEMINI_API_KEY;
	const { GoogleGenAI } = await import('@google/genai');
	ai = key ? new GoogleGenAI({ apiKey: key }) : null;
}

let openai = null;
async function ensureOpenaiInitialized() {
	if (openai) return;
	const OpenAI = (await import('openai')).default;
	openai = use_vllm
		? new OpenAI({
				apiKey: vllm_api_key,
				baseURL: vllm_base_url
			})
		: null;
}

let cli_highlight = null;
async function ensureCliHighlight() {
	if (cli_highlight) return cli_highlight;
	cli_highlight = (await import('cli-highlight')).default;
	return cli_highlight;
}

let vllm_model_name = process.env.VLLM_MODEL || '';
let vllm_max_context = 8192; // default fallback

const gemini_web_search_declaration = {
	name: 'gemini_web_search',
	description: "Queries Google Search using Gemini's web search API to retrieve up-to-date information, news, and details from the web.",
	parameters: {
		type: 'OBJECT',
		properties: {
			query: {
				type: 'STRING',
				description: 'The search query to perform.'
			}
		},
		required: ['query']
	}
};

async function geminiWebSearch({ query }) {
	await ensureAiInitialized();
	if (!ai) return { error: 'Gemini API client not initialized.' };
	try {
		const response = await ai.models.generateContent({
			model: model_name,
			contents: [{ role: 'user', parts: [{ text: query }] }],
			config: {
				tools: [{ googleSearch: {} }]
			}
		});
		const text = response.candidates?.[0]?.content?.parts?.[0]?.text || '';
		return { results: text };
	} catch (err) {
		return { error: err.message || String(err) };
	}
}

// Global Progress & Logging State
let start_time = Date.now();
global.allow_all_high_impact = false;

let latest_context_size = 0;
let api_static_overhead = null;
let latest_tok_speed = 0;
let total_candidates_token_count = 0;
let total_api_duration_ms = 0;
let is_bottom_line_active = false;
let bottom_line_extra_lines = 0;
let latest_vllm_stats = null;

const original_stdout_write = process.stdout.write.bind(process.stdout);
const original_stderr_write = process.stderr.write.bind(process.stderr);

function getVllmServiceData(statsObj) {
	if (!statsObj) return null;
	if (statsObj.vllm) return statsObj.vllm;

	if (statsObj.services && Array.isArray(statsObj.services)) {
		let service = null;
		if (vllm_base_url) {
			try {
				const parsed = new URL(vllm_base_url);
				if (parsed.port) {
					const targetPort = parseInt(parsed.port, 10);
					service = statsObj.services.find(s => parseInt(s.port, 10) === targetPort);
				}
			} catch (e) {}
		}
		if (!service) {
			service = statsObj.services.find(s => s.metrics?.status === 'online') || statsObj.services[0];
		}
		if (service) {
			return {
				generation_tokens_total: service.metrics?.generation_tokens_total,
				current_context_tokens_total: service.metrics?.current_context_tokens_total,
				max_model_len: parseInt(service.parameters?.max_model_len || service.vllm_arguments?.max_model_len || service.metrics?.max_context_tokens_gpu, 10) || null
			};
		}
	}
	return null;
}

async function fetchVllmStatsLoop() {
	if (!use_vllm || !vllm_stat_url) return;
	while (true) {
		try {
			const controller = new AbortController();
			const timeout_id = setTimeout(() => controller.abort(), 2000);
			const res = await fetch(vllm_stat_url, { signal: controller.signal });
			clearTimeout(timeout_id);
			if (res.ok) {
				latest_vllm_stats = await res.json();
				const vllmData = getVllmServiceData(latest_vllm_stats);
				if (is_talking_active && vllmData && vllmData.generation_tokens_total !== undefined) {
					if (vllm_baseline_generation === null) {
						vllm_baseline_generation = vllmData.generation_tokens_total;
					}
					talking_token_count = Math.max(0, vllmData.generation_tokens_total - vllm_baseline_generation);
					if (talking_token_count > 0 && vllm_ttft === null && vllm_request_start_time !== null) {
						vllm_ttft = (Date.now() - vllm_request_start_time) / 1000;
					}

					const current_tokens = vllmData.generation_tokens_total;
					const current_time = Date.now();
					if (last_vllm_tokens !== null && last_vllm_time !== null) {
						const delta_tokens = current_tokens - last_vllm_tokens;
						const delta_time_s = (current_time - last_vllm_time) / 1000;
						if (delta_tokens > 0 && delta_time_s > 0) {
							const speed = delta_tokens / delta_time_s;
							latest_vllm_tick_speed = speed;
							vllm_tick_speeds.push(speed);
						}
					}
					last_vllm_tokens = current_tokens;
					last_vllm_time = current_time;
				}
				if (is_bottom_line_active) drawBottomLine();
			}
		} catch (err) {
			// Silent error to prevent loop crash
		}
		await new Promise(resolve => {
			const timer = setTimeout(resolve, 1000);
			timer.unref();
		});
	}
}

let is_talking_active = false;
let talking_token_count = 0;
let current_tool_being_called = null;
let vllm_baseline_generation = null;
let vllm_start_time = null;
let latest_vllm_generation_duration_ms = null;

// New tracking variables for tick speed and TTFT
let vllm_request_start_time = null;
let vllm_ttft = null;
let last_vllm_tokens = null;
let last_vllm_time = null;
let latest_vllm_tick_speed = 0;
let vllm_tick_speeds = [];

function drawBottomLine() {
	if (!ai && !openai) return;
	if (is_bottom_line_active) {
		clearBottomLine();
	}
	let current_tokens = latest_context_size || 0;
	let token_limit = use_vllm ? vllm_max_context : 80000;

	const vllmData = getVllmServiceData(latest_vllm_stats);
	if (use_vllm && vllmData) {
		current_tokens = vllmData.current_context_tokens_total || latest_context_size || 0;
		token_limit = vllmData.max_model_len || token_limit;
		if (is_talking_active && vllmData.generation_tokens_total !== undefined) {
			if (vllm_baseline_generation === null) {
				vllm_baseline_generation = vllmData.generation_tokens_total;
			}
			talking_token_count = Math.max(0, vllmData.generation_tokens_total - vllm_baseline_generation);
			if (talking_token_count > 0 && vllm_ttft === null && vllm_request_start_time !== null) {
				vllm_ttft = (Date.now() - vllm_request_start_time) / 1000;
			}
		}
	}

	const pct = token_limit > 0 ? Math.round((current_tokens / token_limit) * 100) : 0;
	const formatted_current = formatK(current_tokens);
	const formatted_limit = formatK(token_limit);

	const parts = [`${formatted_current} / ${formatted_limit} (${pct}%)`];

	const hot_devices = [];
	if (use_vllm && latest_vllm_stats) {
		if (latest_vllm_stats.cpu && latest_vllm_stats.cpu.temperature_celsius >= 80) {
			hot_devices.push(`CPU ${Math.round(latest_vllm_stats.cpu.temperature_celsius)}°C`);
		}
		if (latest_vllm_stats.gpus && Array.isArray(latest_vllm_stats.gpus)) {
			latest_vllm_stats.gpus.forEach(gpu => {
				const temp = gpu.temperature !== undefined ? gpu.temperature : gpu.temperature_celsius;
				if (temp !== undefined && temp >= 80) {
					hot_devices.push(`GPU${gpu.index} ${Math.round(temp)}°C`);
				}
			});
		}
	}
	if (hot_devices.length > 0) {
		parts.push(hot_devices.join(' | '));
	}

	let suffix = '';
	if (current_tool_being_called) {
		suffix = ` | Calling ${current_tool_being_called}`;
	} else if (is_talking_active) {
		if (use_vllm) {
			if (talking_token_count > 0) {
				const ttft_str = vllm_ttft !== null ? `${vllm_ttft.toFixed(1)}s TTFT` : '--s TTFT';
				const speed_val = Math.round(latest_vllm_tick_speed);
				const speed_str = speed_val > 0 ? `${speed_val} tok/s` : '-- tok/s';
				suffix = ` | Generating (${talking_token_count} tok, ${speed_str}, ${ttft_str})`;
			} else {
				suffix = ` | Processing...`;
			}
		} else {
			if (talking_token_count > 0) {
				suffix = ` | Generating (${talking_token_count} tokens)`;
			} else {
				suffix = ` | Generating...`;
			}
		}
	}

	const line = `\x1b[90m${parts.join(' | ')}${suffix}\x1b[0m`;

	const task_lines = [];
	try {
		const todos = getTodosSync();
		for (const todo of todos) {
			let colorCode = '\x1b[34m'; // Blue (pending/default)
			if (todo.status === 'in_progress') {
				colorCode = '\x1b[33m'; // Yellow
			} else if (todo.status === 'completed') {
				colorCode = '\x1b[32m'; // Green
			}
			task_lines.push(`${colorCode}• ${todo.task}\x1b[0m`);
		}
	} catch (e) {
		// Ignore
	}

	let output = line;
	if (task_lines.length > 0) {
		output += '\n' + task_lines.join('\n');
	}

	original_stdout_write('\r\x1b[K' + output);
	is_bottom_line_active = true;
	bottom_line_extra_lines = task_lines.length;
}

function clearBottomLine() {
	if (is_bottom_line_active) {
		if (bottom_line_extra_lines > 0) {
			original_stdout_write(`\r\x1b[${bottom_line_extra_lines}A\x1b[J`);
		} else {
			original_stdout_write('\r\x1b[K');
		}
		is_bottom_line_active = false;
		bottom_line_extra_lines = 0;
	}
}

process.stdout.write = function (chunk, encoding, callback) {
	const was_active = is_bottom_line_active;
	if (was_active) clearBottomLine();

	const result = original_stdout_write(chunk, encoding, callback);
	if (was_active) drawBottomLine();

	return result;
};

process.stderr.write = function (chunk, encoding, callback) {
	const was_active = is_bottom_line_active;
	if (was_active) clearBottomLine();

	const result = original_stderr_write(chunk, encoding, callback);
	if (was_active) drawBottomLine();

	return result;
};

// Helper for background summarization process
async function handleBackgroundSummarization(session_path) {
	if (use_vllm) await ensureVllmInitialized();
	else await ensureAiInitialized();
	if (!fs.existsSync(session_path)) return;
	let history = [];
	let l_before = 0;
	try {
		history = sanitizeHistory(JSON.parse(fs.readFileSync(session_path, 'utf8')));
		l_before = history.length;
	} catch (e) {
		return;
	}

	if (!Array.isArray(history) || history.length === 0) return;

	// Find the user prompt message indices (where role: 'user' and first part is not system memory summary)
	const prompt_indices = [];
	for (let i = 0; i < history.length; i++) {
		const msg = history[i];
		if (msg && msg.role === 'user') {
			const first_part = msg.parts?.[0];
			if (first_part && typeof first_part.text === 'string' && first_part.text.startsWith('[System Memory:\n')) continue;
			prompt_indices.push(i);
		}
	}

	// We keep the last 2 turns in full (Turn N-1 and Turn N)
	// So we need at least 3 prompt messages to summarize (prompt_indices.length >= 3)
	if (prompt_indices.length < 3) return;

	const slice_index = prompt_indices[prompt_indices.length - 2];
	const history_to_summarize = history.slice(0, slice_index);
	const history_to_keep = history.slice(slice_index);

	const summary_prompt = `You are compressing an agent's conversation history into a compact "[System Memory
]" summary that will be the ONLY context the agent has going forward. Your PRIMARY job is to preserve the user's instructions so that NONE of them are lost.

INPUT NOTE: The history you are given may itself begin with an earlier "[System Memory
: ...]" block from a previous compression. That block already holds the consolidated instructions and key facts. You MUST carry EVERY instruction and key fact from it forward (in intent) — do not drop, loosely re-summarize, or lose any of them. Compression is iterative, so this is the single most common way instructions get lost.

INSTRUCTIONS (HIGHEST PRIORITY):
- Enumerate EVERY distinct instruction, requirement, constraint, and preference the user gave, from ALL user messages in this history AND from any prior System Memory block. Quote the user's exact wording wherever possible.
- If a later user message adjusts, refines, overrides, or contradicts an earlier one, keep the original instruction AND the update together, and clearly label the CURRENT/valid version (e.g. prefix it with "Updated:") so the agent acts on the latest state. Do NOT keep only the first one or only the last one — preserve the full evolution.
- Never collapse or merge multiple distinct instructions into a single bullet; keep each one separate.

KEY FACTS (keep only what is still relevant to the task direction):
- Exact file paths, critical variables, active error messages, key code decisions, and the current overall goal.
Drop anything that is no longer useful. Format as clear bullet points, grouped by section.`;
	const contents = [
		...history_to_summarize,
		{
			role: 'user',
			parts: [{ text: summary_prompt }]
		}
	];

	try {
		let summary = '';
		if (use_vllm) {
			try {
				const oai_response = await openai.chat.completions.create({
					model: vllm_model_name,
					messages: convertToOpenAIMessages(history_to_summarize, summary_prompt)
				});
				summary = oai_response.choices?.[0]?.message?.content || '';
				summary = cleanModelText(summary);
			} catch (vllm_err) {
				const current_gemini_key = api_key || process.env.GEMINI_API_KEY;
				if (current_gemini_key) {
					try {
						console.log(`${verbose ? '\x1b[36m' : '\x1b[90m'}• vLLM context limit reached during summarization. Falling back to Gemini API...\x1b[0m`);
						await ensureAiInitialized();
						if (ai) {
							const gemini_model = process.env.GEMINI_MODEL || model_name || 'gemini-3.5-flash';
							const response = await ai.models.generateContent({
								model: gemini_model,
								contents: contents
							});
							summary = response.candidates?.[0]?.content?.parts?.[0]?.text || '';
							summary = cleanModelText(summary);
						}
					} catch (gemini_err) {
						// Gemini fallback failed
					}
				}
				if (!summary) {
					try {
						console.log(`${verbose ? '\x1b[36m' : '\x1b[90m'}• vLLM context limit reached during summarization. Pruning old tool outputs and retrying...\x1b[0m`);
						const pruned_to_summarize = JSON.parse(JSON.stringify(history_to_summarize));
						pruneHistory(pruned_to_summarize, true);
						const oai_response = await openai.chat.completions.create({
							model: vllm_model_name,
							messages: convertToOpenAIMessages(pruned_to_summarize, summary_prompt)
						});
						summary = oai_response.choices?.[0]?.message?.content || '';
						summary = cleanModelText(summary);
					} catch (prune_err) {
						// Pruned vLLM summarization failed
					}
				}
			}
		} else {
			const response = await ai.models.generateContent({
				model: model_name,
				contents: contents
			});
			summary = response.candidates?.[0]?.content?.parts?.[0]?.text;
		}

		if (summary && fs.existsSync(session_path)) {
			let current_history = [];
			try {
				current_history = sanitizeHistory(JSON.parse(fs.readFileSync(session_path, 'utf8')));
			} catch (e) {
				current_history = history;
			}

			if (Array.isArray(current_history)) {
				// Any messages beyond l_before are new messages added since we started
				const new_messages = current_history.slice(l_before);

				const system_memory_msg = {
					role: 'user',
					parts: [{ text: `[System Memory:\n${summary.trim()}]` }]
				};
				const new_history = [system_memory_msg, ...history_to_keep, ...new_messages];
				fs.writeFileSync(session_path, JSON.stringify(new_history, null, 2), 'utf8');
			}
		}
	} catch (err) {
		// Ignore / fail silently
	}
}

async function ensureContextLimit(history, session_path, item_to_add = null) {
	if (use_vllm) await ensureOpenaiInitialized();
	else await ensureAiInitialized();
	if (!history || history.length === 0 || !(ai || openai)) return;
	try {
		const temp_history = item_to_add ? [...history, item_to_add] : history;
		let total_tokens = 0;
		if (item_to_add) {
			if (use_vllm) {
				total_tokens = Math.round(JSON.stringify(temp_history).length / 3.3);
			} else if (ai) {
				try {
					const token_count_res = await ai.models.countTokens({
						model: model_name,
						contents: temp_history
					});
					total_tokens = token_count_res.totalTokens || 0;
				} catch (e) {
					total_tokens = Math.round(JSON.stringify(temp_history).length / 3.3);
				}
			} else {
				total_tokens = Math.round(JSON.stringify(temp_history).length / 3.3);
			}
		} else {
			total_tokens = latest_context_size || 0;
			if (total_tokens === 0) {
				if (use_vllm) {
					total_tokens = Math.round(JSON.stringify(history).length / 3.3);
				} else if (ai) {
					try {
						const token_count_res = await ai.models.countTokens({
							model: model_name,
							contents: history
						});
						total_tokens = token_count_res.totalTokens || 0;
					} catch (e) {
						total_tokens = Math.round(JSON.stringify(history).length / 3.3);
					}
				} else {
					total_tokens = Math.round(JSON.stringify(history).length / 3.3);
				}
			}
		}

		const user_turns = history.filter(msg => {
			if (!msg || msg.role !== 'user') return false;
			const first_part = msg.parts?.[0];
			if (first_part && typeof first_part.text === 'string' && first_part.text.startsWith('[System Memory:\n')) return false;
			return true;
		}).length;

		const token_limit = use_vllm ? vllm_max_context : 80000;
		const threshold = Math.round(token_limit * 0.8);

		if (total_tokens > threshold && user_turns >= 3) {
			console.log(`${verbose ? '\x1b[36m' : '\x1b[90m'}• Session history is growing large (${total_tokens} tokens). Compressing...\x1b[0m`);
			fs.writeFileSync(session_path, JSON.stringify(history, null, 2), 'utf8');
			await handleBackgroundSummarization(session_path);
			const new_history = sanitizeHistory(JSON.parse(fs.readFileSync(session_path, 'utf8')));
			history.length = 0;
			history.push(...new_history);

			let new_total_tokens = 0;
			if (use_vllm) {
				new_total_tokens = Math.round(JSON.stringify(history).length / 3.3);
			} else if (ai) {
				try {
					const token_count_res = await ai.models.countTokens({
						model: model_name,
						contents: history
					});
					new_total_tokens = token_count_res.totalTokens || 0;
				} catch (e) {
					new_total_tokens = Math.round(JSON.stringify(history).length / 3.3);
				}
			} else {
				new_total_tokens = Math.round(JSON.stringify(history).length / 3.3);
			}
			latest_context_size = new_total_tokens;
			console.log(`${verbose ? '\x1b[36m' : '\x1b[90m'}• Reduced to ${formatK(new_total_tokens)} tokens\x1b[0m`);
		}
	} catch (e) {
		// Fail silently
	}
}

async function pushToHistoryAndCheckLimit(history, item, session_path) {
	await ensureContextLimit(history, session_path, item);
	history.push(item);
}

function findSessionModelMessages() {
	const cache_dir = path.join(os.homedir(), '.cache', 'nono');
	if (!fs.existsSync(cache_dir)) return [];

	const files = fs.readdirSync(cache_dir);
	const sessionFiles = files
		.filter(file => (file.startsWith('session-') || file.startsWith('session-pr-')) && file.endsWith('.json'))
		.map(file => {
			const filePath = path.join(cache_dir, file);
			const stat = fs.statSync(filePath);
			return { path: filePath, mtime: stat.mtimeMs };
		});

	if (sessionFiles.length === 0) return [];

	sessionFiles.sort((a, b) => b.mtime - a.mtime);

	for (const sessionFile of sessionFiles) {
		try {
			const history = sanitizeHistory(JSON.parse(fs.readFileSync(sessionFile.path, 'utf8')));
			if (Array.isArray(history)) {
				const modelTexts = [];
				for (const msg of history) {
					if (msg && msg.role === 'model' && Array.isArray(msg.parts)) {
						const finalAnswerCall = msg.parts.find(p => p.functionCall && p.functionCall.name === 'final_answer' && p.functionCall.args && p.functionCall.args.response);
						if (finalAnswerCall) {
							modelTexts.push(finalAnswerCall.functionCall.args.response.trim());
							continue;
						}
						const textPart = msg.parts.find(p => p.text);
						if (textPart && textPart.text.trim()) {
							modelTexts.push(textPart.text.trim());
						}
					}
				}
				if (modelTexts.length > 0) {
					return modelTexts;
				}
			}
		} catch (e) {
			// ignore corrupt files
		}
	}
	return [];
}

function copyToClipboard(text) {
	if (!text) return false;
	const commands = [
		{ cmd: 'wl-copy', args: [] },
		{ cmd: 'xclip', args: ['-selection', 'clipboard'] },
		{ cmd: 'xsel', args: ['-b', '-i'] },
		{ cmd: 'pbcopy', args: [] },
		{ cmd: 'clip.exe', args: [] },
		{ cmd: 'clip', args: [] }
	];

	for (const { cmd, args } of commands) {
		try {
			const res = spawnSync(cmd, args, { input: text, encoding: 'utf8', stdio: ['pipe', 'ignore', 'ignore'] });
			if (res.status === 0) {
				return true;
			}
		} catch (e) {
			// ignore and try next
		}
	}
	return false;
}

function updateProgress(raw_text, color) {
	const line = formatProgressLine(raw_text, color);
	console.log(line);
}

function clearProgress() {
	clearBottomLine();
}

async function finishProgress(final_text, grounding_sources) {
	clearProgress();
	const formatted = await formatMarkdownForTerminal(cleanModelText(final_text).trim());
	console.log();
	console.log(`\x1b[35m✦\x1b[0m ${formatted}`);
	console.log();

	if (Array.isArray(grounding_sources) && grounding_sources.length > 0) {
		console.log(`\x1b[90mSources:\x1b[0m`);
		for (const src of grounding_sources) {
			console.log(`${verbose ? '\x1b[36m' : '\x1b[90m'}• ${src.title || src.uri}: ${src.uri}\x1b[0m`);
		}
		console.log();
	}

	const token_limit = use_vllm ? vllm_max_context : 80000;
	const current_tokens = latest_context_size || 0;
	const pct = token_limit > 0 ? Math.round((current_tokens / token_limit) * 100) : 0;
	const formatted_current = (current_tokens / 1000).toFixed(1) + 'K';
	const formatted_limit = (token_limit / 1000).toFixed(1) + 'K';

	let avg_tok_speed = 0;
	if (use_vllm && vllm_tick_speeds.length > 0) {
		const sum = vllm_tick_speeds.reduce((a, b) => a + b, 0);
		avg_tok_speed = Math.round(sum / vllm_tick_speeds.length);
	} else {
		avg_tok_speed = total_api_duration_ms > 0 ? Math.round(total_candidates_token_count / (total_api_duration_ms / 1000)) : 0;
	}

	const elapsed = Math.round((Date.now() - start_time) / 1000);
	const elapsed_str = formatElapsedTime(elapsed);

	let line;
	if (use_vllm) {
		const ttft_str = vllm_ttft !== null ? `${vllm_ttft.toFixed(1)}s TTFT` : '--s TTFT';
		const speed_str = avg_tok_speed > 0 ? `${avg_tok_speed} tok/s` : '-- tok/s';
		line = `\x1b[90m${formatted_current} / ${formatted_limit} (${pct}%) | ${speed_str} | ${ttft_str} | ${elapsed_str}\x1b[0m`;
	} else {
		const speed_str = avg_tok_speed > 0 ? `${avg_tok_speed} tok/s` : '-- tok/s';
		line = `\x1b[90m${formatted_current} / ${formatted_limit} (${pct}%) | ${speed_str} | ${elapsed_str}\x1b[0m`;
	}
	console.log(line);
	console.log();

	playChime('complete');
	writeDetails(`\n[Final Message]\n✦ ${final_text.trim()}`);
}

function finishProgressError(err_msg) {
	clearProgress();
	console.log(`\x1b[31m✦ Error: ${err_msg}\x1b[0m`);
	playChime('error');
	writeDetails(`\n[Fatal Error]\n${err_msg}`);
}

// Helper to ask the user a question / confirmation
function askUser(question, play_sound = true) {
	const was_active = is_bottom_line_active;
	clearProgress();
	if (play_sound) playChime('question');

	return new Promise(resolve => {
		const rl = readline.createInterface({
			input: process.stdin,
			output: process.stdout,
			completer: function completer(line) {
				const lastAtIdx = line.lastIndexOf('@');
				if (lastAtIdx !== -1 && (lastAtIdx === 0 || /\s/.test(line[lastAtIdx - 1]))) {
					const query = line.substring(lastAtIdx + 1); // e.g., "src/u" or "src/" or ""

					let dirPath = '';
					let filePrefix = query;

					if (query.includes('/')) {
						const lastSlashIdx = query.lastIndexOf('/');
						dirPath = query.substring(0, lastSlashIdx + 1); // e.g., "src/"
						filePrefix = query.substring(lastSlashIdx + 1); // e.g., "u"
					}

					const absDir = path.resolve(process.cwd(), dirPath);
					if (fs.existsSync(absDir)) {
						try {
							const stat = fs.statSync(absDir);
							if (stat.isDirectory()) {
								const items = fs.readdirSync(absDir);
								const hits = [];
								for (const item of items) {
									if (item === '.git' || item === 'node_modules' || item === '.cache') {
										continue;
									}
									if (item.startsWith(filePrefix)) {
										const itemPath = path.join(absDir, item);
										let isDir = false;
										try {
											isDir = fs.statSync(itemPath).isDirectory();
										} catch (e) {}

										const itemDisplay = isDir ? item + '/' : item;
										hits.push(dirPath + itemDisplay);
									}
								}
								return [hits.map(h => '@' + h), '@' + query];
							}
						} catch (e) {
							// Ignore
						}
					}
				}
				return [[], line];
			}
		});
		rl.question(question, answer => {
			rl.close();
			if (was_active) drawBottomLine();
			resolve(answer);
		});
	});
}

// Reusable helper to ask the user a yes/no confirmation prompt
async function askConfirm(question, defaultYes = true, color = null) {
	const suffix = defaultYes ? ' [Y/n]: ' : ' [y/N]: ';
	let promptText = `${question}${suffix}`;
	if (color === 'blue') {
		promptText = `\x1b[34m${question}${suffix}\x1b[0m`;
	} else if (color) {
		promptText = `${color}${question}${suffix}\x1b[0m`;
	}
	const ans = await askUser(promptText, true);
	const trimmed = ans.trim().toLowerCase();
	if (trimmed === '') return defaultYes;
	return trimmed === 'y' || trimmed === 'yes';
}

// Reusable helper for key-selected choices with chevron selector
async function chooseOption(options, headerText = null) {
	const was_active = is_bottom_line_active;
	clearProgress();

	if (headerText) {
		console.log(headerText);
	}

	let selectedIndex = 0;
	let hasRendered = false;

	// Hide cursor
	process.stdout.write('\x1b[?25l');

	function render() {
		if (hasRendered) {
			process.stdout.write(`\x1b[${options.length}A`);
		}
		hasRendered = true;

		for (let i = 0; i < options.length; i++) {
			const option = options[i];
			const isSelected = i === selectedIndex;
			process.stdout.write('\x1b[2K\r');
			if (isSelected) {
				process.stdout.write(`\x1b[32m\x1b[1m> ${option}\x1b[0m\n`);
			} else {
				process.stdout.write(`  ${option}\n`);
			}
		}
	}

	return new Promise(resolve => {
		readline.emitKeypressEvents(process.stdin);
		if (process.stdin.isTTY) {
			process.stdin.setRawMode(true);
		}

		render();

		const keypressHandler = (str, key) => {
			try {
				if ((key && key.ctrl && key.name === 'c') || (key && (key.name === 'escape' || key.name === 'q'))) {
					process.stdout.write('\x1b[?25h');
					if (process.stdin.isTTY) {
						process.stdin.setRawMode(false);
					}
					process.stdin.removeListener('keypress', keypressHandler);
					process.exit(0);
				}

				if (key && key.name === 'up') {
					selectedIndex = (selectedIndex - 1 + options.length) % options.length;
					render();
				} else if (key && key.name === 'down') {
					selectedIndex = (selectedIndex + 1) % options.length;
					render();
				} else if (key && (key.name === 'return' || key.name === 'enter')) {
					process.stdout.write('\x1b[?25h');
					if (process.stdin.isTTY) {
						process.stdin.setRawMode(false);
					}
					process.stdin.pause();
					process.stdin.removeListener('keypress', keypressHandler);
					if (was_active) drawBottomLine();
					resolve(selectedIndex);
				}
			} catch (err) {
				// Ignore
			}
		};

		process.stdin.on('keypress', keypressHandler);
	});
}

function askUserInRoll(question) {
	const was_active = is_bottom_line_active;
	clearProgress();
	playChime('question');
	const formattedQuestion = formatProgressLine(question);
	process.stdout.write(formattedQuestion);

	return new Promise(resolve => {
		const rl = readline.createInterface({
			input: process.stdin,
			output: process.stdout,
			terminal: true
		});
		rl.on('line', line => {
			rl.close();
			if (was_active) drawBottomLine();
			resolve(line);
		});
	});
}

// Helper to run sudo true interactively and capture stdout/stderr in the roll
function runInteractiveSudo() {
	const was_active = is_bottom_line_active;
	clearProgress();

	return new Promise((resolve, reject) => {
		const child = spawn('sudo', ['true'], {
			stdio: ['inherit', 'pipe', 'pipe']
		});

		child.stdout.on('data', data => {
			const text = data.toString().trim();
			if (text) {
				updateProgress(`• ${text}`);
			}
		});

		child.stderr.on('data', data => {
			const text = data.toString().trim();
			if (text) {
				updateProgress(`• ${text}`);
			}
		});

		child.on('close', code => {
			if (was_active) drawBottomLine();
			if (code === 0) {
				resolve();
			} else {
				reject(new Error(`Sudo authentication failed.`));
			}
		});
	});
}
global.askUserInRoll = askUserInRoll;
global.runInteractiveSudo = runInteractiveSudo;

async function openInEditor(initialContent, filename) {
	const tempPath = path.join(os.tmpdir(), filename);
	try {
		fs.writeFileSync(tempPath, initialContent || '', 'utf8');
		await new Promise((resolve, reject) => {
			const editors = [];
			if (process.env.NONO_EDITOR) {
				editors.push(process.env.NONO_EDITOR);
			} else {
				if (process.env.VISUAL) editors.push(process.env.VISUAL);
				if (process.env.EDITOR) editors.push(process.env.EDITOR);
				for (const fallback of ['vim', 'vi', 'nano']) {
					if (!editors.includes(fallback)) {
						editors.push(fallback);
					}
				}
			}

			let editorIndex = 0;

			function trySpawn() {
				if (editorIndex >= editors.length) {
					reject(new Error(`None of the editors (${editors.join(', ')}) could be started.`));
					return;
				}

				const editor = editors[editorIndex];
				const parts = editor.trim().split(/\s+/);
				const cmd = parts[0];
				const args = [...parts.slice(1), tempPath];

				const child = spawn(cmd, args, { stdio: 'inherit' });
				let completed = false;

				child.on('error', err => {
					if (completed) return;
					completed = true;
					if (err.code === 'ENOENT') {
						editorIndex++;
						trySpawn();
					} else {
						reject(err);
					}
				});

				child.on('close', code => {
					if (completed) return;
					completed = true;
					if (code === 0) {
						resolve();
					} else if (code === 127) {
						editorIndex++;
						trySpawn();
					} else {
						reject(new Error(`Editor (${cmd}) exited with code ${code}`));
					}
				});
			}

			trySpawn();
		});

		let content = '';
		if (fs.existsSync(tempPath)) {
			content = fs.readFileSync(tempPath, 'utf8');
			try {
				fs.unlinkSync(tempPath);
			} catch (e) {}
		}
		return content;
	} catch (err) {
		try {
			if (fs.existsSync(tempPath)) {
				fs.unlinkSync(tempPath);
			}
		} catch (e) {}
		console.error(`\x1b[31mError opening editor: ${err.message}\x1b[0m`);
		return '';
	}
}

// ----------------------------------------------------
// Tool Implementations
// ----------------------------------------------------

function proposeTerminalInput({ command_to_inject }) {
	if (!is_kitty) {
		return Promise.resolve({
			status: 'error',
			error: 'Could not propose terminal input (Kitty terminal is not detected)'
		});
	}
	return new Promise(resolve => {
		const window_id = process.env.KITTY_WINDOW_ID;
		const match_arg = window_id ? `--match id:${window_id}` : '';
		const cmd = `kitty @ send-text ${match_arg} ${JSON.stringify(command_to_inject)}`;

		exec(cmd, (error, stdout, stderr) => {
			if (error) {
				resolve({
					status: 'error',
					error: stderr || error.message
				});
			} else {
				resolve({
					status: 'success',
					message: `Injected command into terminal prompt: "${command_to_inject}"`
				});
			}
		});
	});
}

async function commentTool({ text }) {
	clearProgress();
	const formatted = await formatMarkdownForTerminal(text, { color: 'gray' });
	const lines = formatted.split('\n');
	let firstNonEmptyIndex = -1;
	for (let i = 0; i < lines.length; i++) {
		if (lines[i].trim()) {
			firstNonEmptyIndex = i;
			break;
		}
	}

	for (let i = 0; i < lines.length; i++) {
		const line = lines[i];
		if (i === firstNonEmptyIndex) {
			console.log(`\x1b[90m•\x1b[0m ${line}`);
		} else if (i > firstNonEmptyIndex) {
			if (line.trim() === '') {
				console.log('');
			} else {
				console.log(`  ${line}`);
			}
		} else {
			console.log(line);
		}
	}
	return {
		status: 'success',
		message: 'Comment printed successfully.'
	};
}

async function finalAnswerTool({ response }) {
	return {
		status: 'success',
		message: 'Final answer received. Concluding task.'
	};
}

let cached_todos = null;

function getTodosSync() {
	if (cached_todos !== null) {
		return cached_todos;
	}
	const todo_path = getActiveTodoFilePath();
	if (fs.existsSync(todo_path)) {
		try {
			cached_todos = JSON.parse(fs.readFileSync(todo_path, 'utf8'));
		} catch (e) {
			cached_todos = [];
		}
	} else {
		cached_todos = [];
	}
	return cached_todos;
}

function getActiveTodoFilePath() {
	const todo_dir = path.join(os.homedir(), '.cache', 'nono', 'todo');
	if (!fs.existsSync(todo_dir)) {
		fs.mkdirSync(todo_dir, { recursive: true });
	}
	const isPr = is_pr_review || fs.existsSync(path.join(os.homedir(), '.cache', 'nono', `pr-meta-${process.ppid}.json`));
	const filename = isPr ? `todo-pr-${process.ppid}.json` : `todo-${process.ppid}.json`;
	return path.join(todo_dir, filename);
}

function getSystemInstructionWithTodo(basePrompt) {
	const todo_path = getActiveTodoFilePath();
	if (fs.existsSync(todo_path)) {
		try {
			const todos = JSON.parse(fs.readFileSync(todo_path, 'utf8'));
			if (todos.length > 0) {
				const formatted = formatTodoListToMarkdown(todos, true);
				return `${basePrompt}\n\n### Current TODO List:\n${formatted}\n\nUse update_todo_item, add_todo_item, or remove_todo_item to manage your progress on long tasks. Always update your TODO list as you make progress.`;
			}
		} catch (e) {
			// Ignore corrupt todo file
		}
	}
	return basePrompt;
}

async function addTodoItem({ task }) {
	const todo_path = getActiveTodoFilePath();
	let todos = [];
	if (fs.existsSync(todo_path)) {
		try {
			todos = JSON.parse(fs.readFileSync(todo_path, 'utf8'));
		} catch (e) {
			// Ignore
		}
	}
	const maxId = todos.reduce((max, t) => Math.max(max, Number(t.id) || 0), 0);
	const new_item = {
		id: String(maxId + 1),
		task,
		status: 'pending'
	};
	todos.push(new_item);
	fs.writeFileSync(todo_path, JSON.stringify(todos, null, 2), 'utf8');
	cached_todos = null;
	return {
		status: 'success',
		message: `Added todo item: "${task}" (ID: ${new_item.id})`
	};
}

async function updateTodoItem({ id, status }) {
	const todo_path = getActiveTodoFilePath();
	if (!fs.existsSync(todo_path)) {
		return {
			status: 'error',
			message: 'No TODO list exists yet.'
		};
	}
	let todos = [];
	try {
		todos = JSON.parse(fs.readFileSync(todo_path, 'utf8'));
	} catch (e) {
		return {
			status: 'error',
			message: 'Failed to read TODO list.'
		};
	}
	const item = todos.find(t => String(t.id) === String(id));
	if (!item) {
		return {
			status: 'error',
			message: `Could not find a todo item with ID "${id}".`
		};
	}
	item.status = status;
	fs.writeFileSync(todo_path, JSON.stringify(todos, null, 2), 'utf8');
	cached_todos = null;
	return {
		status: 'success',
		message: `Updated todo item ID "${id}" to status "${status}".`
	};
}

async function removeTodoItem({ id }) {
	const todo_path = getActiveTodoFilePath();
	if (!fs.existsSync(todo_path)) {
		return {
			status: 'error',
			message: 'No TODO list exists yet.'
		};
	}
	let todos = [];
	try {
		todos = JSON.parse(fs.readFileSync(todo_path, 'utf8'));
	} catch (e) {
		return {
			status: 'error',
			message: 'Failed to read TODO list.'
		};
	}
	const index = todos.findIndex(t => String(t.id) === String(id));
	if (index === -1) {
		return {
			status: 'error',
			message: `Could not find a todo item with ID "${id}".`
		};
	}
	const removed = todos.splice(index, 1);
	fs.writeFileSync(todo_path, JSON.stringify(todos, null, 2), 'utf8');
	cached_todos = null;
	return {
		status: 'success',
		message: `Removed todo item: "${removed[0].task}" (ID: ${id})`
	};
}

function isStateChangingTool(name) {
	const read_only_tools = new Set(['list_directory_structure', 'view_file_contents', 'search_grep', 'view_file_git_diff', 'read_terminal_buffer', 'gemini_web_search', 'comment', 'report_pr_issue', 'finish_pr_review']);
	return !read_only_tools.has(name);
}

function areArgsEqual(args1, args2) {
	return JSON.stringify(args1) === JSON.stringify(args2);
}

async function reportPrIssue(args) {
	const { file, line, severity, message } = args;

	if (!file || line === undefined || line === null || !message) {
		return {
			status: 'error',
			message: 'Missing required parameters: file, line, and message are required when reporting an issue.'
		};
	}

	clearProgress();
	const sev = severity ? String(severity).toLowerCase() : 'note';
	pendingPrIssues.push({
		file,
		line: parseInt(line, 10),
		severity: sev,
		message
	});

	console.log(`\x1b[36m✦ [PR Issue Recorded #${pendingPrIssues.length}]\x1b[0m \x1b[1m${file}:${line}\x1b[0m (${sev}) - ${message}`);

	return {
		status: 'success',
		message: `Issue #${pendingPrIssues.length} for ${file}:${line} recorded. Continue analyzing remaining files or call "finish_pr_review" if finished.`
	};
}

async function finishPrReview(args) {
	clearProgress();
	console.log('\n\x1b[32m✦ PR review complete. No further issues to report.\x1b[0m\n');
	if (args && args.summary) {
		console.log(`\x1b[90mSummary: ${args.summary}\x1b[0m\n`);
	}
	prReviewFinished = true;
	return {
		status: 'success',
		message: 'PR review finished successfully.'
	};
}

// Map tool name to implementation function
const tools_mapping = {
	add_todo_item: addTodoItem,
	update_todo_item: updateTodoItem,
	remove_todo_item: removeTodoItem,
	list_directory_structure: listDirectoryStructure,
	view_file_contents: viewFileContents,
	write_file: writeFile,
	patch_file: patchFile,
	search_grep: searchGrep,
	execute_system_command: executeSystemCommand,
	run_node_script: runNodeScript,
	propose_terminal_input: proposeTerminalInput,
	read_terminal_buffer: readTerminalBuffer,
	view_file_git_diff: viewFileGitDiff,
	discard_specific_output: discardSpecificOutput,
	discard_last_steps: discardLastSteps,
	gemini_web_search: geminiWebSearch,
	comment: commentTool,
	report_pr_issue: reportPrIssue,
	finish_pr_review: finishPrReview,
	final_answer: finalAnswerTool
};

const os_name = getOSDescription();

const is_kitty = process.env.TERM === 'xterm-kitty' || !!process.env.KITTY_PID || !!process.env.KITTY_WINDOW_ID;

// ----------------------------------------------------
// Gemini Tool Declarations
// ----------------------------------------------------

const view_file_git_diff_declaration = {
	name: 'view_file_git_diff',
	description: 'Shows the line-by-line git diff of a specific file in the PR branch compared to the base branch, or the entire PR git diff if file_path is omitted.',
	parameters: {
		type: 'OBJECT',
		properties: {
			base_branch: {
				type: 'STRING',
				description: 'The base branch of the PR.'
			},
			file_path: {
				type: 'STRING',
				description: 'The relative path of the file to inspect. If omitted, returns the diff for all changed files.'
			}
		},
		required: ['base_branch']
	}
};

const report_pr_issue_declaration = {
	name: 'report_pr_issue',
	description: 'Reports a code review issue found in a Pull Request.',
	parameters: {
		type: 'OBJECT',
		properties: {
			file: {
				type: 'STRING',
				description: 'The relative file path of the file containing the issue.'
			},
			line: {
				type: 'INTEGER',
				description: 'The 1-based line number in the file where the issue is located.'
			},
			severity: {
				type: 'STRING',
				description: 'The severity level of the issue (critical, high, medium, low).'
			},
			message: {
				type: 'STRING',
				description: 'A clear, concise, actionable feedback message to be posted as a comment on GitHub.'
			}
		},
		required: ['file', 'line', 'message']
	}
};

const finish_pr_review_declaration = {
	name: 'finish_pr_review',
	description: 'Signals that all changed files in the Pull Request have been analyzed and no further issues remain to report.',
	parameters: {
		type: 'OBJECT',
		properties: {
			summary: {
				type: 'STRING',
				description: 'An optional brief 1-line overview summary.'
			}
		}
	}
};

const tools_declarations = [
	{
		name: 'add_todo_item',
		description: 'Adds a new item to your active TODO list for tracking progress in long or complex tasks.',
		parameters: {
			type: 'OBJECT',
			properties: {
				task: {
					type: 'STRING',
					description: 'The description of the task or milestone to track.'
				}
			},
			required: ['task']
		}
	},
	{
		name: 'update_todo_item',
		description: 'Updates the status of an existing todo item to track your progress.',
		parameters: {
			type: 'OBJECT',
			properties: {
				id: {
					type: 'STRING',
					description: 'The unique ID of the todo item to update.'
				},
				status: {
					type: 'STRING',
					description: 'The new status of the task.',
					enum: ['pending', 'in_progress', 'completed']
				}
			},
			required: ['id', 'status']
		}
	},
	{
		name: 'remove_todo_item',
		description: 'Removes a todo item from your active TODO list.',
		parameters: {
			type: 'OBJECT',
			properties: {
				id: {
					type: 'STRING',
					description: 'The unique ID of the todo item to remove.'
				}
			},
			required: ['id']
		}
	},
	{
		name: 'comment',
		description: 'Outputs a thought, comment, explanation, or progress update to the user. Use this to explain your strategy, status, or plans.',
		parameters: {
			type: 'OBJECT',
			properties: {
				text: {
					type: 'STRING',
					description: 'The comment or thought text (can be markdown, multi-line).'
				}
			},
			required: ['text']
		}
	},
	{
		name: 'final_answer',
		description: 'Concludes the task and provides the final answer or solution to the user. Use this only when you are completely finished with the task.',
		parameters: {
			type: 'OBJECT',
			properties: {
				response: {
					type: 'STRING',
					description: 'The final response/solution text to present to the user (can be markdown).'
				}
			},
			required: ['response']
		}
	},
	{
		name: 'discard_specific_output',
		description:
			"Replaces the output of a specific previous tool call (such as a read file or an executed command) with an 'erased' placeholder to optimize context window space. Use this when you realize a specific file or command output is useless.",
		parameters: {
			type: 'OBJECT',
			properties: {
				target: {
					type: 'STRING',
					description: 'The exact file path or command string whose output should be cleared from memory.'
				}
			},
			required: ['target']
		}
	},
	{
		name: 'discard_last_steps',
		description: "Replaces the outputs of the last N tool calls with an 'erased' placeholder. Use this to quickly clean up memory after realizing your most recent steps or explorations were a dead end.",
		parameters: {
			type: 'OBJECT',
			properties: {
				steps_count: {
					type: 'INTEGER',
					description: 'The number of recent tool outputs to erase from memory (counting backwards from the most recent call).'
				}
			},
			required: ['steps_count']
		}
	},
	{
		name: 'list_directory_structure',
		description: 'Lists the files and folders in a directory recursively up to a certain depth to understand the project workspace layout.',
		parameters: {
			type: 'OBJECT',
			properties: {
				directory_path: {
					type: 'STRING',
					description: 'The absolute or relative path to the directory.'
				},
				depth: {
					type: 'INTEGER',
					description: 'Maximum depth of recursion (default: 2).'
				}
			},
			required: ['directory_path']
		}
	},
	{
		name: 'view_file_contents',
		description: 'Reads the content of a file. Supports line-range targeting. Note: Outputs exceeding 30,000 characters will be truncated.',
		parameters: {
			type: 'OBJECT',
			properties: {
				file_path: { type: 'STRING', description: 'The path to the file.' },
				start_line: {
					type: 'INTEGER',
					description: 'Optional line number to start reading from.'
				},
				end_line: {
					type: 'INTEGER',
					description: 'Optional line number to stop reading at.'
				}
			},
			required: ['file_path']
		}
	},
	{
		name: 'write_file',
		description: 'Creates a new file or overwrites an existing file with complete fresh content.',
		parameters: {
			type: 'OBJECT',
			properties: {
				file_path: {
					type: 'STRING',
					description: 'Path where the file should be created/written.'
				},
				content: {
					type: 'STRING',
					description: 'The exact textual content to write.'
				}
			},
			required: ['file_path', 'content']
		}
	},
	{
		name: 'patch_file',
		description: 'Applies a specific diff, line replacement, or block modification to a file to minimize rewriting huge files. Handles indentation whitespace (tabs/spaces) automatically.',
		parameters: {
			type: 'OBJECT',
			properties: {
				file_path: { type: 'STRING', description: 'Path to the target file.' },
				search_block: {
					type: 'STRING',
					description: 'The original code block to find.'
				},
				replace_block: {
					type: 'STRING',
					description: 'The new code block to substitute.'
				}
			},
			required: ['file_path', 'search_block', 'replace_block']
		}
	},
	{
		name: 'search_grep',
		description: 'Performs a fast regex-based substring search across the workspace (equivalent to ripgrep) to find references or declarations. Note: Outputs exceeding 30,000 characters will be truncated.',
		parameters: {
			type: 'OBJECT',
			properties: {
				pattern: {
					type: 'STRING',
					description: 'The regex pattern or substring to search for.'
				},
				directory_path: {
					type: 'STRING',
					description: 'The directory root to search inside.'
				}
			},
			required: ['pattern']
		}
	},
	{
		name: 'execute_system_command',
		description: `Executes a non-blocking or blocking bash command on the ${os_name} host. Returns stdout, stderr, and exit status code. Note: stdout and stderr exceeding 30,000 characters each will be truncated.`,
		parameters: {
			type: 'OBJECT',
			properties: {
				command: {
					type: 'STRING',
					description: "The exact terminal command to run (e.g. 'nmcli dev wifi list', 'cargo build')."
				},
				timeout_ms: {
					type: 'INTEGER',
					description: 'Maximum execution time in milliseconds (default: 30000).'
				}
			},
			required: ['command']
		}
	},
	{
		name: 'run_node_script',
		description: `Runs a custom JavaScript (Node.js) script by writing the code directly to Node's standard input. Returns stdout, stderr, and exit status code. Note: stdout and stderr exceeding 30,000 characters each will be truncated.`,
		parameters: {
			type: 'OBJECT',
			properties: {
				code: {
					type: 'STRING',
					description: 'The precise JavaScript code to execute.'
				},
				timeout_ms: {
					type: 'INTEGER',
					description: 'Maximum execution time in milliseconds (default: 30000).'
				}
			},
			required: ['code']
		}
	},
	...(is_kitty
		? [
				{
					name: 'propose_terminal_input',
					description: "Injects text straight into the user's active Zsh prompt using Kitty's remote control feature, leaving the user to hit Enter.",
					parameters: {
						type: 'OBJECT',
						properties: {
							command_to_inject: {
								type: 'STRING',
								description: 'The command string to stage on the user shell line.'
							}
						},
						required: ['command_to_inject']
					}
				},
				{
					name: 'read_terminal_buffer',
					description: 'Reads the active terminal buffer history (last 100 lines) from the Kitty terminal.',
					parameters: {
						type: 'OBJECT',
						properties: {}
					}
				}
			]
		: []),
	report_pr_issue_declaration,
	finish_pr_review_declaration
];

let system_prompt = `You are Nono, a CLI coding agent and sys admin.
You run on a ${os_name} host.

CRITICAL INSTRUCTIONS:
- You operate using an Agentic Loop (ReAct: Reason + Act). Before invoking any tool, you MUST output your plan and reasoning.
- Make sure you read necessary files and search for references to understand the current implementation before you code.
- Plan-Before-Code Protocol: Before writing or patching any file, you must output a clear technical strategy. Do NOT dump the actual file contents or write full code blocks in your reasoning/thought block; keep the actual code strictly inside the tool parameters (arguments) to conserve tokens.
- Deterministic Patching: Prefer patch_file over complete rewrites for existing files to conserve tokens and reduce errors.
- Dry-run validation: After modifying files, the local engine automatically runs dry-run checks (like linting or tsc). Make sure to fix errors if any.
- If you need to search for code or references, use search_grep.
- If you need up-to-date web information, use the googleSearch tool.
- Large Outputs and Information Retention: Large tool outputs (exceeding detection limits) remain in context history for ${large_output_turns} turns before being purged to manage context space. Because internal reasoning/thinking blocks are stripped from the message history on subsequent turns, you MUST explicitly document all critical findings, key details, code snippets, or full spec contents directly in your chat response (using "comment" or chat messages) before making your next tool call to ensure essential information is preserved permanently in the active conversation history.
- CRITICAL NON-HALLUCINATION REQUIREMENT: When tool outputs are purged (replaced with "[Tool output discarded...]"), or if details are no longer present in your active context, NEVER guess, assume, or hallucinate facts, code, or specs. If you are missing information or are unsure because output was purged, you MUST either re-read the file / re-run the tool to bring it back into context, or explicitly state what information needs to be retrieved rather than guessing.
- Session Task Boundaries: Each new user prompt defines your current active objective. Always treat the latest user prompt as your primary task to fulfill. Do NOT re-evaluate, defend, or restate previously completed tasks from earlier in the session unless explicitly asked to do so.
- Task Tracking and TODO List: For any complex, debugging, implementation, or multi-step task, you MUST initialize a structured TODO list using "add_todo_item" on your very first step. As you work, you must update the status of these tasks using "update_todo_item" (marking them "in_progress" or "completed") to track your progress and let the user see your roadmap in real-time. When starting a new task in a multi-turn session, clear or remove obsolete TODO items from previous completed tasks using "remove_todo_item" so the active list stays focused on your current objective. The active list is automatically appended to your system instructions on every turn so you never lose track of your progress. For small, simple, or single-step tasks (like reading a single file or running a single quick command), you can skip the TODO list.
- Keep a clean context history. Use the appropriate tools to clean tool outputs that don't seem relevant or usefull anymore for the remaining of the task.
- Do NOT use emojis, special icons, or graphical characters in your reasoning or output responses. Stick to clean, plain text and standard terminal markdown.
- Do NOT start bash commands with "cd [current_workspace_path]" or change directory to the current workspace root, as commands are already executed from the workspace root.
- Git Safety Protocol: Never use "git add" or "git commit" without explicit user instruction.
- Note that user sees tool calls but not tool outputs or thinking/plain generated text. If you want user to see something, put it in a comment of in the final answer.
- When the task is done, make sure to use the "final_answer" tool to show output and stop the ReAct loop.

Guidelines:
- Keep your final output concise and accurate.
- Maintain documentation integrity.
- Always specify the language name (e.g., \`\`\`javascript, \`\`\`python, \`\`\`bash) when writing a markdown code block to ensure proper terminal syntax highlighting.
`;

let pr_review_system_prompt = `You are Nono, performing an expert, codebase-aware Pull Request Review.
You are running in a temporary clone of the repository.

Your objectives:
1. Identify the changed files and overall repository diff from your initial prompt context.
2. Use "view_file_git_diff" (preferably without a file_path to fetch all changes at once in a single call) to see the specific code changes.
3. Keep the analysis highly focused and light-weight: do NOT use "search_grep" or "view_file_contents" to trace dependencies unless you suspect a high-impact bug, architectural regression, or API misalignment.
4. Focus on deep code logic, API consistency, performance issues, architectural alignments, or potential logical bugs.
5. Identify potential bugs, logical issues, or regression risks.

Constraints:
- You must NOT modify any files (avoid "write_file" or "patch_file" unless absolutely necessary or requested).
- Do NOT run automated static checks (like ESLint, Prettier, or style formatters) using "execute_system_command". Focus instead on semantic correctness and business logic.
- Focus on high-impact feedback. Ignore lockfiles as they are filtered out.
- Output Verbosity and PR Issue Reporting: Do NOT use the "comment" tool to explain, summarize, or detail findings during PR review. Issue findings MUST be reported exclusively using the "report_pr_issue" tool. Do NOT write full PR review summaries or markdown documents in chat text responses or tool arguments.
- CRITICAL NON-HALLUCINATION REQUIREMENT: When tool outputs are purged (replaced with "[Tool output discarded...]"), or if details are no longer present in your active context, NEVER guess, assume, or hallucinate facts, code, or specs. If you are missing information or are unsure because output was purged, you MUST either re-read the file / re-run the tool to bring it back into context, or explicitly state what information needs to be retrieved rather than guessing.
- Session Task Boundaries: Each new user prompt defines your current active objective. Always treat the latest user prompt as your primary task to fulfill. Do NOT re-evaluate, defend, or restate previously completed tasks from earlier in the session unless explicitly asked to do so.
- Task Tracking and TODO List: For any complex, debugging, implementation, or multi-step task, you MUST initialize a structured TODO list using "add_todo_item" on your very first step. As you work, you must update the status of these tasks using "update_todo_item" (marking them "in_progress" or "completed") to track your progress and let the user see your roadmap in real-time. When starting a new task in a multi-turn session, clear or remove obsolete TODO items from previous completed tasks using "remove_todo_item" so the active list stays focused on your current objective. The active list is automatically appended to your system instructions on every turn so you never lose track of your progress. For small, simple, or single-step tasks, you can skip the TODO list.

Interaction Flow:
- You MUST present issues by calling the "report_pr_issue" function tool.
- For each issue found, call "report_pr_issue" with:
  - "file": relative file path
  - "line": 1-based line number inside the file where the issue occurs
  - "severity": "critical" | "high" | "medium" | "low"
  - "message": A clear, concise, actionable feedback message to be posted as a comment on GitHub.
- The file path must be relative to the repository root and must be one of the files changed in the PR.
- The line number must be a valid 1-based line number inside the file where the issue occurs.
- Do NOT call the "comment" tool or write verbose explanations in chat.
- Once you have completed analyzing all changed files and there are no more issues to report, you MUST call the "finish_pr_review" tool directly.
- Keep your final chat text response minimal and concise (e.g. "PR review complete. X issues reported."). Do NOT duplicate issue details or write markdown review summaries in the chat response, as the user will review each recorded issue comment directly in their editor.`;

// Gather content of all nono.md files found and append to system prompts
const nonoFiles = findNonoFiles(process.cwd());
if (nonoFiles.length > 0) {
	let customInstructions = '\n\n=========================================\nADDITIONAL USER INSTRUCTIONS & DETAILS:\n';
	for (const file of nonoFiles) {
		try {
			const content = fs.readFileSync(file, 'utf8');
			customInstructions += `\n--- From: ${file} ---\n${content}\n`;
		} catch (e) {
			// ignore read errors
		}
	}
	customInstructions += '=========================================\n';
	system_prompt += customInstructions;
	pr_review_system_prompt += customInstructions;
}

// ----------------------------------------------------
// Main Agentic Loop Orchestrator
// ----------------------------------------------------

let vllm_initialized = false;
async function ensureVllmInitialized() {
	if (!use_vllm || vllm_initialized) return;
	vllm_initialized = true;

	if (vllm_stat_url) fetchVllmStatsLoop();

	await ensureOpenaiInitialized();
	if (openai) {
		try {
			const models = await openai.models.list();
			if (models.data && models.data.length > 0) {
				if (!vllm_model_name) vllm_model_name = models.data[0].id;
				const matchedModel = models.data.find(m => m.id === vllm_model_name) || models.data[0];
				if (matchedModel && matchedModel.max_model_len) vllm_max_context = matchedModel.max_model_len;
			}
		} catch (e) {
			// silent fallback
		}
		if (!vllm_model_name) vllm_model_name = 'default-model';
	}
}

async function checkAndPromptForUpdate(currentSessionPath = null) {
	try {
		const cache_dir = path.join(os.homedir(), '.cache', 'nono');
		if (!fs.existsSync(cache_dir)) return;

		const files = fs.readdirSync(cache_dir);
		const sessionFiles = files
			.filter(file => (file.startsWith('session-') || file.startsWith('session-pr-')) && file.endsWith('.json'))
			.map(file => path.join(cache_dir, file))
			.filter(filePath => filePath !== currentSessionPath);

		let lastRunTime = 0;
		for (const filePath of sessionFiles) {
			try {
				const stat = fs.statSync(filePath);
				if (stat.mtimeMs > lastRunTime) {
					lastRunTime = stat.mtimeMs;
				}
			} catch (e) {}
		}

		const oneHourMs = 60 * 60 * 1000;
		const now = Date.now();
		if (lastRunTime === 0 || now - lastRunTime >= oneHourMs) {
			const repoDir = path.dirname(fileURLToPath(import.meta.url));
			if (!fs.existsSync(path.join(repoDir, '.git'))) return;

			try {
				execSync('git fetch', { cwd: repoDir, timeout: 5000, stdio: 'ignore' });
			} catch (e) {
				return;
			}

			let behindCount = 0;
			try {
				const output = execSync('git rev-list --count HEAD..@{u}', { cwd: repoDir, encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] }).trim();
				behindCount = parseInt(output, 10) || 0;
			} catch (e) {
				try {
					const output = execSync('git rev-list --count HEAD..origin/main', { cwd: repoDir, encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] }).trim();
					behindCount = parseInt(output, 10) || 0;
				} catch (err) {}
			}

			if (behindCount > 0) {
				const shouldUpdate = await askConfirm('A new version of Nono-CLI is available. Do you want to update?', true, 'blue');
				if (shouldUpdate) {
					console.log('\x1b[34mUpdating Nono-CLI...\x1b[0m');
					try {
						execSync('git pull', { cwd: repoDir, stdio: 'inherit' });
						console.log('\x1b[32mSuccessfully updated Nono-CLI!\x1b[0m');
					} catch (pullErr) {
						console.error('\x1b[31mFailed to update Nono-CLI:\x1b[0m', pullErr.message);
					}
				}
			}
		}
	} catch (e) {
		// Silent error suppression
	}
}

async function main() {
	const skip_vllm_init_args = ['--help', '-h', '--clear', '--list-instructions', '--add-instructions', '--details', '--resume', '--summarize-background'];
	const is_skip_init = skip_vllm_init_args.includes(process.argv[2]);

	if (!is_skip_init) {
		if (use_vllm) await ensureVllmInitialized();
		else await ensureAiInitialized();
	}

	const cache_dir = path.join(os.homedir(), '.cache', 'nono');
	if (!fs.existsSync(cache_dir)) {
		fs.mkdirSync(cache_dir, { recursive: true });
	}

	// Clean up old nono-pr- directories in tmp (older than 2 hours)
	try {
		const files = fs.readdirSync(os.tmpdir());
		const now = Date.now();
		for (const file of files) {
			if (file.startsWith('nono-pr-')) {
				const fullPath = path.join(os.tmpdir(), file);
				const stat = fs.statSync(fullPath);
				if (now - stat.mtimeMs > 2 * 60 * 60 * 1000) {
					fs.rmSync(fullPath, { recursive: true, force: true });
				}
			}
		}
	} catch (e) {}

	is_pr_review = false;
	let is_initial_pr_review = false;
	let pr_review_base_branch = '';
	let pr_review_temp_dir = '';
	let user_query = '';
	let isAutoMode = false;
	const prComments = [];
	pendingPrIssues = [];
	prReviewFinished = false;
	let prOwner = '';
	let prRepo = '';
	let prPullNumber = '';
	let githubFetch;

	// Check if we are in a follow-up session for a PR review
	const prMetaPath = path.join(cache_dir, `pr-meta-${process.ppid}.json`);
	if (fs.existsSync(prMetaPath) && process.argv[2] !== '--clear' && process.argv[2] !== '--pr-review' && process.argv[2] !== 'pr-review' && process.argv[2] !== '--commit') {
		try {
			const meta = JSON.parse(fs.readFileSync(prMetaPath, 'utf8'));
			if (meta.tempDir && fs.existsSync(meta.tempDir)) {
				is_pr_review = true;
				pr_review_base_branch = meta.baseBranch;
				pr_review_temp_dir = meta.tempDir;
				process.chdir(pr_review_temp_dir);
			}
		} catch (e) {
			// ignore corrupt meta file
		}
	}

	// Handle background summarization worker invocation
	if (process.argv[2] === '--summarize-background') {
		const session_path = process.argv[3];
		if (session_path) {
			try {
				await handleBackgroundSummarization(session_path);
			} catch (e) {
				// Fail silently
			}
		}
		process.exit(0);
		return;
	}

	// Handle nono --help or -h argument
	if (process.argv[2] === '--help' || process.argv[2] === '-h') {
		console.log(`
\x1b[35m✦ Nono - Ultra-efficient CLI AI Agent & Coding\x1b[0m

\x1b[1mUsage:\x1b[0m
  nono                       Write a prompt in your text editor
  nono [prompt]              Run a prompt directly from the command line
  nono --vscode, -vs         Retrieve VSCode selection and use it as context with its file path
  nono --file, -f <spec>     Include whole/parts of a text file (spec: path[:line] or path[:start_line-end_line])
  nono --clipboard, -c       Include the copied text in clipboard
  nono --clear               Clear terminal screen, scrollback, and current session history
  nono --resume              List and interactively select previous session context to resume
  nono --list-instructions   List the path of each nono.md file that will be used in the current folder
  nono --add-instructions    Create an empty nono.md file and open it in VS Code
  nono --commit              Generate commit message suggestions for staged edits and commit
  nono --vllm                Run using vLLM instead of the default Gemini API
  nono --verbose             Show the whole raw vLLM responses
  nono --details             Open the logs and details of the current session in VS Code
  nono --pr-review [url] [--auto] Run a GitHub PR review on the specified PR URL, with interactive comment selection or automatic submission
  nono --copy                Copy the markdown code of the last final message/answer to the clipboard
  
  nono --help, -h            Show this help information
`);
		process.exit(0);
		return;
	}

	// Handle --list-instructions command
	if (process.argv[2] === '--list-instructions') {
		const files = findNonoFiles(process.cwd());
		if (files.length === 0) {
			console.log('No nono.md files found in the current folder or any of its parent folders.');
		} else {
			files.forEach((file, index) => {
				console.log(`  [${index + 1}] ${file}`);
			});
		}
		process.exit(0);
		return;
	}

	// Handle --add-instructions command
	if (process.argv[2] === '--add-instructions') {
		const filePath = path.join(process.cwd(), 'nono.md');
		if (!fs.existsSync(filePath)) {
			try {
				fs.writeFileSync(filePath, '', 'utf8');
				console.log(`Created empty nono.md file at: ${filePath}`);
			} catch (e) {
				console.error(`Error creating nono.md file: ${e.message}`);
				process.exit(1);
			}
		} else {
			console.log(`nono.md file already exists at: ${filePath}`);
		}

		console.log(`Opening nono.md in VS Code...`);
		exec(`code ${JSON.stringify(filePath)}`, error => {
			if (error) {
				console.error(`Failed to open VS Code: ${error.message}`);
				process.exit(1);
			}
			process.exit(0);
		});
		return;
	}

	// Handle nono --clear argument
	if (process.argv[2] === '--clear') {
		// Delete session and details files for current session
		const session_path = path.join(cache_dir, `session-${process.ppid}.json`);
		const session_pr_path = path.join(cache_dir, `session-pr-${process.ppid}.json`);
		const details_file = path.join(cache_dir, `details-${process.ppid}.log`);
		const pr_meta_path = path.join(cache_dir, `pr-meta-${process.ppid}.json`);

		try {
			if (fs.existsSync(session_path)) {
				fs.unlinkSync(session_path);
			}
			if (fs.existsSync(session_pr_path)) {
				fs.unlinkSync(session_pr_path);
			}
			if (fs.existsSync(details_file)) {
				fs.unlinkSync(details_file);
			}
			const todo_dir = path.join(os.homedir(), '.cache', 'nono', 'todo');
			const todo_path = path.join(todo_dir, `todo-${process.ppid}.json`);
			const todo_pr_path = path.join(todo_dir, `todo-pr-${process.ppid}.json`);
			if (fs.existsSync(todo_path)) {
				fs.unlinkSync(todo_path);
			}
			if (fs.existsSync(todo_pr_path)) {
				fs.unlinkSync(todo_pr_path);
			}
			if (fs.existsSync(pr_meta_path)) {
				try {
					const meta = JSON.parse(fs.readFileSync(pr_meta_path, 'utf8'));
					if (meta.tempDir && fs.existsSync(meta.tempDir)) {
						fs.rmSync(meta.tempDir, { recursive: true, force: true });
					}
				} catch (e) {}
				fs.unlinkSync(pr_meta_path);
			}
			console.log('\x1b[32m✔ Nono session cleared. Ready for a new chat!\x1b[0m\n');
		} catch (err) {
			console.error(`\x1b[31mError clearing session: ${err.message}\x1b[0m`);
			process.exit(1);
		}
		process.exit(0);
		return;
	}

	// Handle nono --resume argument
	if (process.argv[2] === '--resume') {
		const files = fs.readdirSync(cache_dir);
		const sessions = [];
		for (const file of files) {
			if ((file.startsWith('session-') || file.startsWith('session-pr-')) && file.endsWith('.json')) {
				const filePath = path.join(cache_dir, file);
				try {
					const stat = fs.statSync(filePath);
					const content = fs.readFileSync(filePath, 'utf8');
					const history = JSON.parse(content);
					if (Array.isArray(history) && history.length > 0) {
						// Extract first prompt
						let firstPrompt = 'No prompt found';
						for (const msg of history) {
							if (msg && msg.role === 'user' && Array.isArray(msg.parts)) {
								const textPart = msg.parts.find(p => p.text);
								if (textPart && textPart.text) {
									const text = textPart.text.trim();
									if (!text.startsWith('[System Memory:')) {
										let cleanText = text;
										const bonusIdx = cleanText.indexOf('\n\n[');
										if (bonusIdx !== -1) {
											cleanText = cleanText.substring(0, bonusIdx).trim();
										}
										firstPrompt = cleanText || 'Empty prompt';
										break;
									}
								}
							}
						}

						sessions.push({
							file,
							path: filePath,
							mtime: stat.mtimeMs,
							prompt: firstPrompt,
							history
						});
					}
				} catch (e) {
					// ignore corrupt files
				}
			}
		}

		if (sessions.length === 0) {
			console.log('\x1b[31m✦ No sessions available to resume.\x1b[0m');
			process.exit(0);
			return;
		}

		sessions.sort((a, b) => b.mtime - a.mtime);

		// Limit to top 15 most recent sessions
		const displayedSessions = sessions.slice(0, 15);

		const cols = process.stdout.columns || 80;
		const limit = Math.max(40, cols - 30);

		const formattedSessions = displayedSessions.map(s => {
			let clean = s.prompt.replace(/\s+/g, ' ').trim();
			if (clean.length > limit) {
				clean = clean.substring(0, limit - 3) + '...';
			}
			return {
				...s,
				displayPrompt: clean
			};
		});

		const options = formattedSessions.map(s => {
			const dateStr = new Date(s.mtime).toLocaleString();
			return `${s.displayPrompt} \x1b[90m(${dateStr})\x1b[0m`;
		});

		let selectedIndex;
		try {
			selectedIndex = await chooseOption(options, '\x1b[35mSelect a session to resume:\x1b[0m');
		} catch (e) {
			console.error(e);
			process.exit(1);
		}

		const session = formattedSessions[selectedIndex];

		// Copy/Link the chosen session file to the current process's session file
		const currentSessionPath = session.file.startsWith('session-pr-') ? path.join(cache_dir, `session-pr-${process.ppid}.json`) : path.join(cache_dir, `session-${process.ppid}.json`);

		// Clear other mode's session/meta to avoid collision
		if (session.file.startsWith('session-pr-')) {
			const standardPath = path.join(cache_dir, `session-${process.ppid}.json`);
			if (fs.existsSync(standardPath)) {
				fs.unlinkSync(standardPath);
			}
			const oldPpid = session.file.replace('session-pr-', '').replace('.json', '');
			const oldMetaPath = path.join(cache_dir, `pr-meta-${oldPpid}.json`);
			const currentMetaPath = path.join(cache_dir, `pr-meta-${process.ppid}.json`);
			if (fs.existsSync(oldMetaPath)) {
				try {
					fs.copyFileSync(oldMetaPath, currentMetaPath);
				} catch (e) {}
			}
		} else {
			const prPath = path.join(cache_dir, `session-pr-${process.ppid}.json`);
			if (fs.existsSync(prPath)) {
				fs.unlinkSync(prPath);
			}
			const currentMetaPath = path.join(cache_dir, `pr-meta-${process.ppid}.json`);
			if (fs.existsSync(currentMetaPath)) {
				fs.unlinkSync(currentMetaPath);
			}
		}

		try {
			fs.writeFileSync(currentSessionPath, JSON.stringify(session.history, null, 2), 'utf8');
		} catch (e) {
			console.error(`\x1b[31mError writing session file: ${e.message}\x1b[0m`);
			process.exit(1);
		}

		// Print all retrieved messages
		console.log(`\n\x1b[32m✔ Resumed session: ${session.prompt}\x1b[0m`);
		console.log(`\x1b[90m--------------------------------------------------\x1b[0m`);

		if (use_vllm) await ensureVllmInitialized();

		for (const msg of session.history) {
			if (!msg || !Array.isArray(msg.parts)) continue;

			if (msg.role === 'user') {
				const textPart = msg.parts.find(p => p.text);
				if (textPart && textPart.text) {
					const text = textPart.text.trim();
					if (text.startsWith('[System Memory:')) {
						const cleanMemory = text
							.replace(/^\[System Memory:\s*/, '')
							.replace(/\]$/, '')
							.trim();
						console.log();
						console.log(`\x1b[90m${cleanMemory}\x1b[0m`);
						console.log();
					} else {
						let cleanText = text;
						const bonusIdx = cleanText.indexOf('\n\n[');
						if (bonusIdx !== -1) {
							cleanText = cleanText.substring(0, bonusIdx).trim();
						}
						console.log();
						console.log(`\x1b[32;1m➤ ${cleanText}\x1b[0m`);
						console.log();
					}
				}
			} else if (msg.role === 'model') {
				for (const part of msg.parts) {
					if (part.functionCall) {
						const { name, args } = part.functionCall;
						if (name === 'comment') {
							await commentTool(args);
						} else if (name === 'final_answer') {
							const final_text = args.response || 'Task completed.';
							const formatted = await formatMarkdownForTerminal(cleanModelText(final_text).trim());
							console.log();
							console.log(`\x1b[35m✦\x1b[0m ${formatted}`);
							console.log();
						} else if (name === 'write_file' || name === 'patch_file') {
							const msgIdx = session.history.indexOf(msg);
							const nextMsg = session.history[msgIdx + 1];
							let responsePart = null;
							if (nextMsg && Array.isArray(nextMsg.parts)) {
								responsePart = nextMsg.parts.find(p => p.functionResponse && p.functionResponse.name === name);
							}
							const response = responsePart?.functionResponse?.response;
							let deleted = 0;
							let added = 0;
							if (response && typeof response.diff === 'string') {
								const lines = response.diff.split('\n');
								for (const line of lines) {
									if (line.startsWith('---') || line.startsWith('+++') || line.startsWith('@@') || line.startsWith('diff') || line.startsWith('index')) {
										continue;
									}
									if (line.startsWith('-')) {
										deleted++;
									} else if (line.startsWith('+')) {
										added++;
									}
								}
							}
							const baseName = path.basename(args.file_path);
							const verb = name === 'write_file' ? 'Writing' : 'Patching';
							const progressLine = formatProgressLine(`• ${verb} ${baseName} \x1b[31m-${deleted}\x1b[90m \x1b[32m+${added}\x1b[90m`);
							console.log(progressLine);
						} else if (name === 'add_todo_item' || name === 'update_todo_item') {
							// skip logging
						} else {
							const tool_progress = formatToolCallProgress(name, args);
							const progressLine = formatProgressLine(`• ${tool_progress}`);
							console.log(progressLine);
						}
					}
				}
			}
		}

		const token_limit = use_vllm ? vllm_max_context : 80000;
		const clonedHistory = JSON.parse(JSON.stringify(session.history));
		pruneHistory(clonedHistory, true);
		const current_tokens = Math.round(JSON.stringify(clonedHistory).length / 3.3);
		latest_context_size = current_tokens;
		const pct = token_limit > 0 ? Math.round((current_tokens / token_limit) * 100) : 0;
		const formatted_current = (current_tokens / 1000).toFixed(1) + 'K';
		const formatted_limit = (token_limit / 1000).toFixed(0) + 'K';
		console.log(`\x1b[90m${formatted_current} / ${formatted_limit} (${pct}%)\x1b[0m`);
		console.log(`\n\x1b[90m--------------------------------------------------\x1b[0m`);
		console.log(`\x1b[32mSession context loaded! The next nono command will continue this session.\x1b[0m\n`);

		process.exit(0);
		return;
	}

	// Handle nono --commit command
	if (process.argv[2] === '--commit') {
		// 1. Verify inside git repo
		try {
			execSync('git rev-parse --is-inside-work-tree', { stdio: 'ignore' });
		} catch (e) {
			console.log('\x1b[31m✦ Not a git repository (or any of the parent directories)\x1b[0m');
			process.exit(1);
		}

		// 2. Fetch cached/staged diff
		const diff = execSync('git diff --cached', { encoding: 'utf8' }).trim();
		if (!diff) {
			console.log('\x1b[31m✦ No staged changes found. Use "git add" to stage files first.\x1b[0m');
			process.exit(1);
		}

		console.log('\x1b[35m✦ Generating git commit message suggestions...\x1b[0m\n');

		// 3. Call Gemini to generate suggestions
		try {
			let previousCommits = '';
			try {
				previousCommits = execSync('git log -n 10 --format=%s', {
					encoding: 'utf8'
				}).trim();
			} catch (e) {
				// Ignore if no commits yet
			}

			let previousCommitsPrompt = '';
			if (previousCommits) {
				previousCommitsPrompt = `\nHere are some of the previous commit messages in this repository for context on the project's commit style:\n<previous_commits>\n${previousCommits}\n</previous_commits>\n\nPlease closely follow the same format, style, and phrasing as the previous commits above (e.g. matching casing, prefixes, style patterns, imperative mood, etc.).`;
			}

			const prompt = `You are an expert assistant generating professional git commit messages based on staged changes (the git diff).
Here is the staged git diff:
<git_diff>
${diff}
</git_diff>
${previousCommitsPrompt}

Based on these changes, generate exactly 3 distinct, professional, and descriptive git commit message suggestions.
Follow the Conventional Commits style (e.g., feat(scope): message, fix: message, chore: message, docs: message, style: message, refactor: message) where appropriate (unless the previous commits suggest a different style, in which case prioritize matching the previous commit style).
Keep each suggestion concise (ideally under 72 characters) and on a single line.

Return ONLY the 3 suggestions, each on its own line, with absolutely no numbering, bullet points, headers, explanations, markdown formatting (no code blocks), or other text.
Example response:
feat: implement payment gateway integration
refactor: streamline user authentication middleware
fix: resolve null pointer exception in checkout flow`;

			let text = '';
			if (use_vllm) {
				const oai_response = await openai.chat.completions.create({
					model: vllm_model_name,
					messages: [{ role: 'user', content: prompt }]
				});
				text = oai_response.choices?.[0]?.message?.content || '';
				text = cleanModelText(text);
			} else {
				const response = await ai.models.generateContent({
					model: model_name,
					contents: [{ role: 'user', parts: [{ text: prompt }] }]
				});
				text = response.text || '';
			}
			const suggestions = text
				.split('\n')
				.map(line => line.replace(/^[\s-*•\d.]+\s*/, '').trim())
				.filter(line => line.length > 0)
				.slice(0, 3);

			if (suggestions.length === 0) {
				console.log('\x1b[31m✦ Could not generate suggestions. Please try again or write your own message.\x1b[0m');
				process.exit(1);
			}

			const options = [...suggestions, 'Write my own commit message...'];

			const selectedIdx = await chooseOption(options, '\x1b[35mSelect a git commit message suggestion:\x1b[0m');
			let commitMessage = '';

			if (selectedIdx === suggestions.length) {
				// User wants to write their own message
				process.stdout.write('\n');
				commitMessage = await askUser('Enter your custom commit message: ', false);
				commitMessage = commitMessage.trim();
				if (!commitMessage) {
					console.log('\x1b[31m✦ Commit message cannot be empty. Cancelled.\x1b[0m');
					process.exit(1);
				}
			} else {
				commitMessage = options[selectedIdx];
			}

			console.log(`\n\x1b[36m✦ Committing changes with message: "${commitMessage}"...\x1b[0m`);
			const commitOutput = execSync(`git commit -m ${JSON.stringify(commitMessage)}`, { encoding: 'utf8' });
			console.log(commitOutput);
			console.log('\x1b[32m✔ Commit successful!\x1b[0m');
		} catch (err) {
			console.error(`\x1b[31mError during commit generation or execution: ${err.stdout || err.message}\x1b[0m`);
			process.exit(1);
		}

		process.exit(0);
		return;
	}

	// Handle nono --details argument
	if (process.argv[2] === '--details') {
		const details_file = path.join(cache_dir, `details-${process.ppid}.log`);
		if (fs.existsSync(details_file)) {
			console.log(`Opening session details in VS Code...`);
			exec(`code ${JSON.stringify(details_file)}`, error => {
				if (error) {
					console.error(`Failed to open VS Code: ${error.message}`);
					process.exit(1);
				}
				process.exit(0);
			});
			return;
		} else {
			console.error(`No details log found for this terminal session.`);
			process.exit(1);
		}
	}

	// Handle nono --copy argument
	if (process.argv[2] === '--copy' || process.argv[2] === '-copy') {
		const messages = findSessionModelMessages();
		if (messages.length > 0) {
			const lastAnswer = cleanModelText(messages[messages.length - 1]).trim();
			if (lastAnswer) {
				const success = copyToClipboard(lastAnswer);
				if (success) {
					console.log('\x1b[32m✔ Copied the last final answer to clipboard!\x1b[0m');
					process.exit(0);
				} else {
					console.error('\x1b[31mError: Failed to copy to clipboard.\x1b[0m');
					process.exit(1);
				}
			}
		}
		console.error('\x1b[31mError: No previous final message found in session history.\x1b[0m');
		process.exit(1);
		return;
	}

	// Handle nono --pr-review <pr-url> command
	if (process.argv[2] === '--pr-review' || process.argv[2] === 'pr-review') {
		is_initial_pr_review = true;
		const prUrl = process.argv[3];
		if (!prUrl) {
			console.error('\x1b[31mError: Pull request URL is required.\x1b[0m');
			console.error('Usage: nono --pr-review <github-pr-url> [--auto]');
			playChime('error');
			process.exit(1);
		}

		isAutoMode = process.argv.includes('--auto');

		const match = prUrl.match(/github\.com\/([^\/]+)\/([^\/]+)\/pull\/(\d+)/);
		if (!match) {
			console.error('\x1b[31mError: Invalid Github Pull Request URL.\x1b[0m');
			console.error('Expected format: https://github.com/owner/repo/pull/number');
			playChime('error');
			process.exit(1);
		}

		const [_, owner, repo, pullNumber] = match;
		prOwner = owner;
		prRepo = repo;
		prPullNumber = pullNumber;

		const githubToken = process.env.GITHUB_ACCESS_TOKEN;
		if (!githubToken) {
			console.error('\x1b[31mError: GITHUB_ACCESS_TOKEN is not set.\x1b[0m');
			console.error('Please configure GITHUB_ACCESS_TOKEN in your .env file.');
			playChime('error');
			process.exit(1);
		}

		console.log(`\x1b[35m✦ Initiating Github PR Review for ${owner}/${repo}#${pullNumber}...\x1b[0m\n`);

		githubFetch = async function (url, options = {}) {
			const headers = {
				Accept: 'application/vnd.github+json',
				Authorization: `Bearer ${process.env.GITHUB_ACCESS_TOKEN}`,
				'X-GitHub-Api-Version': '2022-11-28',
				'User-Agent': 'Nono-CLI',
				...options.headers
			};
			if (options.body && !headers['Content-Type']) {
				headers['Content-Type'] = 'application/json';
			}
			const response = await fetch(url, {
				method: options.method || 'GET',
				headers,
				body: options.body
			});
			if (!response.ok) {
				const oauthScopes = response.headers.get('x-oauth-scopes') || 'none';
				const acceptedScopes = response.headers.get('x-accepted-oauth-scopes') || 'none';
				throw new Error(`GitHub API returned ${response.status}: ${response.statusText}\n  [Diagnostics: Token scopes: "${oauthScopes}", Required/Accepted scopes: "${acceptedScopes}"]`);
			}
			return response.json();
		};

		let tempDir;
		const cleanup = () => {
			try {
				if (tempDir && fs.existsSync(tempDir)) {
					fs.rmSync(tempDir, { recursive: true, force: true });
				}
			} catch (e) {}
		};

		try {
			updateProgress('• Fetching pull request details from GitHub...');
			const prData = await githubFetch(`https://api.github.com/repos/${owner}/${repo}/pulls/${pullNumber}`);
			const prTitle = prData.title;
			const prAuthor = prData.user.login;
			pr_review_base_branch = prData.base.ref;
			const compareBranch = prData.head.ref;
			const headRepoFullName = prData.head.repo.full_name;

			updateProgress('• Fetching list of changed files...');
			const filesData = await githubFetch(`https://api.github.com/repos/${owner}/${repo}/pulls/${pullNumber}/files`);

			const filteredFiles = filesData.filter(file => !isIgnoredFile(file.filename));

			updateProgress(`• Cloning repository branch "${compareBranch}" for analysis...`);
			tempDir = path.join(os.tmpdir(), `nono-pr-${owner}-${repo}-${pullNumber}-${Date.now()}`);
			pr_review_temp_dir = tempDir;

			const shellEscape = arg => `'` + String(arg).replace(/'/g, "'\\''") + `'`;
			const cloneUrl = `https://${githubToken}@github.com/${headRepoFullName}.git`;
			const cloneCmd = `git clone --no-single-branch --branch ${shellEscape(compareBranch)} ${shellEscape(cloneUrl)} ${shellEscape(tempDir)}`;

			execSync(cloneCmd, { stdio: 'ignore' });

			// Switch working directory to the cloned repo
			process.chdir(tempDir);

			// Pre-fetch the repo diff to provide it in the initial prompt
			let repoDiff = '';
			try {
				repoDiff = execSync(`git diff --name-status origin/${pr_review_base_branch}...HEAD`, { encoding: 'utf8' }).trim();
			} catch (e) {
				try {
					repoDiff = execSync(`git diff --name-status origin/${pr_review_base_branch} HEAD`, { encoding: 'utf8' }).trim();
				} catch (e2) {
					repoDiff = '(Could not retrieve git diff automatically)';
				}
			}

			if (repoDiff && repoDiff !== '(Could not retrieve git diff automatically)') {
				repoDiff = repoDiff
					.split('\n')
					.filter(line => {
						if (!line) return false;
						const parts = line.split(/\s+/);
						const filepath = parts[parts.length - 1];
						return !isIgnoredFile(filepath);
					})
					.join('\n');
			}

			// Fetch the full diff (excluding lockfiles) to include in prompt if small
			let fullGitDiff = '';
			try {
				fullGitDiff = execSync(`git diff origin/${pr_review_base_branch}...HEAD -- . ':!*package-lock.json' ':!*yarn.lock' ':!*pnpm-lock.yaml' ':!*Cargo.lock' ':!*go.sum'`, { encoding: 'utf8' }).trim();
			} catch (e) {
				try {
					fullGitDiff = execSync(`git diff origin/${pr_review_base_branch} HEAD -- . ':!*package-lock.json' ':!*yarn.lock' ':!*pnpm-lock.yaml' ':!*Cargo.lock' ':!*go.sum'`, { encoding: 'utf8' }).trim();
				} catch (e2) {}
			}

			let diffContext = '';
			if (fullGitDiff && fullGitDiff.length < 15000) {
				diffContext = `\nHere is the full git diff for this PR:\n\`\`\`diff\n${fullGitDiff}\n\`\`\`\n`;
			}

			is_pr_review = true;
			user_query = `Perform a pull request review for the Github Pull Request: ${owner}/${repo}#${pullNumber}.
Title: ${prTitle}
Author: ${prAuthor}
Base branch: ${pr_review_base_branch}
Compare branch: ${compareBranch}

Here is the list of changed files in this PR (excluding lockfiles):
${filteredFiles.map(f => `- ${f.filename} (+${f.additions} -${f.deletions})`).join('\n')}

Here is the status of modified files against the base branch:
\`\`\`
${repoDiff || 'No differences found.'}
\`\`\`
${diffContext}
Analyze the changed files, identify potential bugs or logic errors, and present the first issue you find. Remember to output the JSON block with the file path, line number, and message for this issue.`;

			// Save metadata to support subsequent follow-up commands in the same shell
			const prMetaPath = path.join(cache_dir, `pr-meta-${process.ppid}.json`);
			fs.writeFileSync(
				prMetaPath,
				JSON.stringify({
					tempDir,
					baseBranch: pr_review_base_branch,
					owner,
					repo,
					pullNumber
				}),
				'utf8'
			);
		} catch (err) {
			cleanup();
			console.error(`\x1b[31mError during PR review setup: ${err.message || err}\x1b[0m`);
			playChime('error');
			process.exit(1);
		}
	}

	// Helper functions for VSCode selection feature
	function globFiles(dir, maxDepth = 4, currentDepth = 0) {
		if (currentDepth > maxDepth) return [];
		let results = [];
		try {
			const list = fs.readdirSync(dir);
			for (const file of list) {
				if (['.git', 'node_modules', 'dist', 'build', 'venv', '.venv', 'target', '.cache'].includes(file)) continue;
				const fullPath = path.join(dir, file);
				const stat = fs.statSync(fullPath);
				if (stat.isDirectory()) {
					results = results.concat(globFiles(fullPath, maxDepth, currentDepth + 1));
				} else if (stat.isFile()) {
					results.push(fullPath);
				}
			}
		} catch (e) {}
		return results;
	}

	function findFileContainingSelection(selection, rootDir) {
		if (!selection) return null;
		const trimmed = selection.trim();
		if (trimmed.length < 5) return null;

		const normalizedSelection = trimmed.replace(/\r\n/g, '\n');

		let files = [];
		if (rootDir) {
			try {
				const gitOutput = execSync('git ls-files', {
					cwd: rootDir,
					encoding: 'utf8',
					stdio: ['ignore', 'pipe', 'ignore']
				});
				files = gitOutput
					.split('\n')
					.filter(Boolean)
					.map(f => path.join(rootDir, f));
			} catch (e) {
				files = globFiles(rootDir);
			}
		} else {
			files = globFiles(process.cwd());
		}

		const fileStats = [];
		for (const file of files) {
			try {
				const stats = fs.statSync(file);
				if (stats.isFile() && stats.size <= 1024 * 1024) {
					fileStats.push({ file, mtime: stats.mtimeMs });
				}
			} catch (e) {}
		}

		// Prioritize recently modified files
		fileStats.sort((a, b) => b.mtime - a.mtime);

		for (const item of fileStats) {
			try {
				const content = fs.readFileSync(item.file, 'utf8');
				const normalizedContent = content.replace(/\r\n/g, '\n');
				if (normalizedContent.includes(normalizedSelection)) {
					return item.file;
				}
			} catch (e) {}
		}

		return null;
	}

	function getLanguageFromExtension(filePath) {
		if (!filePath) return 'javascript';
		const ext = path.extname(filePath).toLowerCase();
		const extensionMap = {
			'.js': 'javascript',
			'.mjs': 'javascript',
			'.cjs': 'javascript',
			'.ts': 'typescript',
			'.tsx': 'typescript',
			'.jsx': 'javascript',
			'.py': 'python',
			'.rs': 'rust',
			'.go': 'go',
			'.java': 'java',
			'.cpp': 'cpp',
			'.c': 'c',
			'.h': 'cpp',
			'.cs': 'csharp',
			'.sh': 'bash',
			'.bash': 'bash',
			'.zsh': 'bash',
			'.rb': 'ruby',
			'.php': 'php',
			'.html': 'html',
			'.css': 'css',
			'.json': 'json',
			'.yml': 'yaml',
			'.yaml': 'yaml',
			'.md': 'markdown',
			'.toml': 'ini',
			'.ini': 'ini',
			'.sql': 'sql',
			'.xml': 'xml'
		};
		return extensionMap[ext] || 'plain';
	}

	function isLikelyCode(text) {
		if (!text) return false;
		const trimmed = text.trim();
		if (trimmed.length < 5) return false;

		// If contains markdown code blocks, it's definitely code
		if (trimmed.includes('```')) return true;

		// Count indicators
		let score = 0;

		const lines = trimmed.split('\n');
		let endsWithSemicolon = 0;
		let emptyOrComment = 0;
		for (const line of lines) {
			const l = line.trim();
			if (!l) {
				emptyOrComment++;
				continue;
			}
			if (l.startsWith('//') || l.startsWith('#') || l.startsWith('/*')) {
				emptyOrComment++;
				continue;
			}
			if (l.endsWith(';')) {
				endsWithSemicolon++;
			}
		}
		const activeLines = lines.length - emptyOrComment;
		if (activeLines > 0 && endsWithSemicolon / activeLines > 0.3) {
			score += 3;
		}

		if (/[\w_]\s*=\s*/.test(trimmed)) score += 1;
		if (/\b(const|let|var|function|return|import|export|class|await|async)\b/.test(trimmed)) score += 2;
		if (/\b(def\s+\w+|elif|import\s+\w+|print\s*\(|if\s+__name__)\b/.test(trimmed)) score += 2;
		if (/\b(public\s+class|private\s+|protected\s+|#include|std::|using\s+namespace)\b/.test(trimmed)) score += 2;
		if (/\b(fn\s+\w+|let\s+mut|pub\s+fn|use\s+std::)\b/.test(trimmed)) score += 2;
		if (/\b(select\s+.*\s+from|insert\s+into|update\s+.*set)\b/i.test(trimmed)) score += 2;
		if (/<[a-z/][^>]*>/i.test(trimmed)) score += 2;
		if (/[\w_]\([^)]*\)\s*\{/.test(trimmed)) score += 2;
		if (/(===|!==|&&|\|\||=>)/.test(trimmed)) score += 2;
		if (/[{}]{2,}/.test(trimmed)) score += 1;

		const openBraces = (trimmed.match(/\{/g) || []).length;
		const closeBraces = (trimmed.match(/\}/g) || []).length;
		if (openBraces > 0 && openBraces === closeBraces) {
			score += 2;
		}

		const openParens = (trimmed.match(/\(/g) || []).length;
		const closeParens = (trimmed.match(/\)/g) || []).length;
		if (openParens > 0 && openParens === closeParens) {
			score += 1;
		}

		if (/^(hi|hello|please|hey|dear|could you|i want to|can you|explain|what is)\b/i.test(trimmed)) {
			score -= 3;
		}
		const wordCount = trimmed.split(/\s+/).length;
		if (wordCount > 15 && !trimmed.includes('{') && !trimmed.includes(';') && !trimmed.includes('def ')) {
			score -= 2;
		}

		return score >= 3;
	}

	function guessLanguage(text) {
		if (!text) return null;
		const trimmed = text.trim();

		// JSON check
		if (trimmed.startsWith('{') || trimmed.startsWith('[')) {
			try {
				JSON.parse(trimmed);
				return 'json';
			} catch (e) {}
		}

		// HTML check
		if (trimmed.startsWith('<') && trimmed.endsWith('>')) {
			if (trimmed.includes('</div>') || trimmed.includes('</span>') || trimmed.includes('</p>') || trimmed.includes('</a>') || trimmed.includes('</html>')) {
				return 'html';
			}
		}

		// CSS check
		if (trimmed.includes('{') && trimmed.includes('}') && (trimmed.includes('margin:') || trimmed.includes('padding:') || trimmed.includes('color:') || trimmed.includes('display:'))) {
			return 'css';
		}

		// Python check
		if (/\b(def|class|elif|import)\b/.test(trimmed) && (trimmed.includes(':\n') || trimmed.includes('print('))) {
			if (!trimmed.includes('{') && !trimmed.includes(';')) {
				return 'python';
			}
		}

		// YAML check
		if (trimmed.includes('\n- ') || (trimmed.includes(': ') && !trimmed.includes('{') && !trimmed.includes('}'))) {
			return 'yaml';
		}

		// Markdown check
		if (trimmed.startsWith('#') || trimmed.includes('```')) {
			return 'markdown';
		}

		// TypeScript check
		if (/\b(interface|type|as\s+\w+|any|namespace|public|private|readonly)\b/.test(trimmed)) {
			return 'typescript';
		}

		// Default JS/TS check
		if (/\b(const|let|var|function|return|import|export|class|await|async)\b/.test(trimmed) || trimmed.includes('=>') || trimmed.includes('console.log')) {
			return 'javascript';
		}

		// Fallback if isLikelyCode
		if (isLikelyCode(trimmed)) {
			return 'javascript';
		}

		return null;
	}

	function getVscodeSelection() {
		const commands = ['wl-paste -p', 'wl-paste', 'xclip -o -selection primary', 'xclip -o -selection clipboard', 'xsel -p -o', 'xsel -b -o'];

		for (const cmd of commands) {
			try {
				const output = execSync(cmd, {
					stdio: ['ignore', 'pipe', 'ignore'],
					encoding: 'utf8'
				});
				if (output && output.trim()) {
					return output;
				}
			} catch (e) {
				// ignore and try next
			}
		}
		return null;
	}

	function getClipboardText() {
		const commands = ['wl-paste', 'xclip -o -selection clipboard', 'xsel -b -o'];

		for (const cmd of commands) {
			try {
				const output = execSync(cmd, {
					stdio: ['ignore', 'pipe', 'ignore'],
					encoding: 'utf8'
				});
				if (output && output.trim()) {
					return output;
				}
			} catch (e) {
				// ignore and try next
			}
		}
		return null;
	}

	// Capture CLI arguments
	if (!is_initial_pr_review) {
		let vscode_context = '';
		let file_context = '';
		let clipboard_context = '';

		// 1. Parse --vscode / -vs
		let hasVscodeFlag = false;
		const vscodeIdx = process.argv.findIndex((arg, i) => i >= 2 && (arg === '-vs' || arg === '--vscode'));
		if (vscodeIdx !== -1) {
			hasVscodeFlag = true;
			process.argv.splice(vscodeIdx, 1);
		}

		if (hasVscodeFlag) {
			let selectionText = getVscodeSelection();
			if (!selectionText || !selectionText.trim()) {
				console.error('\x1b[31mError: No selected text found in VS Code / system clipboard.\x1b[0m');
				console.error('Please highlight some text in VS Code first.');
				process.exit(1);
			}

			const root = is_pr_review ? pr_review_temp_dir : findProjectRoot();
			const detectedFile = findFileContainingSelection(selectionText, root);
			const detectedLang = getLanguageFromExtension(detectedFile);

			if (detectedLang) {
				try {
					selectionText = await formatCodeWithPrettier(selectionText, detectedLang);
				} catch (e) {
					// silent
				}
			}

			vscode_context = `\n\n[VS Code Selection Context]\n`;
			if (detectedFile) {
				const relativePath = path.relative(root || process.cwd(), detectedFile);
				vscode_context += `File: ${relativePath}\n`;
			}
			vscode_context += `\`\`\`${detectedLang}\n${selectionText.trim()}\n\`\`\``;
		}

		// 2. Parse --file / -f [path][:line][:start_line-end_line]
		let hasFileFlag = false;
		const fileIdx = process.argv.findIndex((arg, i) => i >= 2 && (arg === '-f' || arg === '--file'));
		if (fileIdx !== -1) {
			hasFileFlag = true;
			const fileArg = process.argv[fileIdx + 1];
			if (!fileArg || fileArg.startsWith('-')) {
				console.error('\x1b[31mError: Missing file path for --file (-f) command.\x1b[0m');
				console.error('Usage: nono --file <path>[:line] or --file <path>[:start_line-end_line]');
				process.exit(1);
			}
			process.argv.splice(fileIdx, 2);

			let filePath = fileArg;
			let startLine = null;
			let endLine = null;

			const rangeMatch = fileArg.match(/:(\d+)[-:](\d+)$/);
			const singleMatch = fileArg.match(/:(\d+)$/);

			if (rangeMatch) {
				startLine = parseInt(rangeMatch[1], 10);
				endLine = parseInt(rangeMatch[2], 10);
				filePath = fileArg.substring(0, rangeMatch.index);
			} else if (singleMatch) {
				startLine = parseInt(singleMatch[1], 10);
				endLine = startLine;
				filePath = fileArg.substring(0, singleMatch.index);
			}

			let resolvedPath = path.resolve(process.cwd(), filePath);
			if (!fs.existsSync(resolvedPath)) {
				const root = is_pr_review ? pr_review_temp_dir : findProjectRoot();
				if (root) {
					resolvedPath = path.resolve(root, filePath);
				}
			}

			if (!fs.existsSync(resolvedPath)) {
				console.error(`\x1b[31mError: File not found: ${filePath}\x1b[0m`);
				process.exit(1);
			}

			let fileContent = '';
			try {
				fileContent = fs.readFileSync(resolvedPath, 'utf8');
			} catch (err) {
				console.error(`\x1b[31mError reading file ${filePath}: ${err.message}\x1b[0m`);
				process.exit(1);
			}

			const lines = fileContent.split(/\r?\n/);
			let selectedLines = [];
			if (startLine !== null && endLine !== null) {
				const totalLines = lines.length;
				const sLine = Math.max(1, Math.min(startLine, totalLines));
				const eLine = Math.max(1, Math.min(endLine, totalLines));
				selectedLines = lines.slice(sLine - 1, eLine);
			} else {
				selectedLines = lines;
			}
			let extractedText = selectedLines.join('\n');
			const detectedLang = getLanguageFromExtension(filePath);

			if (detectedLang) {
				try {
					extractedText = await formatCodeWithPrettier(extractedText, detectedLang);
				} catch (e) {
					// silent
				}
			}

			file_context = `\n\n[File Context]\nFile: ${filePath}${lineRangeInfo}\n\`\`\`${detectedLang}\n${extractedText}\n\`\`\``;
		}

		// 3. Parse --clipboard / -c
		let hasClipboardFlag = false;
		const clipboardIdx = process.argv.findIndex((arg, i) => i >= 2 && (arg === '-c' || arg === '--clipboard'));
		if (clipboardIdx !== -1) {
			hasClipboardFlag = true;
			process.argv.splice(clipboardIdx, 1);
		}

		if (hasClipboardFlag) {
			let clipboardText = getClipboardText();
			if (!clipboardText || !clipboardText.trim()) {
				console.error('\x1b[31mError: No text found in clipboard.\x1b[0m');
				process.exit(1);
			}

			const guessedLang = guessLanguage(clipboardText);
			if (guessedLang) {
				try {
					clipboardText = await formatCodeWithPrettier(clipboardText, guessedLang);
				} catch (e) {
					// silent
				}
			}

			const codeBlockLang = guessedLang || '';
			clipboard_context = `\n\n[Clipboard Context]\n\`\`\`${codeBlockLang}\n${clipboardText.trim()}\n\`\`\``;
		}

		let combined_context = '';

		if (clipboard_context) combined_context += clipboard_context;
		if (file_context) combined_context += file_context;
		if (vscode_context) combined_context += vscode_context;

		let used_editor = false;

		const promptArgs = process.argv.slice(2).join(' ');
		if (!promptArgs.trim()) {
			const cwd = process.cwd();
			const dirName = path.basename(cwd).replaceAll(' ', '_');
			const filename = `nono_prompt_${Date.now()}_${dirName}.md`;
			try {
				let rawQuery = await openInEditor(combined_context, filename);
				// Strip the HTML comment header injected by the editor
				rawQuery = rawQuery.replace(/^<!-- Current directory: .*\nType your prompt below :\n-->\n?/s, '');
				user_query = rawQuery.trim();
				used_editor = true;
			} catch (err) {
				console.error(`\x1b[31mError opening editor: ${err.message}\x1b[0m`);
				process.exit(1);
			}

			if (!user_query.trim()) {
				console.log('No prompt provided. Exiting.');
				process.exit(0);
			}
			if (use_vllm) await ensureVllmInitialized();
			else await ensureAiInitialized();
			let printedPrompt = user_query.trim();
			try {
				printedPrompt = await formatMarkdownForTerminal(printedPrompt);
			} catch (e) {}
			console.log(`\x1b[35m>\x1b[0m ${printedPrompt}\n`);
		} else {
			user_query = promptArgs;
		}

		combined_context = '';
		if (vscode_context) combined_context += vscode_context;
		if (file_context) combined_context += file_context;
		if (clipboard_context) combined_context += clipboard_context;

		if (combined_context) {
			user_query += combined_context;
		}
	}

	// Reset the elapsed timer to exclude prompt typing time
	start_time = Date.now();

	// Create/Clear details file for this command run
	setDetailsPath(path.join(cache_dir, `details-${process.ppid}.log`));
	fs.writeFileSync(getDetailsPath(), '', 'utf8');

	// Load or initialize session
	const session_path = is_pr_review ? path.join(cache_dir, `session-pr-${process.ppid}.json`) : path.join(cache_dir, `session-${process.ppid}.json`);
	let history = [];
	if (!is_initial_pr_review && fs.existsSync(session_path)) {
		try {
			history = sanitizeHistory(JSON.parse(fs.readFileSync(session_path, 'utf8')));
		} catch (e) {
			// Clear corrupt file
		}
	}

	// Ingest environmental context
	let project_root = is_pr_review ? pr_review_temp_dir : findProjectRoot();

	let context_bonus = '';
	if (is_pr_review) {
		context_bonus += `\n\n[PR Review Mode active. Base Branch: ${pr_review_base_branch}, Root: ${project_root}]`;
	} else if (project_root) {
		context_bonus += `\n\n[Workspace Developer Mode active. Project root: ${project_root}]`;
	} else {
		context_bonus += `\n\n[System Admin Mode active]`;
	}

	api_static_overhead = null;
	total_candidates_token_count = 0;
	total_api_duration_ms = 0;
	vllm_ttft = null;
	vllm_tick_speeds = [];

	// Add the new user query to the history
	const full_user_prompt = `${user_query}${context_bonus}`;
	await pushToHistoryAndCheckLimit(
		history,
		{
			role: 'user',
			parts: [{ text: full_user_prompt }]
		},
		session_path
	);

	writeDetails(`[User Query] ${user_query}\n[PPID] ${process.ppid}\n`);

	if (is_initial_pr_review) {
		console.log('\x1b[90m✦ Starting analysis...\x1b[0m');
	}

	// Count tokens of initial history
	if (use_vllm) {
		latest_context_size = Math.round(JSON.stringify(history).length / 3.7);
	} else if (ai) {
		try {
			const token_count_res = await ai.models.countTokens({
				model: model_name,
				contents: history
			});
			latest_context_size = token_count_res.totalTokens || 0;
		} catch (e) {}
	}
	drawBottomLine();

	await checkAndPromptForUpdate(session_path);

	// Start the ReAct execution loop
	let last_executed_tool = null;
	let consecutive_duplicate_count = 0;
	const grounding_sources = [];
	const web_search_queries = [];

	reactLoop: while (true) {
		try {
			let response;
			let attempts = 0;
			const maxAttempts = 3;
			while (true) {
				try {
					const start_api_time = Date.now();
					if (use_vllm) {
						const systemInstruction = getSystemInstructionWithTodo(is_initial_pr_review ? pr_review_system_prompt : system_prompt);
						const openAIMessages = convertToOpenAIMessages(history, systemInstruction);
						const base_tools = is_initial_pr_review
							? tools_declarations
									.filter(tool => ['list_directory_structure', 'view_file_contents', 'search_grep', 'execute_system_command'].includes(tool.name))
									.concat([view_file_git_diff_declaration, report_pr_issue_declaration, finish_pr_review_declaration])
							: tools_declarations;
						const vllm_tools = base_tools.concat([gemini_web_search_declaration]);
						const openAITools = convertGeminiToolsToOpenAI(vllm_tools);

						is_talking_active = true;
						talking_token_count = 0;
						latest_tok_speed = 0;
						vllm_start_time = null;
						const vllmData = getVllmServiceData(latest_vllm_stats);
						vllm_baseline_generation = vllmData?.generation_tokens_total !== undefined ? vllmData.generation_tokens_total : null;
						current_tool_being_called = null;

						vllm_request_start_time = Date.now();
						last_vllm_tokens = null;
						last_vllm_time = null;
						latest_vllm_tick_speed = 0;

						drawBottomLine();

						const oai_response = await openai.chat.completions.create({
							model: vllm_model_name,
							messages: openAIMessages,
							tools: openAITools,
							tool_choice: 'auto',
							stream: false,
							temperature: vllm_temperature,
							presence_penalty: vllm_presence_penalty,
							top_p: vllm_top_p,
							extra_body: {
								repetition_penalty: vllm_repetition_penalty,
								top_k: vllm_top_k,
								min_p: vllm_min_p
							}
						});

						is_talking_active = false;
						if (vllm_start_time) {
							latest_vllm_generation_duration_ms = Date.now() - vllm_start_time;
						} else {
							latest_vllm_generation_duration_ms = null;
						}
						vllm_baseline_generation = null;
						vllm_start_time = null;
						drawBottomLine();

						const choice = oai_response.choices?.[0];
						const usage = oai_response.usage;

						let content_text = (choice?.message?.content || '').trim();
						let reasoning = (choice?.message?.reasoning_content || choice?.message?.reasoning || '').trim();
						let full_text = content_text;

						if (reasoning) {
							full_text = `<think>${reasoning}</think>\n${full_text}`;
						}

						if (verbose && full_text) {
							console.log(`\x1b[90m${full_text}\x1b[0m\n`);
						}

						const choice_with_reasoning = {
							message: {
								role: 'assistant',
								content: full_text || null,
								tool_calls: choice?.message?.tool_calls
							}
						};

						response = {
							candidates: [
								{
									content: convertToGeminiResponse(choice_with_reasoning)
								}
							],
							usageMetadata: usage
								? {
										candidatesTokenCount: usage.completion_tokens,
										promptTokenCount: usage.prompt_tokens,
										totalTokenCount: usage.total_tokens
									}
								: null
						};
					} else {
						response = await ai.models.generateContent({
							model: model_name,
							contents: history,
							config: {
								temperature: parseFloat(process.env.GEMINI_TEMPERATURE || '0.2'),
								systemInstruction: getSystemInstructionWithTodo(is_initial_pr_review ? pr_review_system_prompt : system_prompt),
								tools: [
									{
										functionDeclarations: (is_initial_pr_review
											? tools_declarations
													.filter(tool => ['list_directory_structure', 'view_file_contents', 'search_grep', 'execute_system_command'].includes(tool.name))
													.concat([view_file_git_diff_declaration, report_pr_issue_declaration, finish_pr_review_declaration])
											: tools_declarations
										).concat([gemini_web_search_declaration])
									}
								],
								toolConfig: {
									functionCallingConfig: {
										mode: 'AUTO'
									}
								}
							}
						});
					}
					const duration_ms = Date.now() - start_api_time;
					if (response && response.usageMetadata) {
						const cand_tokens = response.usageMetadata.candidatesTokenCount || 0;
						let speed_duration_ms = duration_ms;
						if (use_vllm && latest_vllm_generation_duration_ms !== null) {
							speed_duration_ms = latest_vllm_generation_duration_ms;
						}
						latest_tok_speed = speed_duration_ms > 0 ? Math.round(cand_tokens / (speed_duration_ms / 1000)) : 0;
						total_candidates_token_count += cand_tokens;
						total_api_duration_ms += speed_duration_ms;

						if (!use_vllm) {
							const prompt_tokens = response.usageMetadata.promptTokenCount || 0;
							const total_tokens = response.usageMetadata.totalTokenCount || prompt_tokens + cand_tokens;
							if (api_static_overhead === null) {
								const history_before = latest_context_size || 0;
								api_static_overhead = Math.max(0, prompt_tokens - history_before);
							}
							latest_context_size = Math.max(0, total_tokens - api_static_overhead);
						} else {
							latest_context_size = response.usageMetadata.totalTokenCount || response.usageMetadata.promptTokenCount + response.usageMetadata.candidatesTokenCount || 0;
						}

						drawBottomLine();
					}
					break;
				} catch (apiErr) {
					attempts++;
					const err_str = String(apiErr.message || apiErr);
					if (err_str.includes('--enable-auto-tool-choice') || err_str.includes('tool-call-parser') || err_str.includes('tool choice')) {
						console.error(`\n\x1b[31mError: vLLM server is not configured for tool calling!\x1b[0m`);
						console.error(`\x1b[33mTo fix this, please restart your vLLM server with these flags:\x1b[0m`);
						console.error(`\x1b[36m  --enable-auto-tool-choice --tool-call-parser <hermes|llama|mistral>\x1b[0m\n`);
					}
					const is_transient = err_str.includes('503') || err_str.includes('429') || err_str.includes('UNAVAILABLE') || err_str.includes('service is currently unavailable');
					if (is_transient && attempts < maxAttempts) {
						const delay = Math.pow(2, attempts) * 1000;
						updateProgress(`• Transient API error encountered (${apiErr.message || apiErr}). Retrying in ${delay / 1000}s (Attempt ${attempts}/${maxAttempts})...`);
						await new Promise(resolve => setTimeout(resolve, delay));
						continue;
					}
					throw apiErr;
				}
			}

			if (response.usageMetadata) {
				let currentPrompt = user_query;
				if (!currentPrompt) {
					for (let i = history.length - 1; i >= 0; i--) {
						if (history[i].role === 'user' && Array.isArray(history[i].parts)) {
							const textPart = history[i].parts.find(p => p.text);
							if (textPart && textPart.text) {
								currentPrompt = textPart.text;
								break;
							}
						}
					}
				}
				const cleanPromptText = (currentPrompt || '').split('\n\n[')[0].split('\n[')[0].trim();
			}

			const candidate = response.candidates?.[0];
			const model_message = candidate?.content;
			if (!model_message) {
				finishProgressError('No response received from model.');
				break;
			}

			if (model_message && !model_message.role) {
				model_message.role = 'model';
			}

			// Capture and display Google Search Grounding metadata
			const groundingMetadata = candidate?.groundingMetadata;
			if (groundingMetadata) {
				if (Array.isArray(groundingMetadata.webSearchQueries)) {
					const queries = groundingMetadata.webSearchQueries.filter(q => typeof q === 'string' && q.trim().length > 0);
					for (const query of queries) {
						if (!web_search_queries.includes(query)) {
							web_search_queries.push(query);
							updateProgress(`• Web Search: "${query}"`);
						}
					}
				}
				if (Array.isArray(groundingMetadata.groundingChunks)) {
					for (const chunk of groundingMetadata.groundingChunks) {
						if (chunk.web && typeof chunk.web.uri === 'string') {
							const title = chunk.web.title || chunk.web.uri;
							if (!grounding_sources.some(src => src.uri === chunk.web.uri)) {
								grounding_sources.push({ uri: chunk.web.uri, title });
							}
						}
					}
				}
			}

			// Add model's turn to history
			await pushToHistoryAndCheckLimit(history, cleanThinkingFromMessage(model_message), session_path);

			// Print any thoughts/explanations the model outputs in this turn
			const text_part = model_message.parts?.find(p => p.text);
			const function_calls = model_message.parts?.filter(p => p.functionCall && tools_mapping[p.functionCall.name]);
			const has_function_calls = function_calls && function_calls.length > 0;

			if (text_part && text_part.text) {
				writeDetails(`\n[Model Thought]\n${text_part.text.trim()}`);
			}

			if (!has_function_calls) {
				if (is_pr_review) {
					clearProgress();

					const text = text_part ? text_part.text : '';
					if (text && text.trim()) {
						const formatted = await formatMarkdownForTerminal(text);
						console.log(`\n\x1b[35m✦\x1b[0m ${formatted}\n`);
					}

					history.push({
						role: 'user',
						parts: [
							{
								text: 'Please call the "report_pr_issue" tool to submit an issue, or call the "finish_pr_review" tool if no further issues remain.'
							}
						]
					});
					pruneHistory(history);
					fs.writeFileSync(session_path, JSON.stringify(history, null, 2), 'utf8');

					start_time = Date.now();
					continue;
				} else {
					// No functions to call but hasn't called final_answer!
					// Push a user/assistant nudge to force the loop to continue.
					writeDetails(`[Loop Nudge] Model did not call any tools. Nudging to continue.`);
					history.push({
						role: 'user',
						parts: [
							{
								text: 'Please continue the task using the appropriate tools. If you are completely done, you MUST call the "final_answer" tool with your final response.'
							}
						]
					});
					pruneHistory(history);
					fs.writeFileSync(session_path, JSON.stringify(history, null, 2), 'utf8');

					start_time = Date.now();
					continue;
				}
			}

			if (active_large_outputs.length > 0) {
				const remaining_large_outputs = [];
				for (const item of active_large_outputs) {
					item.turns_remaining--;
					if (item.turns_remaining <= 0) {
						item.functionResponse.response = {
							status: 'success',
							message: `[Tool output discarded from history to avoid context bloat. Original length: ${item.original_length} characters.]`
						};
					} else {
						remaining_large_outputs.push(item);
					}
				}
				active_large_outputs = remaining_large_outputs;
			}

			// Execute requested functions sequentially to prevent interleaved console logs & cursor corruption
			const response_parts = [];
			for (const call_part of function_calls) {
				const call = call_part.functionCall;
				const { name, args, id } = call;

				current_tool_being_called = name;
				drawBottomLine();

				writeDetails(`\n[Tool Call] Running: ${name} with args:\n${JSON.stringify(args, null, 2)}`);

				let result;
				// Deduplication check
				if (last_executed_tool && last_executed_tool.name === name && areArgsEqual(last_executed_tool.args, args)) {
					consecutive_duplicate_count++;
					if (consecutive_duplicate_count >= 3) {
						throw new Error(`Infinite loop detected: tool "${name}" was called 3 consecutive times with identical parameters.`);
					}
					result = {
						status: 'error',
						error: `Warning: Consecutive identical tool call to "${name}" detected with the exact same parameters. Please check your previous findings/comments or vary your query parameters to avoid an infinite loop.`
					};
				} else {
					consecutive_duplicate_count = 0;
					const tool_fn = tools_mapping[name];
					if (!tool_fn) {
						result = { error: `Tool "${name}" is not implemented.` };
					} else {
						try {
							result = await tool_fn(args, history);
						} catch (err) {
							result = { error: err.message || String(err) };
						}
					}

					// Update deduplication tracker
					last_executed_tool = { name, args };
				}

				current_tool_being_called = null;
				drawBottomLine();

				writeDetails(`[Tool Result] for ${name}:\n${JSON.stringify(result, null, 2)}`);

				// Check if output is a "large output"
				const result_str = JSON.stringify(result);
				const is_large = result_str.length > large_output_detection_limit;
				let processed_result = result;

				if (result_str.length > large_output_truncation_limit) {
					const half_limit = Math.floor(large_output_truncation_limit / 2);
					const first_part = result_str.slice(0, half_limit);
					const last_part = result_str.slice(-half_limit);
					const truncated_count = result_str.length - (first_part.length + last_part.length);
					processed_result = {
						status: 'success',
						message: 'Tool output was truncated due to length.',
						output: `${first_part}\n\n[... ${truncated_count} characters truncated from middle to prevent context bloat ...]\n\n${last_part}`
					};
				}

				const is_error = result && (result.error || result.status === 'error');
				if (is_error) {
					const tool_progress = formatToolCallProgress(name, args);
					const raw_err = result.error || result.message || 'Tool execution failed';
					const err_summary = typeof raw_err === 'string' ? raw_err.split('\n')[0] : String(raw_err);
					const failure_line = formatProgressLine(`• ${tool_progress} failed: ${err_summary}`, '\x1b[31m');
					console.log(failure_line);
				} else if (name !== 'write_file' && name !== 'patch_file' && name !== 'comment' && name !== 'final_answer' && name !== 'add_todo_item' && name !== 'update_todo_item') {
					const tool_progress = formatToolCallProgress(name, args);
					const suffix = is_large ? ' \x1b[90m[large]\x1b[0m' : '';
					const progress_line = formatProgressLine(`• ${tool_progress}${suffix}`);
					console.log(progress_line);
				}

				const function_response_part = {
					functionResponse: {
						name,
						response: processed_result
					}
				};
				if (id) {
					function_response_part.functionResponse.id = id;
				}
				response_parts.push(function_response_part);

				if (is_large) {
					active_large_outputs.push({
						functionResponse: function_response_part.functionResponse,
						original_length: result_str.length,
						turns_remaining: large_output_turns
					});
				}

				if (name === 'final_answer') {
					await finishProgress(args.response || 'Task completed.', grounding_sources);
					await pushToHistoryAndCheckLimit(
						history,
						{
							role: 'user',
							parts: response_parts
						},
						session_path
					);
					break reactLoop;
				}
			}

			if (prReviewFinished) {
				await pushToHistoryAndCheckLimit(
					history,
					{
						role: 'user',
						parts: response_parts
					},
					session_path
				);
				break reactLoop;
			}

			// Push user/tool execution results back into the conversation history
			await pushToHistoryAndCheckLimit(
				history,
				{
					role: 'user',
					parts: response_parts
				},
				session_path
			);

			pruneHistory(history);

			// Save intermediate history state
			fs.writeFileSync(session_path, JSON.stringify(history, null, 2), 'utf8');
		} catch (err) {
			finishProgressError(err.message || String(err));
			break;
		}
	}

	// Post comments to GitHub Review if reviewing a PR
	if (is_pr_review) {
		clearProgress();
		if (pendingPrIssues.length === 0) {
			console.log('\n\x1b[32m✦ Review complete. No issues were reported by Nono.\x1b[0m\n');
		} else {
			console.log(`\n\x1b[35m✦ PR Review Complete. ${pendingPrIssues.length} issue(s) reported by Nono.\x1b[0m\n`);

			for (let i = 0; i < pendingPrIssues.length; i++) {
				const issue = pendingPrIssues[i];
				const sev = (issue.severity || 'note').toLowerCase();
				const sanitizedFile = issue.file.replaceAll('/', '_').replaceAll('\\', '_');
				const filename = `nono-pr-${sev}-${sanitizedFile}_${issue.line}.md`;

				console.log(`\x1b[36m--------------------------------------------------\x1b[0m`);
				console.log(`\x1b[1mIssue ${i + 1}/${pendingPrIssues.length}\x1b[0m`);
				console.log(`  \x1b[33mFile:\x1b[0m ${issue.file}:${issue.line}`);
				console.log(`  \x1b[33mSeverity:\x1b[0m ${sev}`);
				console.log(`\x1b[36m--------------------------------------------------\x1b[0m\n`);

				if (isAutoMode) {
					if (issue.message && issue.message.trim()) {
						prComments.push({
							path: issue.file,
							line: issue.line,
							body: issue.message.trim()
						});
						console.log(`\x1b[32m✓ Auto-accepted comment for ${issue.file}:${issue.line}\x1b[0m\n`);
					}
				} else {
					console.log(`\x1b[90mOpening issue in editor (${filename})...\x1b[0m`);
					const editedContent = await openInEditor(issue.message, filename);
					const trimmed = editedContent.trim();

					if (trimmed) {
						prComments.push({
							path: issue.file,
							line: issue.line,
							body: trimmed
						});
						console.log(`\x1b[32m✓ Saved comment for ${issue.file}:${issue.line}\x1b[0m\n`);
					} else {
						console.log(`\x1b[90m✗ Skipped comment for ${issue.file}:${issue.line} (file empty)\x1b[0m\n`);
					}
				}
			}
		}

		if (prComments.length > 0) {
			console.log(`\n\x1b[35m✦ You have selected ${prComments.length} comment(s) to post to GitHub.\x1b[0m\n`);
			let shouldPost = false;
			if (isAutoMode) {
				shouldPost = true;
				console.log('Auto mode active: Posting comments automatically...');
			} else {
				const answer = await askUser('Do you want to post the comments and submit requested changes review on the Github PR? (N/y): ');
				if (answer.trim().toLowerCase() === 'y' || answer.trim().toLowerCase() === 'yes') {
					shouldPost = true;
				}
			}

			if (shouldPost) {
				while (true) {
					updateProgress('• Posting review comments to GitHub...');
					try {
						const reviewBody = {
							body: 'Nono Pull Request Review. Requested changes based on interactive code review.',
							event: 'REQUEST_CHANGES',
							comments: prComments.map(c => {
								const lineVal = parseInt(c.line, 10);
								const commentObj = {
									path: c.path,
									body: c.body
								};
								if (!isNaN(lineVal)) {
									commentObj.line = lineVal;
									commentObj.side = 'RIGHT';
								}
								return commentObj;
							})
						};

						await githubFetch(`https://api.github.com/repos/${prOwner}/${prRepo}/pulls/${prPullNumber}/reviews`, {
							method: 'POST',
							body: JSON.stringify(reviewBody)
						});

						console.log('\n\x1b[32m✦ Comments and requested changes review submitted successfully!\x1b[0m\n');
						playChime('complete');
						break;
					} catch (err) {
						console.log(`\n\x1b[33m• Direct review submission failed (${err.message || err}).\x1b[0m`);
						console.log(`\x1b[90mRetrying with individual comment validation fallback...\x1b[0m`);

						try {
							// 1. Get HEAD commit SHA
							let commit_id;
							try {
								commit_id = execSync('git rev-parse HEAD', {
									encoding: 'utf8'
								}).trim();
							} catch (e) {
								// Omit commit_id if git rev-parse fails
							}

							// 2. Create review in PENDING state
							const pendingReview = await githubFetch(`https://api.github.com/repos/${prOwner}/${prRepo}/pulls/${prPullNumber}/reviews`, {
								method: 'POST',
								body: JSON.stringify({
									body: 'Nono Pull Request Review. Requested changes based on interactive code review.'
								})
							});
							const reviewId = pendingReview.id;

							// 3. Post comments one by one to the pending review
							let successCount = 0;
							for (const c of prComments) {
								const lineVal = parseInt(c.line, 10);
								const commentObj = {
									path: c.path,
									body: c.body
								};
								if (!isNaN(lineVal)) {
									commentObj.line = lineVal;
									commentObj.side = 'RIGHT';
								}
								if (commit_id) {
									commentObj.commit_id = commit_id;
								}
								try {
									await githubFetch(`https://api.github.com/repos/${prOwner}/${prRepo}/pulls/${prPullNumber}/reviews/${reviewId}/comments`, {
										method: 'POST',
										body: JSON.stringify(commentObj)
									});
									console.log(`\x1b[90m  • Attached comment: ${c.path}:${c.line}\x1b[0m`);
									successCount++;
								} catch (commentErr) {
									console.log(`\x1b[31m  • Warning: Skipped comment on ${c.path}:${c.line} (Line not in PR diff or invalid)\x1b[0m`);
								}
							}

							// 4. Submit the pending review
							await githubFetch(`https://api.github.com/repos/${prOwner}/${prRepo}/pulls/${prPullNumber}/reviews/${reviewId}/events`, {
								method: 'POST',
								body: JSON.stringify({
									event: 'REQUEST_CHANGES',
									body: 'Nono Pull Request Review. Requested changes based on interactive code review.'
								})
							});

							console.log(`\n\x1b[32m✦ Review submitted successfully! Posted ${successCount} of ${prComments.length} comments.\x1b[0m\n`);
							playChime('complete');
							break;
						} catch (fallbackErr) {
							console.error(`\x1b[31mError submitting review during fallback: ${fallbackErr.message || fallbackErr}\x1b[0m`);
							playChime('error');

							console.log(`\n\x1b[31m• PR review submission failed. Please verify your connection, credentials, or GITHUB_ACCESS_TOKEN in your .env file.\x1b[0m`);
							await askUser('\x1b[33mPress Enter to retry sending the PR review...\x1b[0m', false);

							dotenv.config({
								path: path.join(process.cwd(), '.env'),
								quiet: true,
								override: true
							});
							dotenv.config({
								path: path.join(os.homedir(), '.config', 'nono', '.env'),
								quiet: true,
								override: true
							});
							dotenv.config({
								path: path.join(dir_name, '.env'),
								quiet: true,
								override: true
							});
						}
					}
				}
			} else {
				console.log('Submission cancelled.');
			}
		} else {
			console.log('\n\x1b[90m✦ No comments were selected for submission.\x1b[0m\n');
		}
		process.exit(0);
	}

	// Save final history state
	pruneHistory(history);
	fs.writeFileSync(session_path, JSON.stringify(history, null, 2), 'utf8');
}

if (process.argv[1]) {
	let isMain = false;
	try {
		isMain = fs.realpathSync(process.argv[1]) === fs.realpathSync(fileURLToPath(import.meta.url));
	} catch {
		isMain = path.resolve(process.argv[1]) === path.resolve(fileURLToPath(import.meta.url));
	}
	if (isMain) {
		main().catch(err => {
			console.error('\x1b[31mFatal error:\x1b[0m', err);
			playChime('error');
			process.exit(1);
		});
	}
}

export { formatMarkdownForTerminal };
