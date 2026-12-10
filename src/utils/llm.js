export function convertToOpenAIMessages(history, system_instruction) {
	const messages = [];
	if (system_instruction) {
		messages.push({
			role: 'system',
			content: system_instruction
		});
	}

	const last_tool_call_ids = {};

	for (const msg of history) {
		if (!msg) continue;
		const role = msg.role === 'model' ? 'assistant' : 'user';
		const parts = msg.parts || [];
		let text = '';
		const tool_calls = [];
		const tool_messages = [];

		for (let i = 0; i < parts.length; i++) {
			const part = parts[i];
			if (part.text) text += part.text;
			if (part.functionCall) {
				if (!part.functionCall.id) {
					part.functionCall.id = `call_${part.functionCall.name}_${i}`;
				}
				last_tool_call_ids[part.functionCall.name] = part.functionCall.id;
				tool_calls.push({
					id: part.functionCall.id,
					type: 'function',
					function: {
						name: part.functionCall.name,
						arguments: JSON.stringify(part.functionCall.args)
					}
				});
			}
			if (part.functionResponse) {
				const tool_call_id = part.functionResponse.id || last_tool_call_ids[part.functionResponse.name] || `call_${part.functionResponse.name}`;
				tool_messages.push({
					role: 'tool',
					tool_call_id: tool_call_id,
					content: JSON.stringify(part.functionResponse.response)
				});
			}
		}

		if (tool_messages.length > 0) {
			if (text || tool_calls.length > 0) {
				const oai_msg = { role };
				if (text) oai_msg.content = text;
				if (tool_calls.length > 0) oai_msg.tool_calls = tool_calls;
				messages.push(oai_msg);
			}
			for (const tool_msg of tool_messages) messages.push(tool_msg);
		} else {
			const oai_msg = { role };
			if (text) oai_msg.content = text;
			if (tool_calls.length > 0) oai_msg.tool_calls = tool_calls;
			messages.push(oai_msg);
		}
	}
	return messages;
}

export function cleanModelText(text) {
	return (text || '').trim();
}

export function convertToGeminiResponse(choice) {
	const msg = choice.message;
	const parts = [];
	const text = (msg.content || '').trim();

	if (text) parts.push({ text: text });

	if (msg.tool_calls && msg.tool_calls.length > 0) {
		for (const tc of msg.tool_calls) {
			let args = {};
			try {
				args = JSON.parse(tc.function.arguments);
			} catch (e) {
				// silent
			}
			parts.push({
				functionCall: {
					name: tc.function.name,
					args: args,
					id: tc.id
				}
			});
		}
	}
	return {
		role: 'model',
		parts: parts
	};
}

export function convertGeminiToolsToOpenAI(tools) {
	function lowercaseTypes(obj) {
		if (Array.isArray(obj)) return obj.map(lowercaseTypes);
		if (obj !== null && typeof obj === 'object') {
			const res = {};
			for (const key of Object.keys(obj)) {
				if (key === 'type' && typeof obj[key] === 'string') {
					res[key] = obj[key].toLowerCase();
				} else {
					res[key] = lowercaseTypes(obj[key]);
				}
			}
			return res;
		}
		return obj;
	}

	return tools.map(t => ({
		type: 'function',
		function: {
			name: t.name,
			description: t.description,
			parameters: t.parameters ? lowercaseTypes(t.parameters) : undefined
		}
	}));
}

export function pruneHistory(history, max_turns = 4) {
	if (!Array.isArray(history)) return [];
	if (history.length <= max_turns * 2) return history;

	const start_index = history.length - max_turns * 2;
	const target_msg = history[start_index];

	if (target_msg && Array.isArray(target_msg.parts)) {
		for (const part of target_msg.parts) {
			if (part && part.functionResponse && part.functionResponse.response) {
				const response = part.functionResponse.response;
				if (typeof response === 'object' && response !== null) {
					if (typeof response.content === 'string' && response.content.length > 1000) {
						response.content = response.content.slice(0, 1000) + '\n[... Content truncated in history pruning ...]';
						response.is_truncated = true;
					}
					if (part.functionResponse.name === 'search_grep' && typeof response.matches === 'string') {
						if (response.matches.length > 1000) {
							response.matches = response.matches.slice(0, 1000) + '\n[... Matches truncated in history pruning ...]';
							response.is_truncated = true;
						}
					}
					if (part.functionResponse.name === 'execute_system_command') {
						if (typeof response.stdout === 'string' && response.stdout.length > 1000) {
							response.stdout = response.stdout.slice(0, 1000) + '\n[... stdout truncated in history pruning ...]';
							response.stdout_truncated = true;
						}
						if (typeof response.stderr === 'string' && response.stderr.length > 1000) {
							response.stderr = response.stderr.slice(0, 1000) + '\n[... stderr truncated in history pruning ...]';
							response.stderr_truncated = true;
						}
					}
					if (part.functionResponse.name === 'run_node_script') {
						if (typeof response.stdout === 'string' && response.stdout.length > 1000) {
							response.stdout = response.stdout.slice(0, 1000) + '\n[... stdout truncated in history pruning ...]';
							response.stdout_truncated = true;
						}
						if (typeof response.stderr === 'string' && response.stderr.length > 1000) {
							response.stderr = response.stderr.slice(0, 1000) + '\n[... stderr truncated in history pruning ...]';
							response.stderr_truncated = true;
						}
					}
					if (part.functionResponse.name === 'view_file_git_diff' && typeof response.diff === 'string') {
						if (response.diff.length > 1000) {
							response.diff = response.diff.slice(0, 1000) + '\n[... Diff truncated in history pruning ...]';
							response.is_truncated = true;
						}
					}
				}
			}
		}
	}
	return history;
}

export function cleanThinkingFromMessage(msg) {
	if (!msg || typeof msg !== 'object') return msg;
	if (!Array.isArray(msg.parts)) return msg;

	let parts = msg.parts.map(p => {
		if (!p) return p;
		const cloned = { ...p };
		if (cloned.functionCall) {
			cloned.functionCall = { ...cloned.functionCall };
			if (cloned.functionCall.args) {
				cloned.functionCall.args = JSON.parse(JSON.stringify(cloned.functionCall.args));
			}
		}
		if (cloned.functionResponse) {
			cloned.functionResponse = { ...cloned.functionResponse };
			if (cloned.functionResponse.response) {
				cloned.functionResponse.response = JSON.parse(JSON.stringify(cloned.functionResponse.response));
			}
		}
		return cloned;
	});

	parts = parts.filter(part => !part || !part.thought);

	parts = parts.map(part => {
		if (part && typeof part.text === 'string') {
			let text = part.text;
			text = text.replace(/<think>[\s\S]*?<\/think>/gi, '');
			text = text.replace(/<think>[\s\S]*/gi, '');
			return { ...part, text: text };
		}
		return part;
	});

	parts = parts.filter(part => {
		if (!part) return false;
		if (typeof part.text === 'string' && part.text.trim() === '') {
			const keys = Object.keys(part);
			if (keys.length === 1 && keys[0] === 'text') {
				return false;
			}
		}
		return true;
	});

	if (parts.length === 0) {
		parts.push({ text: 'Completed.' });
	}

	return {
		...msg,
		parts: parts
	};
}

export function sanitizeHistory(history) {
	if (!Array.isArray(history)) return [];
	return history.filter(Boolean).map(msg => {
		if (typeof msg !== 'object') return msg;
		if (!msg.role) {
			const has_function_response = Array.isArray(msg.parts) && msg.parts.some(p => p && p.functionResponse);
			msg.role = has_function_response ? 'user' : 'model';
		}
		if (!Array.isArray(msg.parts)) {
			msg.parts = [];
		}
		if (msg.role === 'model' || msg.role === 'assistant') {
			msg = cleanThinkingFromMessage(msg);
		}
		return msg;
	});
}
