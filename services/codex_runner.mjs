#!/usr/bin/env node
// Codex SDK wrapper for one-shot JSON-producing turns.
// Reads a JSON payload from stdin and writes a JSON envelope to stdout.
//
// Input (stdin, UTF-8 JSON):
//   {
//     "systemPrompt": "string",     // optional
//     "userPrompt":   "string",     // required
//     "outputSchema": object|null,  // optional — passed to thread.run as outputSchema
//     "model":        "string|null",
//     "workingDirectory": "string",
//     "modelReasoningEffort": "minimal|low|medium|high|xhigh"  // optional
//   }
//
// Output (stdout, UTF-8 JSON):
//   { "finalResponse": "...", "usage": { ... } | null }
//
// Errors are written to stderr; non-zero exit code on failure.

import { Codex } from "@openai/codex-sdk";
import { copyFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import os from "node:os";
import path from "node:path";

function fail(msg, code = 2) {
  process.stderr.write(`codex_runner: ${msg}\n`);
  process.exit(code);
}

let input;
try {
  let raw = readFileSync(0, "utf-8");
  if (raw.charCodeAt(0) === 0xfeff) raw = raw.slice(1); // strip UTF-8 BOM if present
  input = JSON.parse(raw);
} catch (e) {
  fail(`invalid JSON on stdin: ${e.message}`);
}

const { systemPrompt, userPrompt, outputSchema, model, workingDirectory, modelReasoningEffort } = input;
const effectiveModel = model || "gpt-5.6-sol";
if (typeof userPrompt !== "string" || !userPrompt.trim()) {
  fail("userPrompt is required");
}

function envValue(name) {
  return process.env[name] || "";
}

function sourceCodexHome() {
  return process.env.CODEX_HOME || path.join(os.homedir(), ".codex");
}

function prepareIsolatedCodexHome(projectRoot) {
  const runtimeHome = path.join(projectRoot || process.cwd(), ".codex-runtime");
  mkdirSync(runtimeHome, { recursive: true });

  const sourceAuth = path.join(sourceCodexHome(), "auth.json");
  const destAuth = path.join(runtimeHome, "auth.json");
  if (!existsSync(sourceAuth)) {
    fail(`Codex auth not found at ${sourceAuth}. Run 'codex login' first.`, 4);
  }
  copyFileSync(sourceAuth, destAuth);

  // Keep this config deliberately tiny. Loading the user's full ~/.codex/config.toml
  // starts MCP/plugin integrations that can print non-JSON text to stdout and break
  // the SDK's JSONL protocol (observed: Windows taskkill "SUCCESS: ..." messages).
  const config = [
    'model_reasoning_effort = "high"',
    "",
    "[features]",
    "multi_agent = false",
    "js_repl = false",
    "",
  ].join("\n");
  writeFileSync(path.join(runtimeHome, "config.toml"), config, "utf-8");
  return runtimeHome;
}

const isolatedCodexHome = prepareIsolatedCodexHome(workingDirectory);
const codexEnv = {
  CODEX_HOME: isolatedCodexHome,
  PATH: envValue("PATH"),
  Path: envValue("Path"),
  SystemRoot: envValue("SystemRoot"),
  WINDIR: envValue("WINDIR"),
  TEMP: envValue("TEMP"),
  TMP: envValue("TMP"),
  USERPROFILE: envValue("USERPROFILE"),
  APPDATA: envValue("APPDATA"),
  LOCALAPPDATA: envValue("LOCALAPPDATA"),
  HOME: envValue("HOME") || os.homedir(),
  COMSPEC: envValue("COMSPEC"),
};

const codex = new Codex({ env: codexEnv });

// Lock the thread down: this is a pure summarization call, not an agentic task.
// No code execution, no network, no filesystem writes, no approval prompts.
const threadOptions = {
  sandboxMode: "read-only",
  approvalPolicy: "never",
  networkAccessEnabled: false,
  webSearchEnabled: false,
  skipGitRepoCheck: true,
};
threadOptions.model = effectiveModel;
if (workingDirectory) threadOptions.workingDirectory = workingDirectory;
if (modelReasoningEffort) threadOptions.modelReasoningEffort = modelReasoningEffort;

const thread = codex.startThread(threadOptions);

// Codex's `Input` is a single prompt; there's no separate system slot, so we prepend.
const composed = systemPrompt
  ? `${systemPrompt}\n\n--- USER REQUEST ---\n\n${userPrompt}`
  : userPrompt;

const turnOptions = {};
if (outputSchema && typeof outputSchema === "object") {
  turnOptions.outputSchema = outputSchema;
}

try {
  const turn = await thread.run(composed, turnOptions);
  const envelope = {
    finalResponse: turn.finalResponse ?? "",
    usage: turn.usage ?? null,
  };
  process.stdout.write(JSON.stringify(envelope));
} catch (e) {
  fail(`thread.run failed: ${e?.message || e}`, 3);
}
