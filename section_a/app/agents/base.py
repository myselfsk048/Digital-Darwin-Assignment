"""Generic tool-using agent loop. The model answers with JSON only:
     {"tool_calls": [{"tool": "...", "args": {...}}]}   -> we run the tools and show the results
     {"final": {...}}                                    -> the agent is done
This works with any chat model (no native function-calling needed). Which tool to call is the model's decision,
made from the tool descriptions that were discovered from the MCP servers at start-up."""
import json
from dataclasses import dataclass, field

from ..llm import CaseLLM, as_protocol, extract_json
from ..mcp_pool import McpPool
from ..notes import CaseNotes
from ..trace import Timer, Trace


class AgentFailed(Exception):
    """The agent could not produce a usable answer (bad JSON, no final answer inside its turn budget)."""


@dataclass
class CaseContext:
    trace: Trace
    notes: CaseNotes
    llm: CaseLLM
    pool: McpPool
    as_of: str
    results: list = field(default_factory=list)     # every successful tool result: {agent, tool, args, result}


PROTOCOL = """You are {name}, one agent in the customer-support system of Saathi Mart, a grocery delivery company in Pune.
Customers write in English or Hinglish (Hindi written in English letters).

HOW TO ANSWER - reply with ONE JSON object and nothing else. Two shapes are allowed:
  1) call tools:  {{"tool_calls": [{{"tool": "<tool name>", "args": {{...}}}}]}}   (at most 3 calls per turn)
  2) finish:      {{"final": {{...}}}}
After tool calls you receive {{"observations": [...]}}. Decide the next step from them.
Rules: use only ids that appear in the message or in tool results - never invent ids, prices, dates or policies.
You have at most {max_turns} turns, and the last turn MUST be a "final". Be efficient: call every tool you already
know you need in the same turn.

YOUR TOOLS (discovered from the MCP servers):
{tools}

{role}"""


def _clean_schema(node):
    """Drop noisy 'title' keys so the tool list stays short in the prompt."""
    if isinstance(node, dict):
        return {k: _clean_schema(v) for k, v in node.items() if k != "title"}
    if isinstance(node, list):
        return [_clean_schema(v) for v in node]
    return node


class BaseAgent:
    name = "agent"
    servers: list[str] = []
    role = ""
    final_keys: set = set()
    turn_cap = 3

    def _system_prompt(self, ctx: CaseContext, max_turns: int) -> str:
        lines = []
        for tool, info in ctx.pool.tools_for(self.servers).items():
            schema = _clean_schema(info["input_schema"])
            lines.append(f"- {tool}: {info['description']}\n  arguments (JSON schema): {json.dumps(schema, ensure_ascii=False)}")
        return PROTOCOL.format(name=self.name, max_turns=max_turns, tools="\n".join(lines), role=self.role)

    async def run(self, ctx: CaseContext, handoff: dict, max_turns: int) -> dict:
        max_turns = min(max_turns, self.turn_cap)
        allowed = ctx.pool.tools_for(self.servers)
        messages = [{"role": "system", "content": self._system_prompt(ctx, max_turns)},
                    {"role": "user", "content": json.dumps(
                        {"handoff": handoff, "shared_case_notes": ctx.notes.snapshot(), "turns_left": max_turns},
                        ensure_ascii=False)}]
        with Timer() as timer:
            for turn in range(1, max_turns + 1):
                text = await ctx.llm.chat(messages)
                obj = as_protocol(extract_json(text))
                messages.append({"role": "assistant", "content": text})
                left = max_turns - turn
                if obj is None:
                    messages.append({"role": "user", "content": json.dumps(
                        {"error": "Your reply was not a single JSON object. Reply with JSON only.", "turns_left": left})})
                    continue
                final = obj.get("final")
                if final is None and "tool_calls" not in obj and self.final_keys & set(obj):
                    final = obj                      # lenient: the model skipped the {"final": ...} wrapper
                if isinstance(final, dict):
                    ctx.trace.emit(self.name, "final", None, {"result": final}, "ok", timer.elapsed)
                    return final
                observations = []
                for call in (obj.get("tool_calls") or [])[:3]:
                    tool, args = (call or {}).get("tool"), (call or {}).get("args") or {}
                    if tool not in allowed:
                        observations.append({"tool": tool, "error": f"unknown tool; your tools are {sorted(allowed)}"})
                        continue
                    data = await ctx.pool.call(tool, args, ctx.trace, self.name)    # ToolFailure propagates
                    if "error" not in data or len(data) > 1:
                        ctx.results.append({"agent": self.name, "tool": tool, "args": args, "result": data})
                    observations.append({"tool": tool, "args": args, "result": data})
                note = ("This was your last turn for tools: your next reply MUST be a final." if left == 1 else
                        "Reply with a final now." if left == 0 else "")
                messages.append({"role": "user", "content": json.dumps(
                    {"observations": observations or "no valid tool_calls were found; reply with tool_calls or final",
                     "turns_left": left, "note": note}, ensure_ascii=False)})
        raise AgentFailed(f"{self.name} gave no final answer within {max_turns} turns")

