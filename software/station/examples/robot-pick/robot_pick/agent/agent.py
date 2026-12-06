"""Claude drives the robot tools (agent/tools.py) from plain language: "grab the red ball".

A manual tool-use loop on the Messages API, so every tool call runs here, on this machine, and real arm
moves still stop for the operator's 'go' (SafeArm). The model chooses object ids and plan ids only; it
never sends coordinates (no tool takes any).

Model: env ANTHROPIC_MODEL, default claude-sonnet-5-5 (PLAN.md P6). Credentials: `ant auth login`, or
ANTHROPIC_API_KEY. Refusal fallback: server-side, "default" routing.
"""
from __future__ import annotations

import json
import os

from robot_pick.agent.tools import TOOL_SPECS

DEFAULT_MODEL = "claude-sonnet-5-5"
MAX_STEPS = 20  # tool rounds per user message

SYSTEM = """You control a small robot arm with a two-finger gripper, looking down at a table with a stereo \
camera on its wrist. You act only through the tools. You talk to the operator standing next to the robot.

How to handle a request about an object:
1. Call find_objects first, with the object's description.
2. If no match, or the match is not "present", or it was last seen more than 60 s ago, or its confidence is \
below 0.3: call refresh_view with the description in look_for, then decide from that result. If it is still \
not found, call scan_workspace (it looks around the whole work area) before saying it is not there.
3. If two or more present objects match and the request does not say which, ask the operator which one \
(describe each by colour and position hint). Do not guess.
4. If the object is "gone" (looked where it was and it was not there), say so and do not move.
5. To pick: plan_grasp with the object's id; if it is feasible, execute the plan_id. If it is not feasible, \
say why in plain words (e.g. a move was blocked by the safety layer: ask the operator to move it closer) and stop.
6. If execute fails or picks nothing, say what happened. You may try once more (refresh_view, plan_grasp, \
execute); then stop and report.

When the operator asks the arm to go home, or a task is finished and nothing is held, call go_home.

Never make up positions or measurements; use only what the tools return. The operator confirms every real \
arm move at the terminal; if a move is cancelled, the tool says so: stop and report it. Keep replies to one \
or two short sentences."""


def tools_for_api() -> list[dict]:
    return [{**t, "strict": True} for t in TOOL_SPECS]


class Agent:
    def __init__(self, tools, *, model: str | None = None, client=None, out=print, on_event=None):
        import anthropic

        self.tools = tools
        self.model = model or os.environ.get("ANTHROPIC_MODEL", DEFAULT_MODEL)
        self.client = client or anthropic.Anthropic()
        self.messages: list = []
        self.out = out
        self.on_event = on_event or (lambda ev: None)  # {"kind": "claude"|"tool", ...}: the chat page shows these
        self.cancelled = False  # set by Stop: no further tool runs for this message

    def _create(self):
        return self.client.beta.messages.create(
            model=self.model,
            max_tokens=16000,
            system=SYSTEM,
            tools=tools_for_api(),
            messages=self.messages,
            output_config={"effort": "medium"},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )

    def send(self, text: str) -> str:
        """One operator message; runs tools until Claude answers. Returns its reply."""
        self.messages.append({"role": "user", "content": text})
        for _ in range(MAX_STEPS):
            response = self._create()
            self.messages.append({"role": "assistant", "content": response.content})
            for b in response.content:
                if b.type == "text" and b.text.strip() and response.stop_reason == "tool_use":
                    self.out(f"  claude: {b.text.strip()}")
                    self.on_event({"kind": "claude", "text": b.text.strip()})
            if response.stop_reason == "refusal":
                return "(Claude declined this request.)"
            if response.stop_reason == "max_tokens":
                return "(the reply was cut off: max_tokens)"
            if response.stop_reason != "tool_use":
                return "\n".join(b.text for b in response.content if b.type == "text").strip()
            results = []
            for b in response.content:
                if b.type != "tool_use":
                    continue
                if self.cancelled:  # every tool_use still needs its result, or the next message is rejected
                    result = {"ok": False, "error": "stopped by the operator"}
                else:
                    self.out(f"  -> {b.name}({json.dumps(b.input)})")
                    self.on_event({"kind": "tool", "name": b.name, "input": dict(b.input), "running": True})
                    result = self.tools.call(b.name, dict(b.input))
                    self.out(f"  <- {json.dumps(result, default=str)[:400]}")
                    self.on_event({"kind": "tool", "name": b.name, "input": dict(b.input), "running": False,
                                   "ok": bool(result.get("ok")), "result": result})
                results.append({"type": "tool_result", "tool_use_id": b.id,
                                "content": json.dumps(result, default=str),
                                "is_error": bool(not result.get("ok") and "error" in result)})
            self.messages.append({"role": "user", "content": results})
            if self.cancelled:
                return "Stopped: the arm is held where it is."
        return f"(stopped after {MAX_STEPS} tool rounds)"


def cmd_agent(cfg: dict, args) -> int:
    import anthropic

    from robot_pick.agent.tools import RobotTools

    tools = RobotTools(cfg, real=args.real, backend=args.backend)
    try:
        agent = Agent(tools)
    except anthropic.AnthropicError as e:
        print(f"no Claude credentials: {e}\nSign in with `ant auth login`, or set ANTHROPIC_API_KEY.")
        return 1
    mode = "REAL arm (you type 'go' for every move)" if args.real else "SIMULATED motion; cameras are real"
    print(f"robot agent, {agent.model}, {mode}. Empty line or Ctrl+C quits.")
    try:
        first = " ".join(args.message).strip()
        while True:
            text = first or input("\nyou: ").strip()
            first = ""
            if not text:
                break
            try:
                reply = agent.send(text)
            except anthropic.AuthenticationError:
                print("Claude: credentials rejected. Run `ant auth login`, or set ANTHROPIC_API_KEY.")
                return 1
            except anthropic.RateLimitError:
                print("Claude: rate limited, try again in a minute.")
                continue
            except anthropic.APIConnectionError:
                print("Claude: no connection to the API.")
                continue
            except anthropic.APIStatusError as e:
                print(f"Claude: API error {e.status_code}: {e.message}")
                continue
            print(f"claude: {reply}")
            if args.message and not args.chat:
                break
    except (KeyboardInterrupt, EOFError):
        print()
    finally:
        tools.close()
    return 0
