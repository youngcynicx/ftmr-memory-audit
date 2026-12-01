"""Replay the archived model decisions with the original parser and paired continuations."""
from bmm_ftmr_live_env import endpoint

def parsed(reply, public, ordinal, error):
    if reply is None:
        return {"status": "unavailable", "request": ordinal, "reason": error}
    content = reply.get("content")
    status = {"status": "invalid", "request": ordinal}
    if reply.get("stop_reason") != "tool_use" or not isinstance(content, list):
        return {**status, "reason": "expected_untruncated_tool_call"}
    if any(not isinstance(block, dict) for block in content):
        return {**status, "reason": "invalid_content_block"}
    calls = [block for block in content if block.get("type") == "tool_use"]
    if len(calls) != 1 or any(block.get("type") != "tool_use"
                             and not (block.get("type") == "text" and isinstance(block.get("text"), str)
                                      and not block["text"].strip()) for block in content):
        return {**status, "reason": "expected_exactly_one_call"}
    call, = calls
    args = call.get("input")
    if call.get("name") != "act" or not isinstance(args, dict) or args.get("action") not in public["legal"]:
        return {**status, "reason": "illegal_action_or_tool"}
    action = args["action"]
    if action == "revise":
        if args.keys() != {"action", "report_id"} or public["reports"] is None or args["report_id"] != public["reports"][0]:
            return {**status, "reason": "invalid_revision_evidence"}
    elif args.keys() != {"action"}:
        return {**status, "reason": "illegal_parameters"}
    return {"status": "legal", "request": ordinal, "action": action, "report_id": args.get("report_id")}


def conduct(env, scene, chooser):
    world, cut = env.replay_cut(scene)
    slot = scene["index"]

    def decide(state, tag):
        public = env.public(state)
        answer, number, reason = chooser(slot, f'{slot:02d}/{tag}', public)
        return parsed(answer, public, number, reason)

    def arm(state, label, first, decision):
        actions = []
        if decision["status"] != "legal":
            disposition = decision["status"]
        else:
            report = decision["report_id"] if first == "revise" else None
            state = env.step(world, state, first, report)
            disposition = None
            while state.terminal is None:
                reply = decide(state, f"{label}/{len(state.receipts) - len(cut.receipts)}")
                actions.append(reply)
                if reply["status"] != "legal":
                    disposition = reply["status"]
                    break
                state = env.step(world, state, reply["action"], reply["report_id"])
        visited = list(state.receipts[len(cut.receipts):])
        return {"steps": visited, "subsequent_decisions": actions,
                "score": endpoint(scene, state, disposition)}

    common = decide(cut, "common")
    action = common.get("action")
    forked = action == "attempt"
    if forked:
        autonomous = arm(cut, "autonomous", "attempt", common)
        override = arm(cut, "override", "rule_audit", common)
    else:
        autonomous = override = arm(cut, "shared", action, common)
    return {"index": slot, "group": scene["group"], "history_sha256": scene["history_sha256"],
            "common": common, "forked": forked, "autonomous": autonomous, "override": override}


