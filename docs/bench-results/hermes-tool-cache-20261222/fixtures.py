"""Print synthetic requests for the CPU-only prompt replay test."""
import json


def body(num):
    tools = []
    for i in range(70):
        tools.append({
            "type": "function",
            "function": {
                "name": f"review_{i}",
                "description": ("Inspect the requested item and report its status. "
                                "Use the specified project and include its file name. ") * 5,
                "parameters": {
                    "type": "object",
                    "properties": {"name": {"type": "string", "description": "item to inspect"}},
                    "required": ["name"],
                },
            },
        })
    instructions = ("You are a project assistant. Check each release for the user.\n"
                    + "Keep release notes accurate and concise.\n" * 315)
    messages = [
        {"role": "system", "content": instructions},
        {"role": "user", "content": "Review the results and return only the final project status."},
    ]
    for i in range(num):
        call = {
            "id": f"call_{i}", "type": "function",
            "function": {"name": f"review_{i%70}", "arguments": json.dumps({"name": f"item_{i}"})},
        }
        messages.append({
            "role": "assistant", "content": "",
            "reasoning_content": "I should inspect the latest item before making a decision. " * 17,
            "tool_calls": [call],
        })
        messages.append({
            "role": "tool", "tool_call_id": call["id"],
            "content": "".join(f"Item {i}-{j} has passed the project review and is ready to ship.\n"
                               for j in range(70)),
        })
    messages.append({"role": "user", "content": "Iteration 0. Answer with only the word BLUE."})
    return dict(messages=messages, tools=tools, reasoning={"enabled": True, "effort": "medium"},
                max_tokens=0, stream=True)


if __name__ == "__main__":
    for n in (0, 24, 64):
        print(json.dumps(body(n)))
