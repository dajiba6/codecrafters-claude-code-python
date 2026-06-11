import argparse
import json
import os
import subprocess
import sys

from openai import OpenAI

API_KEY = os.getenv("OPENROUTER_API_KEY")
BASE_URL = os.getenv("OPENROUTER_BASE_URL", default="https://openrouter.ai/api/v1")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-p", required=True)
    args = p.parse_args()

    if not API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set")

    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
    history = [{"role": "user", "content": args.p}]
    model = "anthropic/claude-haiku-4.5"

    ################################

    def call_llm(history: list):
        return client.chat.completions.create(
            model=model,
            messages=history,
            tools=describe_tools(),
        )

    def read_tool(args: dict):
        print("[tool] reading.", file=sys.stderr)
        with open(args["file_path"]) as f:
            return f.read()

    def write_tool(args: dict):
        print("[tool] writing.", file=sys.stderr)
        with open(args["file_path"], "w") as f:
            f.write(args["content"])
        return "[tool] write done."

    def bash_tool(args: dict):
        print("[tool] bash.", file=sys.stderr)
        result = subprocess.run(
            args["command"],
            shell=True,
            capture_output=True,
            text=True,
        )
        return result.stdout

    TOOLS = {
        "Read": {
            "description": "Read and return the contents of a file",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "The path to the file to read",
                    }
                },
                "required": ["file_path"],
            },
            "execute": read_tool,
        },
        "Write": {
            "description": "Write content to a file",
            "parameters": {
                "type": "object",
                "required": ["file_path", "content"],
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "The path of the file to write to",
                    },
                    "content": {
                        "type": "string",
                        "description": "The content to write to the file",
                    },
                },
            },
            "execute": write_tool,
        },
        "Bash": {
            "description": "Execute a shell command",
            "parameters": {
                "type": "object",
                "required": ["command"],
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The command to execute",
                    }
                },
            },
            "execute": bash_tool,
        },
    }

    def describe_tools():
        return [
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": spec["description"],
                    "parameters": spec["parameters"],
                },
            }
            for name, spec in TOOLS.items()
        ]

    def execute_tool(tool, args):
        fn = TOOLS.get(tool)
        if fn is None:
            return "Error: unknow tool!"
        return fn["execute"](json.loads(args))

    while True:
        chat = call_llm(history)
        message = chat.choices[0].message

        if not chat.choices or len(chat.choices) == 0:
            raise RuntimeError("no choices in response")
            break

        print("Logs from your program will appear here!", file=sys.stderr)

        assistant_msg = {
            "role": "assistant",
            "content": message.content,
        }
        tool_calls = chat.choices[0].message.tool_calls

        if tool_calls:
            assistant_msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": tc.type,
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in tool_calls
            ]

            history.append(assistant_msg)
            for tool_call in tool_calls:
                name = tool_call.function.name
                arguments = tool_call.function.arguments
                id = tool_call.id
                result = execute_tool(name, arguments)
                history.append({"role": "tool", "tool_call_id": id, "content": result})
        else:
            print(message.content)
            break


if __name__ == "__main__":
    main()
