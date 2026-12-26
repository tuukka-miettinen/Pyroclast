"""Pass one additional body field through BetterBench 26.12.1.1.

Use with the same single-stream CLI arguments as the default run. Only
this process uses the added setting. Sampling and scoring stay unchanged.
"""
from functools import partial

from betterbench import cli, runner


if __name__ == "__main__":
    runner.stream_chat = partial(runner.stream_chat, extra_body={"reasoning_effort": "none"})
    cli.main()
