import os
from pathlib import Path


class Target:
    def __init__(self, env):
        self.env = env
        self.hopper = "H100_CHECKPOINT" in env
        self.board = "h100" if self.hopper else "a100"
        self.model = "Qwen4-35B-A3B-" + ("FP8" if self.hopper else "INT8")

    def command(self, binary):
        root = Path(self.env[self.board.upper() + "_CHECKPOINT"])
        image = "qwen.h8" if self.hopper else "qwen.a8"
        return ["target/release/" + binary, str(root / image), str(root / "qwen")]

    def server(self):
        return self.command("perence-" + self.board)

    def evaluator(self):
        return self.command("examples/h100-eval" if self.hopper else "a100-eval")


target = Target(os.environ)
