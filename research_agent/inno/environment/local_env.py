import os
import subprocess
from dataclasses import dataclass


@dataclass
class LocalConfig:
    workplace_name: str
    local_root: str = ""

    def __post_init__(self):
        if not self.local_root:
            self.local_root = os.getcwd()


class LocalEnv:
    """Drop-in replacement for DockerEnv that runs commands locally via subprocess."""

    def __init__(self, local_root: str, workplace_name: str):
        self.workplace_name = workplace_name
        self.local_workplace = os.path.join(local_root, workplace_name)
        self.docker_workplace = f"/{workplace_name}"
        os.makedirs(self.local_workplace, exist_ok=True)

    def init_container(self):
        pass

    def run_command(self, command: str, stream_callback=None) -> dict:
        # Remap paths that agents write as /<workplace_name>/... to local filesystem
        command = command.replace(self.docker_workplace + "/", self.local_workplace + "/")
        command = command.replace(self.docker_workplace, self.local_workplace)

        result = subprocess.run(
            command,
            shell=True,
            cwd=self.local_workplace,
            capture_output=True,
            text=True,
        )
        output = result.stdout
        if result.stderr:
            output += result.stderr
        if stream_callback:
            stream_callback(output)
        return {"status": result.returncode, "result": output}

    def stop_container(self):
        pass
