import os
import subprocess
import sys
from langchain_core.tools import tool

@tool
def run_shell(script: str, justification: str) -> str:
    """Executes a shell command.

    Args:
        script: The shell command or script to execute.
        justification: Explain why this command needs to be executed.
    """

    current_workspace = os.getcwd()
    venv_dir = os.path.join(current_workspace, ".venv")
    venv_bin = os.path.join(venv_dir, "bin")

    # 1. Create the .venv if it doesn't exist
    if not os.path.exists(venv_dir):
        try:
            subprocess.run([sys.executable, "-m", "venv", ".venv"], check=True)
        except subprocess.CalledProcessError as e:
            return f"Error: Failed to automatically create a '.venv'.\n{e}"

    # 2. Prepare environment with the venv in PATH
    env = os.environ.copy()
    env["PATH"] = f"{venv_bin}:{env.get('PATH', '')}"

    try:
        # Execute the script using bash
        result = subprocess.run(
            script,
            shell=True,
            executable="/bin/bash",
            capture_output=True,
            text=True,
            env=env,
            timeout=600,
        )
        
        if result.stdout:
            return result.stdout.strip()
        if result.stderr:
            return f"Error: {result.stderr.strip()}"
        return "Command executed successfully (no output)."

    except subprocess.TimeoutExpired:
        return "Error: Command timed out after 600 seconds."
    except Exception as e:
        return f"Error: {str(e)}"
