"""Launcher for the AgriFusionAI Interactive Streamlit Frontend.

Run:
    python run_app.py
"""

import os
import subprocess
import sys
from pathlib import Path


def main():
    root_dir = Path(__file__).parent.resolve()
    os.chdir(root_dir)

    app_path = root_dir / "app" / "main.py"
    if not app_path.exists():
        print(f"Error: Could not find application entrypoint at {app_path}")
        sys.exit(1)

    # Prioritize project virtual environment Python if available
    venv_py = root_dir / ".venv" / "Scripts" / "python.exe"
    if not venv_py.exists():
        venv_py = root_dir / ".venv" / "bin" / "python"
    
    if venv_py.exists():
        python_exe = str(venv_py)
    else:
        python_exe = sys.executable

    port = "8501"
    for i, arg in enumerate(sys.argv):
        if arg == "--port" and i + 1 < len(sys.argv):
            port = sys.argv[i + 1]

    cmd = [
        python_exe,
        "-m",
        "streamlit",
        "run",
        str(app_path),
        "--server.port",
        port,
        "--browser.gatherUsageStats",
        "false",
    ]

    print("=" * 70)
    print("🌾 AgriFusionAI: Launching Interactive Decision Support Frontend")
    print(f"Directory: {root_dir}")
    print(f"Python:    {python_exe}")
    print(f"URL:       http://localhost:{port}")
    print(f"Command:   {' '.join(cmd)}")
    print("=" * 70)

    try:
        subprocess.run(cmd, check=True)
    except KeyboardInterrupt:
        print("\n[AgriFusionAI] Server stopped by user.")


if __name__ == "__main__":
    main()
