import subprocess
import sys
import os


def main():
    gui_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gui.py")
    subprocess.run([sys.executable, "-m", "streamlit", "run", gui_path])


if __name__ == "__main__":
    main()
