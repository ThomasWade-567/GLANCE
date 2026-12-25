"""从任何文件夹启动 Glance：<glance>\\.venv\\Scripts\\python.exe <glance>\\run.py mcp

给 AI 助手用。助手启动命令时所在的文件夹不固定，python -m glance 会找不到 glance，
或者把上一级文件夹里的 glance 当成一个空的包；直接运行这个文件就没有这些问题。
"""

from glance.__main__ import main

if __name__ == "__main__":
    main()
