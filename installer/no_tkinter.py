"""安装包里的 tkinter.py：自带的 Python 没有 tkinter，用到它时说清楚怎么办，而不是报一大段错。"""

raise SystemExit("安装版的 Glance 不带黑窗口里的选窗口、截图工具。请先从桌面的 Glance 图标打开，在「观察范围」页里选好；截图工具请用源码安装。\n"
                 "The installed GLANCE has no window picker or capture tools for the command line. Open GLANCE from its desktop icon and use the "
                 "\"What to watch\" page; for the capture tools, install from source.")
