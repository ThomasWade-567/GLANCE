# 安装程序（不用装 Python 和 Git）

`installer/build.py` 做出一个 `GLANCE-Setup-<版本>.exe`（约 100 MB，装好约 350 MB）。普通用户下载后双击，点几下就能打开 Glance 的窗口。

**从 v1.0 起随每个版本发布**，在 [Releases](https://github.com/ThomasWade-567/glance/releases) 页面。测过什么、没测什么见最后一节。

## 用的人看到什么

1. 双击 `GLANCE-Setup-<版本>.exe`。安装程序还没有代码签名，Windows 会弹出蓝色的「Windows 已保护你的电脑」：点「更多信息」，再点「仍要运行」。
   电脑开着「智能应用控制」（部分新装的 Windows 11）时没有「仍要运行」，装不了，请改用 [源码安装](../docs/install-windows.zh-CN.md)。
2. 不需要管理员权限，只装给当前用户，固定装在 `%LOCALAPPDATA%\Programs\Glance`。
3. 桌面和开始菜单会有 **Glance**；开始菜单里还有 **连接 AI 助手**（打开一份说明，里面是可以直接复制的连接命令，路径已经填好）和 **卸载 Glance**。
4. 更新：下载新的安装程序再装一次。设置、记录、模型都会保留。窗口里的「检查更新」在这种安装方式下用不了，它会提示去 GitHub 下载。
5. 卸载时会问要不要连设置、记录、模型一起删，默认留下。

设置（`glance-config.json`）、记录（`logs`）、模型（`models`）、插件（`plugins`）都在安装文件夹里，和用源码装时一样。

## 怎么打包

要联网，Windows 和 Linux 都行，不需要付费的东西：

```
pip install -U pip setuptools wheel  # 任何 Python 3.12 以上；Linux 上请用虚拟环境，系统自带的 setuptools 太旧会失败
apt install nsis                     # Windows 上装 https://nsis.sourceforge.io
python installer/build.py            # 几分钟，结果在 dist 文件夹
python installer/build.py --no-setup # 只要装好后的文件夹（build/installer/app），不做 exe
```

改了根目录的 `requirements.txt` 以后，同步改 `installer/requirements.in`，再重新生成锁定文件（要先装 [uv](https://docs.astral.sh/uv/)），然后重跑测试：

```
cd installer
uv pip compile requirements.in --python-platform x86_64-pc-windows-msvc --python-version 3.13 --generate-hashes --no-annotate --no-header -o requirements.lock
```

## 为什么这样做

- **自带一份 Python，不用 PyInstaller 之类编译成 exe。** Glance 会用 `python.exe` 再开一个看屏幕的进程，AI 助手也用它连接，开机启动也是；带上真正的 Python，这些代码一行都不用改。`python.exe` 有 Python 基金会的签名；PyInstaller 做的 exe 则常被杀毒软件误报。
- **Python 来自 python.org 发布在 NuGet 上的包**，不带 tkinter。所以安装版里不能用 `--pick`、`icon-capture`、`rule-capture`（黑窗口里用的选窗口和截图工具）；用到时会提示改用图形界面；图形界面不受影响。
- **和电脑上别的 Python 完全隔开**：`python313._pth` 让它只看自己的文件夹，不受环境变量和用户自己装的库影响。
- **显卡**：带的是 DirectML 版 onnxruntime（N 卡、A 卡、Intel 都行），用不了显卡时自动改用处理器。不需要 `gpu.bat`。
- **模型**：认字的模型在包里，装好不联网就能认字。认东西、画面标签的模型较大，第一次打开那个功能时才下载到 `models` 文件夹。界面会先说要下载多少（显卡有 6 GB 以上显存时约 911 MB，否则约 108 MB），点了才下载。
- **微软 C++ 运行库**放在 `python.exe` 旁边，刚装好的 Windows 没有它时也能启动，不需要管理员权限。
- **下载的东西**（Python 和所有库）都写死了版本和 SHA-256，对不上就停下。
- **许可证**：`THIRD-PARTY-NOTICES.txt` 由脚本从每个库里收集。Glance 自己的使用限制只管 Glance 的代码，不管这些库。

## 已知的限制

- 配置低的电脑按显卡自己的显存判断（见 `glance/gpu.py`），没有测速：显存大但很老的显卡仍会用大模型，可能慢；可以在 `glance-config.json` 里写 `"model": "nano"`。
- 模型从 Hugging Face 和 GitHub 下载，连不上这两个网站的网络下载不了；文字识别不受影响。
- 微软 C++ 运行库的再分发条款要求打包的人有 Visual Studio 的许可（个人可用免费的 Community 版）。自己打包再发给别人的，也要有。
- 只有 64 位（x64）版本。

## 测试情况

在一台 Windows 11 电脑（NVIDIA 显卡）上测过，都正常：

- 安装（不到 20 秒）、从桌面图标打开窗口、卸载（默认留下设置和记录）。
- 用鼠标一步步点完安装界面，包括 Windows 弹的「已保护你的电脑」；托盘图标的暂停和退出；英文 Windows 上的英文界面。
- 认屏幕上的中文和英文，从别的文件夹用 `run.py mcp` 查屏幕内容。
- 下载认东西的模型，并在显卡上打开和运行（没有测认得准不准）。
- 开机启动的命令（没有真的重启电脑）。
- Glance 正在运行时，再次安装会停下，什么都不改；退出后再装，设置、记录、模型都在。
- 放在有中文和空格的文件夹里运行。
- 先告诉下载大小：点「取消」什么都不下载，点「下载并开启」后首页有进度；下载到一半强行关掉，再打开会接着下。
- 模型没下载时，AI 开不了物体识别，会请用户来开。
- 假装显存只有 2 GB：改用小模型，用处理器认字，都能正常认（没有在真的小显卡上测过）。
- 不用安装包、直接运行代码：认字、认东西的模型在 AMD 核显上也能跑，结果和 NVIDIA 显卡差不多，速度约是它的一半（默认会挑快的那块显卡）。

在 Linux 上用 Wine 模拟 Windows 另外测过：用户自己装的库里有坏掉的同名库时不受影响；没有显卡时自动改用处理器；中文和英文的安装界面；
卸载时，指向别的 Glance 的开机启动不会被删；没有设置就用黑窗口模式时的提示。

**还没测**：别的杀毒软件的反应、Windows 10、没有 WebView2 或 C++ 运行库的电脑、
只有 A 卡或 Intel 显卡的电脑、真的重启电脑。
