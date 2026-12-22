# Windows 安装指南

[English](install-windows.md) | **简体中文**

按顺序做就行，每一步都有检查方法。

## 1. 安装 Python

1. 打开 <https://www.python.org/downloads/windows/>，下载最新的 **Python 3** Windows installer (64-bit)。Glance 需要 Python 3.12 或更新版本。
2. 运行安装程序，**一定要勾选最下面的 "Add python.exe to PATH"**，然后点 Install Now。
3. 检查：按 `Win + R`，输入 `cmd` 回车，在黑色窗口里输入：

   ```
   python --version
   ```

   看到 `Python 3.12` 或更高的版本号就成功了。

## 2. 安装 Git

1. 打开 <https://git-scm.com/download/win>，下载并安装，选项全部保持默认。
2. 检查：重新打开一个 `cmd` 窗口，输入 `git --version`，能看到版本号就成功了。

## 3. 下载 Glance 代码

在 `cmd` 里输入：

```
cd %USERPROFILE%\Desktop
git clone https://github.com/ThomasWade-567/glance.git
```

桌面上会出现一个 `glance` 文件夹。

## 4. 启动 Glance

打开 `glance` 文件夹，双击 **`start.bat`**。

第一次会建一个专用的 Python 环境（`.venv` 文件夹，相当于一个独立的「Python 小房间」，里面装的库不影响电脑上的其他程序），安装需要的库，再下载 OCR 模型。要几分钟，需要联网。以后启动只要几秒。

检查：弹出「选择要观察的窗口」就成功了。里面怎么选、输出怎么看，见 [README](../README.zh-CN.md#选择要观察的窗口)。

以后想更新到最新代码：在 `glance` 文件夹里运行 `git pull`，再双击 `start.bat`。

## 遇到问题？

- **`start.bat` 说无法创建 `.venv`**（could not create .venv）：没装 Python，或者没勾 "Add python.exe to PATH"。重新运行 Python 安装程序，选 Modify，把它勾上。
- **安装依赖失败**（Installing dependencies failed）：检查网络，再双击一次 `start.bat`。
- **其他问题**：把黑色窗口里的报错整段复制给 Claude 就行。
