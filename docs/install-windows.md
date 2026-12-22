# Windows Install Guide

**English** | [简体中文](install-windows.zh-CN.md)

Follow the steps in order. Each step tells you how to check it worked.

## 1. Install Python

1. Go to <https://www.python.org/downloads/windows/> and download the latest **Python 3** Windows installer (64-bit). GLANCE needs Python 3.12 or newer.
2. Run the installer. **Make sure to tick "Add python.exe to PATH"** at the bottom, then click Install Now.
3. Check: press `Win + R`, type `cmd`, press Enter, and in the black window type:

   ```
   python --version
   ```

   If you see `Python 3.12` or a higher number, it worked.

## 2. Install Git

1. Go to <https://git-scm.com/download/win>, download and install it, keeping all options at their defaults.
2. Check: open a new `cmd` window and type `git --version`. If you see a version number, it worked.

## 3. Download the GLANCE code

In `cmd`, type:

```
cd %USERPROFILE%\Desktop
git clone https://github.com/ThomasWade-567/glance.git
```

A `glance` folder will appear on your desktop.

## 4. Start GLANCE

Open the `glance` folder and double-click **`start.bat`**.

The first time, it creates a private Python environment (the `.venv` folder: a separate "Python room" whose libraries don't affect anything else on your computer), installs the libraries, and downloads the OCR models. This takes a few minutes and needs internet. Later starts take a few seconds.

Check: a window titled `Choose windows to watch` opens (in Chinese, `选择要观察的窗口`, on a Chinese Windows). What to do there, and how to read the output, is in the [README](../README.md#choose-which-windows-to-watch).

To get the newest code later, run `git pull` inside the `glance` folder, then double-click `start.bat` again.

## Having trouble?

- **`start.bat` says it could not create `.venv`**: Python is missing or "Add python.exe to PATH" was not ticked. Run the Python installer again, choose Modify, and tick it.
- **Installing dependencies failed**: check your internet connection and double-click `start.bat` again.
- **Anything else**: copy the whole error message from the black window and send it to Claude.
