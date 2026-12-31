; GLANCE 的安装程序。由 build.py 调用（它传进 VERSION、APP、OUT、SIZE_KB），不要单独运行。
; 只装给当前用户：不需要管理员权限，文件夹可写，设置和记录像以前一样放在 Glance 文件夹里。
Unicode true
!include MUI2.nsh
!include LogicLib.nsh
!include x64.nsh
!include WinVer.nsh
!include StrFunc.nsh
${Using:StrFunc} UnStrStr

!define NAME "Glance"
!define UNINST "Software\Microsoft\Windows\CurrentVersion\Uninstall\Glance"
!define RUN "Software\Microsoft\Windows\CurrentVersion\Run"
!define WEBVIEW "Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}"

Name "${NAME}"
OutFile "${OUT}"
RequestExecutionLevel user
SetCompressor /SOLID lzma
ManifestDPIAware true
BrandingText "GLANCE ${VERSION}"
VIProductVersion "${VERSION}.0"
VIAddVersionKey "ProductName" "GLANCE"
VIAddVersionKey "FileDescription" "GLANCE Setup"
VIAddVersionKey "FileVersion" "${VERSION}"
VIAddVersionKey "ProductVersion" "${VERSION}"
VIAddVersionKey "LegalCopyright" "See LICENSE"

!define MUI_ICON "${__FILEDIR__}\glance.ico"
!define MUI_UNICON "${__FILEDIR__}\glance.ico"
!define MUI_ABORTWARNING
!define MUI_FINISHPAGE_RUN
!define MUI_FINISHPAGE_RUN_FUNCTION Launch
!define MUI_FINISHPAGE_RUN_TEXT "$(OpenNow)"
!insertmacro MUI_PAGE_LICENSE "${APP}\LICENSE"
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_LANGUAGE "English"
!insertmacro MUI_LANGUAGE "SimpChinese"

LangString OpenNow ${LANG_ENGLISH} "Open Glance"
LangString OpenNow ${LANG_SIMPCHINESE} "打开 Glance"
LangString Running ${LANG_ENGLISH} "Glance is still running. Quit it with the eye icon next to the clock, close AI assistants connected to it, then click Retry."
LangString Running ${LANG_SIMPCHINESE} "Glance 还开着。请从右下角的眼睛图标退出，并关掉连着它的 AI 助手，然后点「重试」。"
LangString TooOld ${LANG_ENGLISH} "Glance needs 64-bit Windows 10 or 11."
LangString TooOld ${LANG_SIMPCHINESE} "Glance 需要 64 位的 Windows 10 或 11。"
LangString NoWebView ${LANG_ENGLISH} "The Glance window needs Microsoft Edge WebView2, which this PC doesn't have. Open Microsoft's download page?"
LangString NoWebView ${LANG_SIMPCHINESE} "Glance 的窗口要用微软的 Edge WebView2，这台电脑上没有。现在打开微软的下载页面吗？"
LangString Connect ${LANG_ENGLISH} "Connect an AI assistant"
LangString Connect ${LANG_SIMPCHINESE} "连接 AI 助手"
LangString Remove ${LANG_ENGLISH} "Uninstall Glance"
LangString Remove ${LANG_SIMPCHINESE} "卸载 Glance"
LangString Forget ${LANG_ENGLISH} "Also delete your Glance settings, downloaded models and saved records (they can contain text from your screen)?$\n$\nNo = keep them in $INSTDIR"
LangString Forget ${LANG_SIMPCHINESE} "要把 Glance 的设置、下载的模型和保存的记录也删掉吗？记录里可能有屏幕上出现过的文字。$\n$\n选「否」会留在 $INSTDIR"

; python.exe、pythonw.exe 正在运行时不能写，用这个判断 Glance 有没有关
!macro WaitClosed UN
Function ${UN}WaitClosed
  again:
  StrCpy $1 0
  ${If} ${FileExists} "$INSTDIR\python\python.exe"
    ClearErrors
    FileOpen $0 "$INSTDIR\python\python.exe" a
    ${If} ${Errors}
      StrCpy $1 1
    ${Else}
      FileClose $0
    ${EndIf}
  ${EndIf}
  ${If} ${FileExists} "$INSTDIR\python\pythonw.exe"
    ClearErrors
    FileOpen $0 "$INSTDIR\python\pythonw.exe" a
    ${If} ${Errors}
      StrCpy $1 1
    ${Else}
      FileClose $0
    ${EndIf}
  ${EndIf}
  ${If} $1 = 1
    MessageBox MB_RETRYCANCEL|MB_ICONEXCLAMATION "$(Running)" /SD IDCANCEL IDRETRY again
    SetErrorLevel 2
    Quit
  ${EndIf}
FunctionEnd
!macroend
!insertmacro WaitClosed ""
!insertmacro WaitClosed "un."

; 只删安装程序放进去的东西。设置、记录、模型、插件、图标包、规则包是用户的，不动
!macro RemoveProgram
  RMDir /r "$INSTDIR\python"
  RMDir /r "$INSTDIR\glance"
  Delete "$INSTDIR\run.py"
  Delete "$INSTDIR\connect_ai.py"
  Delete "$INSTDIR\glance.ico"
  Delete "$INSTDIR\LICENSE"
  Delete "$INSTDIR\README.md"
  Delete "$INSTDIR\README.zh-CN.md"
  Delete "$INSTDIR\THIRD-PARTY-NOTICES.txt"
!macroend

Function .onInit
  StrCpy $INSTDIR "$LOCALAPPDATA\Programs\Glance" ; 固定的位置：更新和卸载会删里面的 python、glance 文件夹，不能让人选到别的地方
  ${IfNot} ${RunningX64}
  ${OrIfNot} ${AtLeastWin10}
    MessageBox MB_OK|MB_ICONSTOP "$(TooOld)" /SD IDOK
    Abort
  ${EndIf}
FunctionEnd

Section
  Call WaitClosed
  !insertmacro RemoveProgram ; 装新版本时先清掉旧的程序文件
  SetOutPath "$INSTDIR"
  File /r "${APP}\*"
  WriteUninstaller "$INSTDIR\uninstall.exe"

  ; 快捷方式的「起始位置」就是 SetOutPath 的文件夹，Glance 在那里找设置和记录
  RMDir /r "$SMPROGRAMS\Glance" ; 上次可能是用另一种语言装的，名字不一样
  CreateDirectory "$SMPROGRAMS\Glance"
  CreateShortcut "$SMPROGRAMS\Glance\Glance.lnk" "$INSTDIR\python\pythonw.exe" "-m glance gui" "$INSTDIR\glance.ico"
  CreateShortcut "$SMPROGRAMS\Glance\$(Connect).lnk" "$INSTDIR\python\pythonw.exe" '"$INSTDIR\connect_ai.py"' "$INSTDIR\glance.ico"
  CreateShortcut "$SMPROGRAMS\Glance\$(Remove).lnk" "$INSTDIR\uninstall.exe"
  CreateShortcut "$DESKTOP\Glance.lnk" "$INSTDIR\python\pythonw.exe" "-m glance gui" "$INSTDIR\glance.ico"

  WriteRegStr HKCU "${UNINST}" "DisplayName" "Glance"
  WriteRegStr HKCU "${UNINST}" "DisplayVersion" "${VERSION}"
  WriteRegStr HKCU "${UNINST}" "DisplayIcon" "$INSTDIR\glance.ico"
  WriteRegStr HKCU "${UNINST}" "InstallLocation" "$INSTDIR"
  WriteRegStr HKCU "${UNINST}" "UninstallString" '"$INSTDIR\uninstall.exe"'
  WriteRegStr HKCU "${UNINST}" "QuietUninstallString" '"$INSTDIR\uninstall.exe" /S'
  WriteRegDWORD HKCU "${UNINST}" "EstimatedSize" ${SIZE_KB}
  WriteRegDWORD HKCU "${UNINST}" "NoModify" 1
  WriteRegDWORD HKCU "${UNINST}" "NoRepair" 1

  ReadRegStr $0 HKLM "SOFTWARE\WOW6432Node\${WEBVIEW}" "pv"
  ${If} $0 == ""
    ReadRegStr $0 HKCU "Software\${WEBVIEW}" "pv"
  ${EndIf}
  ${If} $0 == ""
  ${OrIf} $0 == "0.0.0.0"
    MessageBox MB_YESNO|MB_ICONQUESTION "$(NoWebView)" /SD IDNO IDNO done
    ExecShell "open" "https://go.microsoft.com/fwlink/p/?LinkId=2124703"
    done:
  ${EndIf}
SectionEnd

Function Launch
  SetOutPath "$INSTDIR"
  Exec '"$INSTDIR\python\pythonw.exe" -m glance gui'
FunctionEnd

Function un.onInit
  StrCpy $INSTDIR "$LOCALAPPDATA\Programs\Glance"
FunctionEnd

Section "Uninstall"
  Call un.WaitClosed
  !insertmacro RemoveProgram
  ; 两种语言的名字都删：装和卸时用的语言可能不一样
  RMDir /r "$SMPROGRAMS\Glance"
  Delete "$DESKTOP\Glance.lnk"
  ; 「开机时启动」只在指向这一份 Glance 时才删，电脑上可能还有一份用 git 装的
  ReadRegStr $0 HKCU "${RUN}" "Glance"
  ${UnStrStr} $1 $0 "$INSTDIR\"
  ${If} $1 != ""
    DeleteRegValue HKCU "${RUN}" "Glance"
  ${EndIf}
  DeleteRegKey HKCU "${UNINST}"
  Delete "$INSTDIR\uninstall.exe"
  MessageBox MB_YESNO|MB_ICONQUESTION|MB_DEFBUTTON2 "$(Forget)" /SD IDNO IDNO keep
    Delete "$INSTDIR\glance-config.json"
    RMDir /r "$INSTDIR\logs"
    RMDir /r "$INSTDIR\models"
  keep:
  SetOutPath "$TEMP"
  RMDir "$INSTDIR" ; 空了才会删掉
SectionEnd
