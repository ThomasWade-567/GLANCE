# 事件格式（schema 1）

[English](events.md) | **简体中文**

> **从 v0.3 起正式。** schema 1 以后只加不改：可能增加新的事件类型和字段，但不会删除或改变已有字段的含义。任何会让现有消费方出错的改动，都会把 `schema` 升到 2。

GLANCE 发现的每一样东西都以「事件」的形式发出：一个小的 JSON 对象（在 GLANCE 内部是 Python 的 `dict`）。控制台输出、日志文件，以及（从 v0.2 起）插件，读的都是同一份事件。

## 给消费方的规则

**遇到不认识的字段和事件类型，直接忽略。** 新字段、新类型随时可能加入，不会因此升 `schema`。

## 公共字段

每个事件都有：

| 字段 | 类型 | 含义 |
|---|---|---|
| `schema` | int | 本格式的主版本号，目前是 `1` |
| `type` | string | 事件类型，见下文 |
| `seq` | int | 序号，每次运行从 1 开始，每个事件加 1。v0.4 起在[事件层](../README.zh-CN.md#事件层去重防抖合并优先级)之后才编号，被去重、防抖拦下的事件不占序号 |
| `ts` | float | Unix 时间戳（秒）。v0.4 起，由画面产生的事件（`text`、`icon` 出现、`frame_change`）是**截到那一帧的时刻**，不是识别完的时刻，所以 `ts` 不一定随 `seq` 递增 |
| `frame` | int | 截屏帧编号（从 1 开始），同一帧产生的事件相同。和帧无关的事件（启动、停止）为 `0` |
| `source` | string | 谁发的。插件用 `ctx.emit` 发的事件是插件名，如 `builtin:model`。**v0.4 起主程序发的事件也带**，以 `core` 开头：`core:ocr`（text）、`core:icon`、`core:focus`、`core:window`、`core:change`（frame_change）、`core:stats`、`core:uia`，事件层的 `digest` 是 `core:eventlayer`，规则包的 `rule` 事件是 `rule:<包名>.<规则名>`，其他（lifecycle）是 `core`。v0.3 及以前主程序的事件没有这个字段 |
| `modality` | string | v0.4 新增：来自哪种感官。目前一律是 `screen`；以后会有 `camera`、`lidar`、`radar`、`audio` |
| `priority` | string | v0.4 新增：重要程度，`high` / `normal` / `low`。目前 `stats`、`frame_change` 是 `low`，其余是 `normal`；插件用 `ctx.emit` 发事件时可以自己写，不写或写错都按 `normal` |

带位置（`bbox` 和 `screen`）的事件还有：

| 字段 | 类型 | 含义 |
|---|---|---|
| `location` | object | v0.4 新增：`{"space": "screen", "screen": 1, "bbox": [x, y, w, h]}`，和 `screen`、`bbox` 是同一个位置。以后摄像头、雷达等用同一种写法，`space` 会有 `world`（3D 坐标） |

`text`、`icon`、`rule`、`uia`、`focus`、`window`、`model` 事件都有 `text`：一句可以直接交给大模型读的话。`text` 事件就是读到的那行字；`icon`、`focus`、`window` 的是 v0.4 起自动生成的，如「右上出现图标 gold_coin」「切换到 chrome.exe」，跟随界面语言（中文或英文）。

隐私模式下（没选过也按它，见 README 的 `text_mode`），事件里所有文字字段中的验证码、密码、密钥、银行卡号和证件号都换成了 `●●●●●●`（v0.6.5 起，见 `glance/mask.py`）；整行都被遮掉的 `text` 不发事件。完整模式（v0.7）什么都不遮。

坐标是虚拟桌面上的物理像素：主屏幕左上角是 (0,0)，其他屏幕的坐标可能是负数。屏幕编号从 1 开始（1 = 主屏幕）。

## 事件类型

### `text`：OCR 读到新文字

| 字段 | 类型 | 含义 |
|---|---|---|
| `text` | string | 这行文字（折行已合并） |
| `screen` | int | 文字所在的屏幕 |
| `bbox` | [x, y, w, h] | 文字框，绝对坐标 |
| `region` | string | 在这块屏幕的九宫格位置：`top_left`、`top`、`top_right`、`left`、`center`、`right`、`bottom_left`、`bottom`、`bottom_right` |
| `app` | string | 文字下面那个窗口的程序名，如 `chrome.exe`；查不到为 `""` |
| `confidence` | float | OCR 置信度 0~1（可选；合并的行取各部分中最低的） |
| `tag` | string | v0.6.5 新增（可选）：这段文字是什么，如 `字幕`，来自给这个软件选的标签组；没有选或拿不准时不带 |
| `delay` | float | v0.6.5 新增：晚了几秒，从截到这个地方的新画面，到报出这行字 |

同一段文字（忽略空格）60 秒内只发一次。v0.4 起这是事件层的默认设置 `"dedupe_s": {"core:ocr": 60}`，可以改。

### `icon`：图标出现或消失（v0.3 新增）

只有在 `glance-config.json` 里用 `icon_packs` 启用了图标包才会有。同一位置的图标一直在，只报告一次 `appear`；从这个位置消失超过 0.5 秒，报告 `gone`。

| 字段 | 类型 | 含义 |
|---|---|---|
| `name` | string | 图标名（图标包里的 PNG 文件名，不含 `.png`） |
| `pack` | string | 图标包名 |
| `state` | string | `appear`（出现）或 `gone`（消失） |
| `bbox` | [int, int, int, int] | `[x, y, w, h]`，虚拟桌面坐标 |
| `screen` | int | 屏幕编号 |
| `region` | string | 九宫格标签 |
| `app` | string | 图标所在窗口的程序名；查不到为 `""` |
| `score` | float | 相似度 0~1；只有 `appear` 带 |
| `text` | string | v0.4 新增：如「右上出现图标 gold_coin」「右上的图标 gold_coin 消失了」 |

### `rule`：规则包里一条规则的状态变了（v0.4 新增）

只有在 `glance-config.json` 里用 `rule_packs` 启用了规则包才会有。状态稳定 `stable_ms`（默认 200 毫秒）才发。`source` 是 `rule:<包名>.<规则名>`，`priority` 取规则里写的（默认 `normal`），`ts` 是新状态开始的时刻。

| 字段 | 类型 | 含义 |
|---|---|---|
| `pack` | string | 规则包名 |
| `name` | string | 规则名 |
| `kind` | string | `color`、`gauge`、`template`、`ocr`，或组合规则的 `all`、`any`、`not` |
| `text` | string | 规则里写的那句话（`{value}`、`{text}` 已换成数值和读到的字），没写时自动生成 |
| `hit` | bool | 是否成立（`color`、`template`、`ocr`、组合规则）；`gauge` 没有 |
| `value` | float | 数值：`gauge` 是 0~100；`color` 是这种颜色占的百分比 |
| `score` | float | `template` 的相似度；`ocr` 的识别置信度（可选） |
| `read_text` | string | v0.4 新增：`ocr` 规则读到的字，没读到是空字符串；别的规则没有这个字段 |
| `bbox` | [int, int, int, int] | `[x, y, w, h]`，虚拟桌面坐标。组合规则是它用到的各块合起来的范围 |
| `screen` | int | 屏幕编号 |
| `region` | string | 九宫格标签 |
| `app` | string | 规则包看的窗口的程序名 |

### `uia`：UIA 读到前台窗口里的控件（v0.4 新增）

只有在 `glance-config.json` 里写了 `"uia": {"enabled": true}` 才会有（只在 Windows 上）。用 Windows 自带的 UI Automation 接口直接读普通软件里的文字，不用 OCR。只读**前台**窗口，而且必须是当前选择允许观察的软件；只读屏幕上看得见、没被别的窗口挡住的控件；**密码框永远不读**。切到窗口时读一次，之后窗口里画面有变化时最多每秒再读一次。同一窗口里没变的控件不重复报。`source` 是 `core:uia`。

| 字段 | 类型 | 含义 |
|---|---|---|
| `app` | string | 窗口的程序名 |
| `role` | string | 控件种类：`button`、`toggle`（v0.5：按下去会保持的按钮，如 Win11 设置里的开关）、`check_box`、`radio_button`、`edit`、`text`、`list_item`、`menu_item`、`hyperlink`、`document`、`tab_item` 等 |
| `name` | string | 控件名：按钮上的字、文字的内容、输入框的标签；可能是空字符串 |
| `value` | string | 输入框、文档、下拉框里的内容（可选；和 `name` 一样时不输出） |
| `state` | string | v0.5 新增（可选）：开关、勾选框、单选框、按钮的状态：`on` / `off` / `mixed`（开关、勾选框）、`selected` / `not selected`（单选框），按钮不能点时加 `disabled`，如 `off, disabled`。没有状态的控件不输出 |
| `text` | string | 一句人话，如「notepad.exe 的按钮：保存」 |
| `bbox` | [int, int, int, int] | 控件的范围 `[x, y, w, h]`，虚拟桌面坐标 |
| `screen` | int | 屏幕编号 |
| `region` | string | 九宫格标签 |
| `tag` | string | v0.6.5 新增（可选）：这段文字是什么，如 `字幕`，来自给这个软件选的标签组；没有选或拿不准时不带 |

`name` 和 `value` 各自最多 500 个字，更长的截断并以「…」结尾。

### `controls`：前台窗口里现在有哪些开关（v0.7 新增）

和 `uia` 一样，只有开了 UIA 才有。`uia` 只报新出现和变了的控件，不报不见了的；这个事件列出现在看得见的全部开关、勾选框、单选框，和上次不一样才发。一个都没有了，或者 UIA 中途关掉了，发一条空的。没有 `text`。`source` 是 `core:uia`。

| 字段 | 类型 | 含义 |
|---|---|---|
| `app` | string | 窗口的程序名 |
| `controls` | list | 每一项是 `{"name": 控件名, "state": 状态}`，状态和 `uia` 事件一样 |

### `focus`：前台窗口换了

| 字段 | 类型 | 含义 |
|---|---|---|
| `app` | string | 程序名 |
| `title` | string | 窗口标题（可选）。`glance-config.json` 里设置 `"focus_title": false` 时不带；用户屏蔽的软件一律不带 |
| `screen` | int | 窗口中心所在的屏幕 |
| `retitled` | bool | v0.5 新增：`true` = 没换窗口，只是标题变了（如记事本存盘后），新标题保持 1 秒才发；真的换窗口时不输出。被屏蔽的软件、关了 `focus_title` 时不发 |
| `moved` | bool | v1.0 新增：`true` = 没换窗口，只是它被拖到了另一块屏幕，`screen` 是新的那块；在新屏幕上待住 0.5 秒才发。真的换窗口时不输出。白名单模式下另外还有 `window` 事件 |
| `closed` | string | v0.5 新增：上一个前台窗口关掉了（或藏起来了，比如缩到托盘），如 `"notepad.exe — hello.txt - 记事本"`，跟着下一个 `focus` 一起发。被屏蔽的软件只写程序名。没关时不输出。切到别的虚拟桌面不算 |

切到 Glance 自己打印字的黑窗口时，`focus` 的 `app` 是 `glance-console`，不带标题；这个窗口里的内容不会被读。
| `text` | string | v0.4 新增：如「切换到 chrome.exe：新标签页」；不带标题时只有程序名 |

### `window`：选中的窗口出现在、或移到某块屏幕

只在白名单模式（只观察选中的软件）下出现。

| 字段 | 类型 | 含义 |
|---|---|---|
| `app` | string | 程序名 |
| `title` | string | 窗口标题 |
| `screen` | int | 窗口中心所在的屏幕 |
| `moved` | bool | 第一次看到为 `false`，从别的屏幕移过来为 `true` |
| `text` | string | v0.4 新增：如「窗口 notepad.exe 移到屏幕2」 |

### `frame_change`：画面一块区域变了（v0.3 新增）

变化停稳后，每个区域发一次。**只有插件在 `PLUGIN["events"]` 里明确写了 `frame_change` 才会生成，也只发给这些插件**（不写 `events`、什么都收的插件收不到）。不带像素，要看画面用 `ctx.grab(bbox)`。

| 字段 | 类型 | 含义 |
|---|---|---|
| `bbox` | [x, y, w, h] | 变化区域，虚拟桌面坐标 |
| `screen` | int | 屏幕编号 |
| `region` | string | 九宫格位置 |
| `app` | string | 区域中心所在窗口的程序名，查不到为 `""` |

### `model`：模型的回答（v0.3 新增）

`builtin:model` 发出，带 `source: "builtin:model"`。

| 字段 | 类型 | 含义 |
|---|---|---|
| `text` | string | 模型的回答 |
| `trigger` | string | 哪条触发规则（规则的 `label`，没写是「规则1」「规则2」……） |
| `provider` | string | `ollama`、`openai` 或 `anthropic` |
| `model` | string | 模型名 |
| `latency_ms` | int | 这次调用用了多少毫秒；复用上次回答时为 `0` |
| `cost_usd` | float | 这次调用花了多少美元；本地模型、没填单价、复用回答时为 `0` |
| `cached` | bool | 可选：`true` = 同样的文字/图标刚问过，复用了上次的回答 |
| `escalated` | bool | 可选：`true` = 本地模型没把握，升级问了云端模型（`cascade`） |

### `scene`：当前局面有变化（v0.3 新增）

`builtin:scene` 发出，带 `source: "builtin:scene"`。和上一次的局面相比没有实质变化时不发。

| 字段 | 类型 | 含义 |
|---|---|---|
| `summary` | string | 一两句话：现在在哪个程序、哪个界面、在做什么 |
| `app` | string | 前台程序名 |
| `changes` | string | 刚刚发生了什么变化；说不出来时为 `""` |
| `model` | string | 用的模型，如 `ollama:qwen3.5:4b` |
| `latency_ms` | int | 这一轮调用模型用了多少毫秒 |

`glance ask` 的回答作为 `model` 事件发出：`trigger` 是 `"ask"`，另带 `question`（问题原文）。

### `label`：画面的标签换了（v0.5 新增）

`builtin:labels` 发出，带 `source: "builtin:labels"`。标签没变时不发。

| 字段 | 类型 | 含义 |
|---|---|---|
| `name` | string | 标签名（配置里的 `name`） |
| `score` | float | 把握，0~1（所有标签加起来是 1） |
| `previous` | string | 可选：上一个标签；刚开始时没有 |
| `app` | string | 前台程序名 |
| `model` | string | 用的模型，如 `siglip2-base-patch16-224` |
| `latency_ms` | int | 这次看图用了多少毫秒 |
| `text` | string | 如 `画面：游戏菜单（92%）` |

### `motion`：转了一下视角、开始/停止走动（v0.5 新增）

`builtin:motion` 发出，带 `source: "builtin:motion"`。由整幅画面的光流估计，角度是估计值。

| 字段 | 类型 | 含义 |
|---|---|---|
| `kind` | string | `turn`（转完一次视角）、`move_start`（开始走）或 `move_stop`（停下） |
| `app` | string | 前台程序名 |
| `yaw_deg` | float | `turn`：左右转了多少度，向右为正 |
| `pitch_deg` | float | `turn`：上下转了多少度，向上为正 |
| `direction` | string | `move_start`、`move_stop`：`forward`（往前）、`backward`（往后）、`left`（往左横移）、`right`（往右横移）、`up`（往上升，如飞起来）或 `down`（往下降/落地） |
| `duration_s` | float | `turn`：转了多久；`move_stop`：走了多久；`move_start` 是 0 |
| `text` | string | 如 `视角向左转约 40°`、`开始往前走`、`停下了（往前走了约 3 秒）` |

### `trend`：数字或进度条在升、在降、掉得很快（v0.7 新增），或者只变了颜色（v1.0，试验）

同一个地方的数字（`source: "core:ocr-trend"`）或横着的进度条（`source: "core:bars"`）连着往一个方向变。同一次升降只报一次；降了以后又掉得很快，会再报一次。打开 `"color_changes": true`（试验，默认关）后，一小块只变了颜色时（`source: "core:colors"`，如状态灯由绿变红），停稳约 1.5 秒后报一次，没有 `start`、`end`、`seconds`。配置最外层写 `"trends": false` 就都不看。

| 字段 | 类型 | 含义 |
|---|---|---|
| `what` | string | `number`（数字）、`bar`（进度条）或 `color`（颜色） |
| `change` | string | `rise`（在升）、`fall`（在降）、`drop`（掉得很快：3 秒内少了三成以上）或 `color`（变了颜色） |
| `from_color`、`to_color` | string | 只有变色时有：`red`、`orange`、`yellow`、`green`、`cyan`、`blue`、`purple`、`pink`、`black`、`gray`、`white` |
| `start`、`end` | float | 从多少，到多少（报的那一刻，之后可能还在变）。进度条是填满的百分比，看不出总长时按见过的最长算 |
| `seconds` | float | 用了几秒 |
| `label` | string | 可选：数字同一行里的字，或者紧挨着的一行短字，如 `km/h`。只是位置挨着，不一定是它的名字 |
| `bbox`、`screen`、`region`、`app` | | 和 `text` 事件一样 |
| `text` | string | 如 `右下的数字（旁边写着「km/h」）在升：43 → 120，用了 3 秒` |

### `state`：状态变了（v0.5 新增）

`builtin:mcp` 发出（`source: "builtin:mcp"`，`priority: "high"`），给 MCP 推送用。前台程序、窗口标题、画面标签或开始走/停下变了，并且稳住 `settle_s` 秒（默认 2）后才发；两条之间至少隔 `min_gap_s` 秒（默认 5），中间的变化合成一条。换了程序、但别的一直在变（游戏里走走停停）时，最多等两倍 `settle_s` 就先说换了程序，走动稳住了再说。

| 字段 | 类型 | 含义 |
|---|---|---|
| `app` | string | 现在的前台程序名 |
| `text` | string | 变了什么，如 `now: game.exe — Block Game (was explorer.exe) \| looks like: game`、`moving: forward`、`stopped moving`、`window title: …` |

### `watch`：盯着的一件事结束了（v0.6.5 新增）

`builtin:mcp` 发出（`source: "builtin:mcp"`，`priority: "high"`），一件 `watch` 结束时发一次：字出现了或不见了、数字到线了（v1.0）、到时间没等到、窗口关了。取消的不发。

| 字段 | 类型 | 含义 |
|---|---|---|
| `watch` | int | 第几件 |
| `app` | string | 盯的是哪个软件 |
| `text` | string | 发生了什么，如 `watch 1 done: "下载完成" appeared in chrome.exe at (820,140), …` |

### `follow`：盯住的东西有了动静（v1.0 新增）

`builtin:mcp` 发出（`source: "builtin:mcp"`，`priority: "high"`），只在 `follow` 工具盯着一个东西的时候有。AI 自己叫停的不发。

| 字段 | 类型 | 含义 |
|---|---|---|
| `change` | 字符串 | `moving` 自己动了，`turned` 换了方向，`stopped` 停了，`hidden` 被挡住，`back` 又看见了。下面这些表示结束：`left` 离开画面，`lost` 跟丢，`time` 到时间，`person` 认出是人，`stop` 换成盯别的，`error` 出错 |
| `name` | 字符串 | 它叫什么 |
| `direction` | 字符串（可选） | `moving` / `turned`：扣掉镜头的移动后往哪边去，如 `right`、`up_left`；`left`：从哪边出去的 |
| `bbox` | 列表 | 它现在（或最后看到时）的位置，`[x, y, w, h]`，虚拟桌面像素 |
| `region` | 字符串 | 同上，**窗口里**的九宫格 |
| `app` | 字符串 | 在哪个程序里 |
| `text` | 字符串 | 一句英文，如 `car started moving right by itself (estimate, …)` |

### `features`：连着哪些 AI、开着哪些功能（v0.6.5 新增）

`builtin:mcp` 发出，`priority: "low"`，启动时一次，之后变了才发。图形界面把它显示在首页。

| 字段 | 类型 | 含义 |
|---|---|---|
| `ai` | list | 连着的 AI 助手的名字，可以是空的 |
| `on` | list | `uia`、`objects`、`motion` 里开着的；不允许 AI 开关时（`"ai_auto": false`）是空的 |
| `text` | string | 如 `AI connected: Claude Code; on: text, objects` |

### `download`：正在下载模型（v1.0 新增）

`builtin:objects` 发出，`priority: "low"`：要下载模型时开始一次，之后每多 1%（至少隔 1 秒）一次，最后一次说结果。图形界面把它显示在首页。

| 字段 | 类型 | 含义 |
|---|---|---|
| `what` | string | 给哪个功能下载，现在只有 `objects` |
| `state` | string | `downloading` / `done` / `failed` |
| `done_mb`、`total_mb` | int | 下好了多少、一共多少（MB，约数） |
| `error` | string | 只有 `failed` 时有：为什么 |
| `text` | string | 如 `Downloading object models: 320 of 911 MB` |

### `digest`：次要事件的摘要（v0.4 新增）

只有在 `glance-config.json` 里写了 `event_layer` 才会有。每 `digest_s` 秒（默认 30）一次，把这段时间带 `text` 的 `low` 事件打包；这段时间没有就不发。`source` 是 `core:eventlayer`，`priority` 是 `normal`。写了 `"min_priority"` 的插件也会收到它。

| 字段 | 类型 | 含义 |
|---|---|---|
| `since` | float | 这段时间从什么时候开始（Unix 秒）；`ts` 是结束的时刻 |
| `count` | int | 一共几条 |
| `types` | object | 每种事件类型几条，如 `{"text": 12}` |
| `items` | [string] | 前 20 条的 `text` |
| `text` | string | 一句话：「最近 30 秒的次要事件：……」 |

### 合并后的事件（v0.4 新增）

事件层设置了 `merge_s` 时，同一个来源、同一类事件在这段时间里的多条合成一条：字段取第一条的（包括 `ts`、`bbox`），另外加 `count`（合了几条）和 `items`（前 10 条的 `text`），`text` 改成它们用 ` / ` 连起来，`priority` 取其中最高的。只有一条时原样发出，不加这两个字段。

### `lifecycle`：启动、停止、插件被禁用、模型额度用完

| 字段 | 类型 | 含义 |
|---|---|---|
| `state` | string | `start`、`waiting`（v1.0 新增：选好的显示器没接上，到 `start` 之前什么都不看）、`stop`、`plugin_disabled`、`model_budget_reached`（v0.3 新增：模型今天的调用次数或花费到了上限，明天 0 点后恢复）或 `recovered`（v1.0 新增：Glance 的某一部分出错后重新开始了，`detail` 是哪一部分、什么错） |
| `detail` | string | 补充信息，如 GLANCE 版本号、被禁用的是哪个插件、为什么在等 |
| `screens` | list | 只有 `start` 带：每块观察的屏幕一项，`{"screen", "left", "top", "width", "height", "scale"}`。`scale` 是 Windows 显示缩放百分比，查不到为 `null` |
| `backend` | string | 只有 `start` 带（v0.3 新增）：实际使用的截屏方式：黑名单模式 `dxgi` 或 `mss`，白名单模式 `wgc` 或 `printwindow` |
| `max_fps` | float | 只有 `start` 带（v0.3 新增）：每秒最多截几帧（自适应的上限；用了 `--interval` 时是 `1/interval`） |

### `stats`：性能统计（v0.3 新增）

每 10 秒一个，停止时再发一个（v0.6.5 起，最后不满 10 秒的那段）。控制台和文字日志不显示，`jsonl` 日志里有。数字都是这段时间内的平均值或计数。

| 字段 | 类型 | 含义 |
|---|---|---|
| `fps` | float | 平均每秒截了几帧 |
| `dropped_frames` | int | 截到了、但变化检测来不及看就被新帧盖掉的帧数 |
| `dropped_regions` | int | 等 OCR 的区域太多、被丢掉的区域数 |
| `replaced_regions` | int | v0.6.5 新增：还没认、同一个地方就有了新画面，被换掉的区域数（不算丢，新画面会认）；配置 `"ocr"` 不是 `"full"` 时没有这个字段 |
| `ocr_regions` | int | v0.6.5 新增：一共来了多少个要 OCR 的区域；同上 |
| `ocr_queue` | int | 现在还有几个区域在排队等 OCR |
| `capture_ms` | float | 平均每帧截屏（含涂黑）的毫秒数 |
| `detect_ms` | float | 平均每帧变化检测的毫秒数 |
| `ocr_ms` | float | 平均每个区域 OCR 的毫秒数（不算直接复用结果的区域）；这段时间没做 OCR 为 `0` |
| `backend` | string | 截屏方式，同 `lifecycle` `start` 的 `backend` |
| `cpu` | float | Glance 进程的 CPU 占用，占整台电脑的百分比（和任务管理器「进程」页的算法一样） |
| `icon_ms` | float | 平均每个区域找图标的毫秒数；没启用图标包时没有这个字段 |
| `icon_timeouts` | int | 找图标超过 20 毫秒、没找完就跳过的区域数；没启用图标包时没有这个字段 |
| `rule_ms` | float | v0.4 新增：平均每轮检查规则包用了多少毫秒；没启用规则包时没有这个字段 |
| `ocr_reused` | int | v0.4 新增：和最近识别过的区域一模一样、直接用了上次结果的区域数；配置 `"ocr"` 不是 `"full"` 时没有这个字段 |
| `uia_ms` | float | v0.4 新增：平均每次 UIA 读窗口用了多少毫秒；没开 UIA 时没有这个字段 |
| `uia_limits` | int | v0.4 新增：UIA 读的时候碰到上限（深度 12、500 个控件、150 毫秒）的次数；没开 UIA 时没有这个字段 |
| `slower` | int | v1.0 新增：电脑忙，Glance 放慢到了二分之一（`2`）或四分之一（`4`）；没放慢时没有这个字段 |
| `threads` | object | v0.5 新增：每组线程占整台电脑 CPU 的百分比，最忙的在前，如 `{"session-intra-op": 8.1, "capture": 2.0}`。库自己开的线程写线程名（`session-intra-op` = onnxruntime 算 OCR）或所在的 dll（如显卡驱动），查不到写 `native`。只有 Windows 上有，下面几个也是 |
| `mem_mb` | int | v0.5 新增：Glance 用的内存（MB） |
| `gpu` / `gpu_total` | float | v0.5 新增：Glance 自己 / 整台电脑的显卡占用（%），和任务管理器一样取最忙的引擎；没有显卡计数器时没有 |
| `vram_mb` | int | v0.5 新增：Glance 用的显存（MB）；没有显卡计数器时没有 |

## 例子

```json
{"schema": 1, "type": "text", "seq": 3, "ts": 1796814110.97, "frame": 1, "source": "core:ocr", "modality": "screen", "priority": "normal", "text": "任务完成", "screen": 1, "bbox": [3500, 40, 220, 32], "region": "top_right", "app": "game.exe", "confidence": 0.93, "location": {"space": "screen", "screen": 1, "bbox": [3500, 40, 220, 32]}}
```
