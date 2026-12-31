# Event format (schema 1)

**English** | [简体中文](events.zh-CN.md)

> **Stable from v0.3.** Schema 1 only grows from now on: new event types and fields may be added, but existing fields won't be removed or change meaning. Any change that would break existing consumers will raise `schema` to 2.

Everything GLANCE notices is sent out as an **event**: a small JSON object (a Python `dict` inside GLANCE). The console output, the log file and (from v0.2) plugins all read the same events.

## Rule for consumers

**Ignore fields and event types you don't recognise.** New fields and new types can be added at any time without raising `schema`.

## Common fields

Every event has these:

| Field | Type | Meaning |
|---|---|---|
| `schema` | int | Major version of this format. Currently `1` |
| `type` | string | Event type, see below |
| `seq` | int | Sequence number, starts at 1 and goes up by 1 for each event in a run. From v0.4 numbers are given after the [event layer](../README.md#event-layer-dedupe-debounce-merge-priority), so events it drops don't use a number |
| `ts` | float | Unix time in seconds. Since v0.4, events that come from the picture (`text`, `icon` appear, `frame_change`) carry **the moment the frame was captured**, not when recognition finished, so `ts` does not always go up with `seq` |
| `frame` | int | Number of the captured frame (starts at 1). Events from the same frame share it. Events not tied to a frame (start, stop) use `0` |
| `source` | string | Who sent it. Events a plugin sends with `ctx.emit` carry the plugin's name, e.g. `builtin:model`. **Since v0.4, events from GLANCE itself have it too**, starting with `core`: `core:ocr` (text), `core:icon`, `core:focus`, `core:window`, `core:change` (frame_change), `core:stats`, `core:uia`; event layer `digest` events are `core:eventlayer` and rule pack `rule` events are `rule:<pack>.<rule>`; `core` for the rest (lifecycle). In v0.3 and earlier, GLANCE's own events had no `source` |
| `modality` | string | New in v0.4: which sense it came from. Always `screen` for now; `camera`, `lidar`, `radar`, `audio` later |
| `priority` | string | New in v0.4: how important it is, `high` / `normal` / `low`. For now `stats` and `frame_change` are `low`, everything else `normal`. Plugins may set it in `ctx.emit`; missing or unknown values become `normal` |

Events with a position (`bbox` and `screen`) also have:

| Field | Type | Meaning |
|---|---|---|
| `location` | object | New in v0.4: `{"space": "screen", "screen": 1, "bbox": [x, y, w, h]}`, the same position as `screen` and `bbox`. Cameras, radar etc. will use the same shape later, with `space` `world` (3D coordinates) |

`text`, `icon`, `rule`, `uia`, `focus`, `window` and `model` events have `text`: one sentence a language model can read directly. For `text` events it is the line that was read; for `icon`, `focus` and `window` it is generated since v0.4, e.g. "Icon gold_coin appeared (top-right)", "Switched to chrome.exe", in the interface language (Chinese or English).

In privacy mode (the default until the user chooses, see `text_mode` in the README), codes, passwords, keys, card and ID numbers in every text field of an event are replaced by `●●●●●●` (since v0.6.5, see `glance/mask.py`); a `text` line that is masked entirely sends no event. In full mode (v0.7) nothing is masked.

Coordinates are physical screen pixels on the virtual desktop: the main screen's top-left corner is (0,0); other screens can have negative coordinates. Screen numbers start at 1 (main screen).

## Event types

### `text`: new text read by OCR

| Field | Type | Meaning |
|---|---|---|
| `text` | string | The text line (wrapped lines already joined) |
| `screen` | int | Screen the text is on |
| `bbox` | [x, y, w, h] | Box around the text, absolute coordinates |
| `region` | string | Where on that screen, as a 3×3 grid: `top_left`, `top`, `top_right`, `left`, `center`, `right`, `bottom_left`, `bottom`, `bottom_right` |
| `app` | string | Program name of the window under the text, e.g. `chrome.exe`; `""` if unknown |
| `confidence` | float | OCR confidence 0–1 (optional; for joined lines, the lowest of the parts) |
| `tag` | string | New in v0.6.5 (optional): what the text is, e.g. `subtitle`, from the label group chosen for this app; left out when there is none or GLANCE is unsure |
| `delay` | float | New in v0.6.5: seconds from capturing the new picture of this place to reporting the line |

The same text (ignoring spaces) is sent at most once per 60 seconds. From v0.4 this is the event layer's default `"dedupe_s": {"core:ocr": 60}` and can be changed.

### `icon`: an icon appeared or disappeared (new in v0.3)

Only when icon packs are enabled with `icon_packs` in `glance-config.json`. An icon that stays in the same place is reported once (`appear`); when it has been gone from that place for more than 0.5 seconds, `gone` is reported.

| Field | Type | Meaning |
|---|---|---|
| `name` | string | Icon name (the PNG file name in the pack, without `.png`) |
| `pack` | string | Icon pack name |
| `state` | string | `appear` or `gone` |
| `bbox` | [int, int, int, int] | `[x, y, w, h]`, virtual desktop coordinates |
| `screen` | int | Screen number |
| `region` | string | 3×3 area label |
| `app` | string | Program name of the window the icon is in; `""` if unknown |
| `score` | float | Similarity 0–1; only on `appear` |
| `text` | string | New in v0.4: e.g. "Icon gold_coin appeared (top-right)", "Icon gold_coin gone (top-right)" |

### `rule`: a rule in a rule pack changed state (new in v0.4)

Only when rule packs are turned on with `rule_packs` in `glance-config.json`. Sent once the new state has held for `stable_ms` (default 200 ms). `source` is `rule:<pack>.<rule>`, `priority` comes from the rule (default `normal`), and `ts` is when the new state started.

| Field | Type | Meaning |
|---|---|---|
| `pack` | string | Rule pack name |
| `name` | string | Rule name |
| `kind` | string | `color`, `gauge`, `template`, `ocr`, or `all`, `any`, `not` for combined rules |
| `text` | string | The sentence written in the rule (`{value}` and `{text}` filled in with the number and the text read), or a generated one |
| `hit` | bool | Whether it is true (`color`, `template`, `ocr`, combined rules); absent for `gauge` |
| `value` | float | `gauge`: 0–100; `color`: percentage of the area in that color |
| `score` | float | `template` similarity; `ocr` recognition confidence (optional) |
| `read_text` | string | New in v0.4: the text an `ocr` rule read, empty string when none; other rules don't have this field |
| `bbox` | [int, int, int, int] | `[x, y, w, h]`, virtual desktop coordinates. For combined rules, the area covering all the rules they use |
| `screen` | int | Screen number |
| `region` | string | 3×3 area label |
| `app` | string | Program name of the window the pack watches |

### `uia`: a control read through UIA in the foreground window (new in v0.4)

Only when `glance-config.json` has `"uia": {"enabled": true}` (Windows only). Reads text in ordinary programs directly through Windows' built-in UI Automation, without OCR. Only the **foreground** window is read, and only if the current selection lets Glance watch that program; only controls that are on screen and not covered by another window are read; **password boxes are never read**. A window is read when it comes to the foreground, then at most once a second while something in it changes on screen. Controls that have not changed in the same window are not reported again. `source` is `core:uia`.

| Field | Type | Meaning |
|---|---|---|
| `app` | string | Program name of the window |
| `role` | string | Kind of control: `button`, `toggle` (v0.5: a button that stays pressed, like a switch in Windows 11 Settings), `check_box`, `radio_button`, `edit`, `text`, `list_item`, `menu_item`, `hyperlink`, `document`, `tab_item`, ... |
| `name` | string | Control name: a button's caption, a text's content, an input box's label; may be an empty string |
| `value` | string | Content of an input box, document or combo box (optional; left out when equal to `name`) |
| `state` | string | New in v0.5 (optional): state of a switch, check box, radio button or button: `on` / `off` / `mixed` (switches, check boxes), `selected` / `not selected` (radio buttons), plus `disabled` when it can't be clicked, e.g. `off, disabled`. Left out for controls without a state |
| `text` | string | One sentence, e.g. "button in notepad.exe: Save" |
| `bbox` | [int, int, int, int] | The control's area `[x, y, w, h]`, virtual desktop coordinates |
| `screen` | int | Screen number |
| `region` | string | 3x3 grid label |
| `tag` | string | New in v0.6.5 (optional): what the text is, e.g. `subtitle`, from the label group chosen for this app; left out when there is none or GLANCE is unsure |

`name` and `value` are each at most 500 characters; longer ones are cut and end with "…".

### `controls`: the switches in the foreground window right now (new in v0.7)

Like `uia`, only when UIA is on. `uia` reports controls that are new or changed, never those that are gone; this event lists all switches, check boxes and radio buttons visible now, and is sent only when the list differs from the last one. When none are left, or UIA is turned off while running, an empty one is sent. Has no `text`. `source` is `core:uia`.

| Field | Type | Meaning |
|---|---|---|
| `app` | string | Program name of the window |
| `controls` | list | Each item is `{"name": control name, "state": state}`, states as in the `uia` event |

### `focus`: the foreground window changed

| Field | Type | Meaning |
|---|---|---|
| `app` | string | Program name |
| `title` | string | Window title (optional). Left out when `"focus_title": false` is set in `glance-config.json`, and always left out for programs the user has hidden |
| `screen` | int | Screen the window's center is on |
| `retitled` | bool | New in v0.5: `true` when the window didn't change and only its title did (e.g. Notepad after saving), once the new title has held for 1 s; left out on a real switch. Not sent for hidden programs or when `focus_title` is off |
| `moved` | bool | New in v1.0: `true` when the window didn't change and was only dragged to another screen, `screen` being the new one; sent once it has stayed there for 0.5 s. Left out on a real switch. In allow mode there is also a `window` event |
| `closed` | string | New in v0.5: the previous foreground window was closed (or hidden, e.g. to the tray), like `"notepad.exe — hello.txt - Notepad"`; sent with the next `focus`. Hidden programs: program name only. Left out when nothing closed. A window on another virtual desktop doesn't count |

`focus` for the black window GLANCE itself prints in has `app` set to `glance-console` and no title; nothing in that window is read.
| `text` | string | New in v0.4: e.g. "Switched to chrome.exe: New Tab"; just the program name when there is no title |

### `window`: a chosen window appeared on, or moved to, a screen

Only in allow-list mode (watching chosen programs only).

| Field | Type | Meaning |
|---|---|---|
| `app` | string | Program name |
| `title` | string | Window title |
| `screen` | int | Screen the window's center is on |
| `moved` | bool | `false` the first time it is seen, `true` when it moved from another screen |
| `text` | string | New in v0.4: e.g. "Window notepad.exe moved to screen 2" |

### `frame_change`: an area of the screen changed (new in v0.3)

Sent once per area after the change settles. **Only made when a plugin lists `frame_change` in `PLUGIN["events"]`, and only sent to those plugins** (plugins without `events`, which get everything else, don't get it). Carries no pixels; use `ctx.grab(bbox)` to see the area.

| Field | Type | Meaning |
|---|---|---|
| `bbox` | [x, y, w, h] | The changed area, virtual desktop coordinates |
| `screen` | int | Screen number |
| `region` | string | 3x3 grid position |
| `app` | string | Program of the window at the area's center, `""` if unknown |

### `model`: a model's answer (new in v0.3)

Sent by `builtin:model`, with `source: "builtin:model"`.

| Field | Type | Meaning |
|---|---|---|
| `text` | string | The model's answer |
| `trigger` | string | Which trigger rule (its `label`; default `rule 1`, `rule 2`, ... in English, `规则1`, `规则2`, ... in Chinese) |
| `provider` | string | `ollama`, `openai` or `anthropic` |
| `model` | string | Model name |
| `latency_ms` | int | How long the call took; `0` when an earlier answer was reused |
| `cost_usd` | float | What the call cost in US dollars; `0` for local models, when no prices are set, or when reused |
| `cached` | bool | Optional: `true` = the same text/icon was asked about recently and the earlier answer was reused |
| `escalated` | bool | Optional: `true` = the local model was unsure and a cloud model was asked (`cascade`) |

### `scene`: the current scene changed (new in v0.3)

Sent by `builtin:scene`, with `source: "builtin:scene"`. Not sent when nothing important changed since the last scene.

| Field | Type | Meaning |
|---|---|---|
| `summary` | string | One or two sentences: which program, which screen, what the user is doing |
| `app` | string | Foreground program |
| `changes` | string | What just changed; `""` if nothing to say |
| `model` | string | The model used, e.g. `ollama:qwen3.5:4b` |
| `latency_ms` | int | How long this round's model call took |

Answers to `glance ask` are sent as `model` events with `trigger` `"ask"` and an extra `question` field (the question text).

### `label`: the screen's label changed (new in v0.5)

Sent by `builtin:labels`, with `source: "builtin:labels"`. Not sent while the label stays the same.

| Field | Type | Meaning |
|---|---|---|
| `name` | string | Label name (`name` in the config) |
| `score` | float | Confidence, 0-1 (all labels add up to 1) |
| `previous` | string | Optional: the previous label; absent at first |
| `app` | string | Foreground program |
| `model` | string | The model used, e.g. `siglip2-base-patch16-224` |
| `latency_ms` | int | How long this look took |
| `text` | string | E.g. `Screen: game menu (92%)` |

### `motion`: the view turned, or walking started/stopped (new in v0.5)

Sent by `builtin:motion`, with `source: "builtin:motion"`. Estimated from the optical flow of the whole picture; angles are estimates.

| Field | Type | Meaning |
|---|---|---|
| `kind` | string | `turn` (one turn of the view ended), `move_start` (started walking) or `move_stop` (stopped) |
| `app` | string | Foreground program |
| `yaw_deg` | float | `turn`: degrees turned left/right, right is positive |
| `pitch_deg` | float | `turn`: degrees turned up/down, up is positive |
| `direction` | string | `move_start`, `move_stop`: `forward`, `backward`, `left` (sideways left), `right` (sideways right), `up` (rising, e.g. flying) or `down` (sinking/landing) |
| `duration_s` | float | `turn`: how long the turn took; `move_stop`: how long the walk was; 0 for `move_start` |
| `text` | string | E.g. `View turned left about 40°`, `Started moving forward`, `Stopped (moved forward for about 3 s)` |

### `trend`: a number or bar is rising, falling or dropping fast (new in v0.7), or only a color changed (v1.0, experimental)

A number (`source: "core:ocr-trend"`) or a horizontal bar (`source: "core:bars"`) in one place keeps changing in one direction. Each rise or fall is reported once; a fall that turns into a fast drop is reported once more. With `"color_changes": true` (experimental, off by default), a small patch that only changes color is reported too (`source: "core:colors"`, e.g. a status light going from green to red): once, about 1.5 seconds after it settles, without `start`, `end` and `seconds`. `"trends": false` at the top level of the config turns all of this off.

| Field | Type | Meaning |
|---|---|---|
| `what` | string | `number`, `bar` or `color` |
| `change` | string | `rise`, `fall`, `drop` (fast: at least 30% less within 3 seconds) or `color` |
| `from_color`, `to_color` | string | Color changes only: `red`, `orange`, `yellow`, `green`, `cyan`, `blue`, `purple`, `pink`, `black`, `gray` or `white` |
| `start`, `end` | float | From and to (at the moment of reporting; it may go on changing). For a bar, the percentage filled; if its full length can't be seen, the longest seen counts as full |
| `seconds` | float | How long it took |
| `label` | string | Optional: the words on the same line as the number, or a short line right beside it, e.g. `km/h`. It is only nearby, not necessarily the number's name |
| `bbox`, `screen`, `region`, `app` | | As in `text` events |
| `text` | string | E.g. `The bottom-right number (next to "km/h") is rising: 43 → 120 in 3 s` |

### `state`: the state changed (new in v0.5)

Sent by `builtin:mcp` (`source: "builtin:mcp"`, `priority: "high"`) for MCP pushes. Sent when the foreground app, window title, screen label or walking/stopping changed and held for `settle_s` seconds (default 2); at least `min_gap_s` seconds apart (default 5), with changes in between merged into one. When the app changed but something else keeps changing (walking and stopping in a game), the new app is sent after at most twice `settle_s`, and walking follows once it holds.

| Field | Type | Meaning |
|---|---|---|
| `app` | string | The foreground app now |
| `text` | string | What changed, e.g. `now: game.exe — Block Game (was explorer.exe) \| looks like: game`, `moving: forward`, `stopped moving`, `window title: …` |

### `watch`: something being watched ended (new in v0.6.5)

Sent by `builtin:mcp` (`source: "builtin:mcp"`, `priority: "high"`) once when a `watch` ends: the text appeared or disappeared, the number crossed its limit (v1.0), it gave up, or the window was closed. Not sent when it is cancelled.

| Field | Type | Meaning |
|---|---|---|
| `watch` | int | Number of the watch |
| `app` | string | The program that was watched |
| `text` | string | What happened, e.g. `watch 1 done: "Download complete" appeared in chrome.exe at (820,140), …` |

### `follow`: something happened to the thing being followed (new in v1.0)

Sent by `builtin:mcp` (`source: "builtin:mcp"`, `priority: "high"`) while the `follow` tool keeps its eyes on one thing. Not sent when the AI stops it itself.

| Field | Type | Meaning |
|---|---|---|
| `change` | string | `moving`, `turned` (moves in another direction now), `stopped`, `hidden`, `back`. These end it: `left` (out of the view), `lost`, `time`, `person`, `stop` (replaced by another one), `error` |
| `name` | string | What it is called |
| `direction` | string (optional) | `moving` / `turned`: where it is going, without the movement of the view, e.g. `right`, `up_left`; `left`: the side it left on |
| `bbox` | list | Where it is or was last seen, `[x, y, w, h]` in virtual-desktop pixels |
| `region` | string | The same as one of 9 areas **of the window** |
| `app` | string | The program it is in |
| `text` | string | One sentence, e.g. `car started moving right by itself (estimate, …)` |

### `features`: who is connected and what is on (new in v0.6.5)

Sent by `builtin:mcp`, `priority: "low"`, once at start and whenever it changes. The GUI shows it on Home.

| Field | Type | Meaning |
|---|---|---|
| `ai` | list | Names of the connected AI assistants, may be empty |
| `on` | list | Which of `uia`, `objects` and `motion` are on; empty when the AI may not change them (`"ai_auto": false`) |
| `text` | string | e.g. `AI connected: Claude Code; on: text, objects` |

### `download`: models are being downloaded (new in v1.0)

Sent by `builtin:objects`, `priority: "low"`: once when a download starts, then for every further 1% (at least 1 second apart), and once with the result. The GUI shows it on Home.

| Field | Type | Meaning |
|---|---|---|
| `what` | string | Which feature it is for, for now only `objects` |
| `state` | string | `downloading` / `done` / `failed` |
| `done_mb`, `total_mb` | int | How much is there and how much in total (MB, approximate) |
| `error` | string | Only when `failed`: why |
| `text` | string | e.g. `Downloading object models: 320 of 911 MB` |

### `digest`: a summary of minor events (new in v0.4)

Only when `event_layer` is set in `glance-config.json`. Every `digest_s` seconds (default 30) the `low` events with a `text` from that time are packed into one; if there were none, nothing is sent. `source` is `core:eventlayer`, `priority` is `normal`. Plugins that set `"min_priority"` get it too.

| Field | Type | Meaning |
|---|---|---|
| `since` | float | When this period started (Unix seconds); `ts` is when it ended |
| `count` | int | How many events |
| `types` | object | How many of each event type, like `{"text": 12}` |
| `items` | [string] | The `text` of the first 20 |
| `text` | string | One sentence: "Minor events in the last 30 s: ..." |

### Merged events (new in v0.4)

With `merge_s` set in the event layer, events of one type from one source within that time become one: fields come from the first (including `ts` and `bbox`), plus `count` (how many) and `items` (the `text` of the first 10); `text` joins them with ` / `, and `priority` is the highest among them. A single event is sent unchanged, without these two fields.

### `lifecycle`: start, stop, plugin disabled, model budget reached

| Field | Type | Meaning |
|---|---|---|
| `state` | string | `start`, `waiting` (new in v1.0: the chosen monitor is not connected, nothing is watched until `start`), `stop`, `plugin_disabled`, `model_budget_reached` (new in v0.3: a model reached today's call or spending limit; it resumes after local midnight), or `recovered` (new in v1.0: one part of GLANCE failed and was started again; `detail` says which part and why) |
| `detail` | string | Extra information, e.g. the GLANCE version or which plugin was disabled, or why it is waiting |
| `screens` | list | Only on `start`: one entry per watched screen, `{"screen", "left", "top", "width", "height", "scale"}`. `scale` is the Windows display scaling in percent, or `null` if unknown |
| `backend` | string | Only on `start` (new in v0.3): the capture method actually used: `dxgi` or `mss` in deny mode, `wgc` or `printwindow` in allow mode |
| `max_fps` | float | Only on `start` (new in v0.3): the most frames captured per second (the adaptive ceiling; `1/interval` with `--interval`) |

### `stats`: performance numbers (new in v0.3)

One every 10 seconds, plus one when stopping (from v0.6.5, for the last few seconds). Not shown on the console or in the text log; present in the `jsonl` log. Numbers are averages or counts over that time.

| Field | Type | Meaning |
|---|---|---|
| `fps` | float | Frames captured per second |
| `dropped_frames` | int | Frames captured but overwritten by a newer one before change detection looked at them |
| `dropped_regions` | int | Regions dropped because too many were waiting for OCR |
| `replaced_regions` | int | New in v0.6.5: unread regions replaced by a newer picture of the same place (not lost: the newer one is read); absent unless `"ocr"` is `"full"` |
| `ocr_regions` | int | New in v0.6.5: regions that arrived for OCR; absent unless `"ocr"` is `"full"` |
| `ocr_queue` | int | Regions still waiting for OCR right now |
| `capture_ms` | float | Average milliseconds per frame for capture (including blacking out) |
| `detect_ms` | float | Average milliseconds per frame for change detection |
| `ocr_ms` | float | Average milliseconds of OCR per region (regions whose earlier result was reused don't count); `0` if no OCR ran |
| `backend` | string | Capture method, same as `backend` on `lifecycle` `start` |
| `cpu` | float | CPU used by the GLANCE process, as a percentage of the whole machine (same as Task Manager's Processes tab) |
| `icon_ms` | float | Average milliseconds of icon matching per region; absent when no icon pack is enabled |
| `icon_timeouts` | int | Regions where icon matching hit the 20 ms limit and was cut short; absent when no icon pack is enabled |
| `rule_ms` | float | New in v0.4: average milliseconds per round of rule checks; absent when no rule pack is enabled |
| `ocr_reused` | int | New in v0.4: regions exactly the same as one read recently, whose earlier result was reused; absent when the config's `"ocr"` is not `"full"` |
| `uia_ms` | float | New in v0.4: average milliseconds per UIA read of a window; absent when UIA is off |
| `uia_limits` | int | New in v0.4: UIA reads that hit a limit (depth 12, 500 controls, 150 ms); absent when UIA is off |
| `slower` | int | New in v1.0: the PC is busy and GLANCE slowed itself down to one half (`2`) or one quarter (`4`); absent at normal speed |
| `threads` | object | New in v0.5: CPU share of the whole PC per group of threads (%), busiest first, e.g. `{"session-intra-op": 8.1, "capture": 2.0}`. Threads started by libraries show their thread name (`session-intra-op` = onnxruntime doing OCR) or their dll (such as the graphics driver), `native` if unknown. Windows only, like the next ones |
| `mem_mb` | int | New in v0.5: memory GLANCE uses (MB) |
| `gpu` / `gpu_total` | float | New in v0.5: GPU use of GLANCE / of the whole PC (%), the busiest engine as in Task Manager; missing without GPU counters |
| `vram_mb` | int | New in v0.5: GPU memory GLANCE uses (MB); missing without GPU counters |

## Example

```json
{"schema": 1, "type": "text", "seq": 3, "ts": 1796814110.97, "frame": 1, "source": "core:ocr", "modality": "screen", "priority": "normal", "text": "Quest complete", "screen": 1, "bbox": [3500, 40, 220, 32], "region": "top_right", "app": "game.exe", "confidence": 0.93, "location": {"space": "screen", "screen": 1, "bbox": [3500, 40, 220, 32]}}
```
