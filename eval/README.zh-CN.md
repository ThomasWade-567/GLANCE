# 准确率测试集（eval）

Glance 会把屏幕上的变化变成一句短话，经 MCP 推给 AI（比如「now: CalculatorApp.exe — 计算器」「蓝牙: off (was on)」）。
这里的工具用来量：**推给 AI 的话准不准、及不及时**。

做法：先录下一段真实操作的事件（不用录视频），再写一个「标注」文件说明「什么时候应该推什么」，
最后用打分脚本把录下的事件重新跑一遍推送逻辑，和标注对比。

> 现在量的是推送这一步（`glance/state.py` 的 `StateWatch`，`builtin:mcp` 用的就是它）。
> 只要事件录下来了，以后改了推送规则，可以随时在任何电脑（包括 Linux）上重新打分，不用再操作一遍。

## 1. 在 Windows 上录一段真实操作

1. 用记事本打开 Glance 文件夹里的 `glance-config.json`，在 `plugins` 列表里加一行（已经有就不用加）：

   ```json
   {"name": "builtin:logfile", "enabled": true, "options": {"format": "jsonl", "path": "eval-计算器.jsonl"}}
   ```

   想录开关、勾选框，还要打开 UIA：在最外层加 `"uia": {"enabled": true}`。
   想录画面标签（`looks like: ...`），还要打开 `builtin:labels`。和平时用 Glance 的配置一样就行，
   **平时怎么配置就怎么录**，量出来的才是平时的准确率。

2. 双击 `start.bat` 启动 Glance。
3. **准备一个计时器**（手机秒表就行）。Glance 一启动就按下秒表——录下的第一条事件就是启动那一刻，
   标注里的时间都从这里算。
4. 做你想测的操作，每做一步，**在纸上记下秒表的时间和你做了什么**，例如：

   ```
   8 秒   打开计算器
   20 秒  关掉计算器
   ```

5. 做完后关掉 Glance（关窗口或按 Ctrl+C）。录下的文件在 `logs` 文件夹里：`logs\eval-计算器.jsonl`。
6. 把它复制到 `eval\cases\` 里。

小提示：
- 一段别太长，1～3 分钟、做 3～10 件事最好。每件事之间**隔 10 秒左右**，分得清是哪件事推的。
- 秒表不准没关系，后面可以用录下的文件对时间（见下面「对时间」）。

## 2. 写标注

在录下的文件旁边建一个同名的 `.json` 文件（如 `eval-计算器.json`），用记事本写：

```json
{
  "marks": [
    {"at": 8,  "expect": "now: CalculatorApp.exe", "within_s": 5},
    {"at": 20, "expect": "closed: CalculatorApp.exe"},
    {"at": 30, "must_not": ["WLAN"], "within_s": 6}
  ]
}
```

每一条（mark）的意思：

| 字段 | 必填 | 意思 |
|---|---|---|
| `at` | 是 | 事情发生在第几秒（从第一条事件算起） |
| `expect` | 和 `must_not` 至少写一个 | 应该推一句**包含这段文字**的话。不分大小写 |
| `within_s` | 否，默认 5 | 从 `at` 起多少秒内要推出来，晚了就算没推 |
| `must_not` | 否 | 一个列表：`at` 到 `at + within_s` 之间，推送里**不能出现**这些文字。用来写「不该推」的事 |

最外层还可以写 `"push": {"settle_s": 2, "min_gap_s": 5, "title": true, "label_min_score": 0.6, "controls": true}`，
和 `builtin:mcp` 的 `push` 选项一样；不写就用默认值。想试试「改成 1 秒推会不会更好」，改这里再打分就行。

`expect` 怎么写：写推送里一定会有的那一小段就够了，不要写整句（窗口标题之类可能每次不一样）。常见的推送长这样：

| 发生了什么 | 推送里有 |
|---|---|
| 切到别的程序 | `now: 程序名.exe — 窗口标题 (was 原来的程序)` |
| 同一个程序换了窗口标题 | `window title: 新标题` |
| 关掉窗口 | `closed: 程序名.exe — 标题` |
| 拨开关、勾选框 | `开关名: off (was on)` |
| 画面标签换了 | `looks like: 新标签 (was 旧标签)` |
| 开始/停止走动 | `moving: forward` / `stopped moving` |

**对时间**：秒表和事件可能差一两秒。不确定时，用记事本打开 `.jsonl`，找到那一刻的事件（比如 `"type": "focus"` 而且 `"app": "CalculatorApp.exe"` 的那行），
用它的 `ts` 减去第一行的 `ts`，就是 `at`。

## 3. 跑分

在 Glance 文件夹里打开命令行：

```
python -m eval.score eval\cases\eval-计算器.jsonl eval\cases\eval-计算器.json
```

输出例子：

```
marks:
  HIT   at    8.0s  'now: CalculatorApp.exe'  latency 2.00s  <- now: CalculatorApp.exe — 计算器 (was explorer.exe)
  MISS  at   20.0s  'closed: CalculatorApp.exe'  (nothing within 5s)
  WRONG at   31.0s  contains 'WLAN'  <- WLAN: off (was on)
pushes:
  ok      10.00s  now: CalculatorApp.exe — 计算器 (was explorer.exe)
  WRONG   31.00s  WLAN: off (was on)
  EXTRA   40.00s  window title: 下载
summary: recall 33% (1/3), missed 1, false positives 2 (of 3 pushes), median latency 2.00s
```

- `HIT` 推对了；`MISS` 该推没推（或推晚了）；`WRONG` 推了不该推的；`OK` 不该推的确实没推。
- `pushes` 是 Glance 实际推出的每一句：`ok` 对得上标注，`EXTRA` 没有哪条标注要它（多余），`WRONG` 推错了。
- 加 `--json` 输出完整结果，给程序用。

自带的 3 个合成样例（不是真机录的，是手写的事件，用来检查打分脚本和当前基线）：

```
python -m eval.score eval/cases/calculator.jsonl eval/cases/calculator.json            # 切到计算器再关掉
python -m eval.score eval/cases/settings_toggle.jsonl eval/cases/settings_toggle.json  # 设置里拨开关（含拨过去又马上拨回来）
python -m eval.score eval/cases/flicker.jsonl eval/cases/flicker.json                  # OCR 读错、标签、勾选框只闪一下，都不该推
```

## 4. 指标是什么意思

| 指标 | 意思 | 越……越好 |
|---|---|---|
| 召回率 `recall` | 该推的里面推出来了多少（命中数 ÷ 写了 `expect` 的标注数）。低 = AI 常常不知道发生了什么 | 高 |
| 漏报 `missed` | 该推、但在 `within_s` 秒内没推的条数 | 少 |
| 误报 `false positives` | 推了的里面有问题的条数：没有标注要它（多余，会让 AI 白白多回一轮），或者包含 `must_not` 的字（推错）。一条推送只算一次 | 少 |
| 延迟中位数 `median latency` | 命中的那些，从事情发生到推出来的秒数，取中间那个。Glance 故意等画面稳住 2 秒再推，所以 2 秒左右是正常的 | 小 |

打分规则细节：每条 `expect` 在自己的时间窗里找**最早的、还没被别的标注用掉的**、包含这段文字的推送；一条推送只能算给一条标注。
推送时刻按 `builtin:mcp` 的做法模拟：每来一条事件算一次，另外每 0.25 秒算一次（`--step` 可以改）。

## 5. 注意

- 打分只重放「推送」这一步，前面的截屏、OCR、UIA、标签模型都不重跑——它们的结果已经录在事件里了。
  所以 OCR 读错、UIA 漏读，会表现为「该推没推」或「推错」，要回头看 `.jsonl` 才知道是哪一步出的问题。
- 改了 `glance/state.py` 之后，重新跑一遍所有样例，对比前后的分数。`tests/test_eval_score.py` 会检查自带样例保持全中、没有误报。
