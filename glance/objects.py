"""内置插件 builtin:objects：用本地小模型找出画面里的「东西」（v0.5，第二层第 1 步）。

文字和图标之外，画面上还有很多没有字的东西：一只猫、一辆车、一把伞、一台笔记本电脑。
这个插件每秒看一眼前台窗口所在的屏幕，用物体检测模型框出这些东西，
看到的东西变了（多了、少了、换了）才发一个 object 事件：每个东西的名字、把握、位置框。

    {"name": "builtin:objects", "enabled": true}

- 模型是 RF-DETR（Roboflow，Apache-2.0），COCO 的 80 类常见物体，ONNX 格式，用 onnxruntime 在本机跑，画面不出电脑。
  第一次用时从 Hugging Face（onnx-community）下载到 models/rfdetr-<model>/（nano 约 110 MB）；也可以自己放进去。
  model：nano（最快）/ small / medium（更准，更慢）。
- 人（person）默认丢掉。people_apps 里列出的程序在前台时才看人（比如视频播放器）：只知道「有个人」、在哪、往哪走，
  不认是谁，也不分敌我。公平原则：不要用在和真人对战的游戏里，那等于报敌人的位置。
  只看物品、物体和场景里的东西。
- 不写 model 时：显卡能用、自己的显存至少有 6 GB（见 gpu.room）用 dfine-l，否则用 nano。
  显存不到 6 GB 的显卡，也不自动打开 recheck 和 background：显存装不下，核显也太慢。写了的照写的来。
  dfine-s / dfine-m / dfine-l 是 D-FINE（Apache-2.0，Objects365 的 365 类，见 README），认识的东西多，也更吃显卡。
  鞋、手套、眼镜这些穿戴在人身上的不报：报了就等于说那里有人。
- 这是「模型猜的」：每个东西都带把握（0~1），给 AI 时标成 (detector guess)。
- 画面没变就不跑；屏蔽的窗口照样是黑的。有显卡版 onnxruntime（DirectML / CUDA）时自动用显卡，否则用 CPU。
- classes（可选）：只要这几类，如 ["cat", "dog"]；apps（可选）：只在这几个程序在前台时看。
- 看到的东西要连续 confirm 次（默认 2）都一样才算数，免得来回跳。
- 模型的输入只有 384×384，整块屏幕缩下去小东西就没了，所以默认除了整张看一次，再切成 2×2 块（互相重叠）分别看，
  一共跑 5 次模型，再把重复的框合并（tiles: 1 = 只看整张，快 5 倍；3 = 3×3 块，更细更慢）。
- names（可选，第 2 步）：用 SigLIP 2 再看一眼每个框，起自定义名字（80 类以外的东西）；recheck：认出「其实是窗口/界面」的框丢掉。
  写了 names 就自动 recheck；都没写时，日常档、模型在显卡上跑就默认 recheck（"recheck": false 关掉）。描述人的名字会报错（公平原则）。
- 已知不足：很小的东西（小图标、远处的东西）还是看不到；COCO 只有 80 类，
  游戏里的大部分东西不在里面。
- 跟踪（第 3 步，track，默认开）：给每个东西编号，哪个出现了、往哪移动了、哪个消失了，写在 object 事件的 changes 里
  （见 track.py）。同名的有 3 个以上时对不准谁是谁，只报总数。
- zoom（可选，默认关）：放大再认。没认出东西的地方有动静时，把那一小块裁出来，让同一个模型再认一次（见 Zoomer）。
- background（可选）：认背景。不写时，模型在显卡上跑、显存至少有 6 GB 就打开，否则不开。再用一个小模型认树、天空、山、水、房子、路、门窗、楼梯这些检测器框不出来的（见 background.py）。
- second_look（可选，默认关）：再看一眼。把每样新认出的东西裁下来，问本机的看图模型对不对，不对就不报（见 second_look.py）。
- suspect（可选，默认关）：很小、认不出、但一直在往一个方向挪的东西（比如视频里远处的车），放大裁下来问看图模型
  「这是什么」，回答作为 model 事件发出（trigger 是 "suspect"）。不求及时，every_s 秒最多问一次：

    "suspect": {"apps": ["player.exe"], "model": "qwen3.5:4b", "every_s": 30}

  公平原则：远处有东西在动，在对战游戏里就是敌人的位置，所以必须写明 apps，只在这几个程序里看，不要写和真人对战的游戏；
  模型说是人时，只有这个程序也在 people_apps 里才报。

python -m glance object-test 图片.png ...：用这个模型看截图，打印找到的东西，看准不准。
"""

import json
import re
import shutil
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from . import background, gpu, pictures
from .events import region_label
from .i18n import tr
from .second_look import SecondLook, wanted
from .track import CARRIED, CROWD, ObjectTracker, SuspectWatch, box_changed, camera_moving, change_text, direction_label, fine_gray, look_of, moving_cells, \
    overlap, picture_shift
from .labels import MODEL_FILES as SIGLIP_FILES, MODEL_NAME as SIGLIP_NAME, Labeler, FILE_MB as SIGLIP_MB, changed, download, open_session, parse_labels, \
    scores, thumb

MODELS = {  # 配置里的 model -> (Hugging Face onnx-community 里的仓库, 本地文件夹)
    **{m: (f"rfdetr_{m}-ONNX", f"rfdetr-{m}") for m in ("nano", "small", "medium")},
    **{f"dfine-{m}": (f"dfine_{m}_obj365-ONNX", f"dfine-{m}") for m in ("s", "m", "l")},
}
MODEL_URL = "https://huggingface.co/onnx-community/{repo}/resolve/main/"
MODEL_MB = {"nano": 108, "small": 115, "medium": 121, "dfine-s": 42, "dfine-m": 79, "dfine-l": 126}  # 下载前告诉用户有多大
MODEL_FILES = {  # 本地文件名 -> 仓库里的路径
    "model.onnx": "onnx/model.onnx",  # 不量化，更准（nano 约 110 MB）
    "config.json": "config.json",  # 类别名
    "preprocessor_config.json": "preprocessor_config.json",  # 输入大小
}
EXCLUDED = frozenset({"person"})  # 公平原则：默认不看人，只有 people_apps 里的程序在前台时才留下
DFINE_NAMES = {  # D-FINE 的类别名 -> 我们用的（没列的只改成小写）；分得太细的合成一类，免得同一辆车一会儿叫 suv 一会儿叫 car
    "suv": "car", "sports car": "car", "van": "car", "pickup truck": "truck", "heavy truck": "truck", "monitor/tv": "tv", "wild bird": "bird",
    "pigeon": "bird", "dinning table": "dining table", "coffee table": "table", "side table": "table", "machinery vehicle": "work vehicle",
    "barrel/bucket": "barrel", "cabinet/shelf": "cabinet", "handbag/satchel": "handbag", "bowl/basin": "bowl", "picture/frame": "picture frame",
    "trash bin can": "trash can", "canned": "can", "head phone": "headphones", "street lights": "street light", "other fish": "fish",
}
WORN = frozenset({  # D-FINE 认识的穿戴在人身上的东西：报「手套、靴子」就等于说那里有人，和人一样不报
    "sneakers", "other shoes", "leather shoes", "boots", "sandals", "slippers", "high heels", "skating and skiing shoes", "hat", "helmet",
    "gloves", "glasses", "bracelet", "necklace", "ring", "belt", "tie", "bow tie", "watch", "mask"})
WORDS = (  # D-FINE 没有、但很常见的东西：框是 D-FINE 找到的，名字由 SigLIP 改。不放像人的（雕像、机器人）和穿戴在人身上的
    "alpaca", "llama", "goat", "squirrel", "turtle", "fox", "wolf", "tiger", "leopard", "snake", "frog", "lizard", "crocodile", "kangaroo",
    "koala", "panda", "rhinoceros", "hippopotamus", "hedgehog", "raccoon", "otter", "owl", "eagle", "peacock", "ostrich", "flamingo", "turkey",
    "shark", "whale", "octopus", "starfish", "snail", "spider", "bee", "beetle", "dragonfly", "caterpillar", "dinosaur", "dragon", "teddy bear",
    "tree", "palm tree", "christmas tree", "cactus", "bush", "grass", "leaf", "log", "rock", "crystal", "door", "gate", "window", "stairs",
    "fence", "wall", "building", "house", "tower", "castle", "pagoda", "lighthouse", "windmill", "bridge", "fountain", "well", "fireplace",
    "campfire", "chimney", "tire", "wheel", "tank", "tractor", "forklift", "excavator", "bulldozer", "rocket", "spaceship", "satellite",
    "submarine", "hovercraft", "treasure chest", "wooden crate", "cardboard box", "shipping container", "gas cylinder", "storage tank",
    "generator", "pipe", "sword", "shield", "axe", "bow and arrow", "cannon", "bomb", "pickaxe", "anvil", "torch", "flashlight",
    "sewing machine", "game controller", "vending machine", "mailbox", "gravestone", "swimming pool", "chandelier", "bookshelf", "curtain",
    "rug", "hourglass", "telescope", "microscope", "syringe", "first aid kit", "jerrycan", "rope", "chain", "coin", "gemstone")
ANIMALS = frozenset({  # D-FINE 和 WORDS 里的动物：D-FINE 看得出是动物，常叫错是哪一种（它没有山羊、乌龟、狐狸这些），由 SigLIP 在这些里选
    "dog", "cat", "horse", "penguin", "fish", "goldfish", "bird", "parrot", "duck", "goose", "swan", "chicken", "cow", "yak", "sheep", "bear",
    "elephant", "monkey", "rabbit", "lion", "zebra", "giraffe", "deer", "antelope", "camel", "pig", "butterfly", "crab", "dolphin", "seal",
    "donkey", "jellyfish", "shrimp", "lobster", "scallop", "mouse", "alpaca", "llama", "goat", "squirrel", "turtle", "fox", "wolf", "tiger",
    "leopard", "snake", "frog", "lizard", "crocodile", "kangaroo", "koala", "panda", "rhinoceros", "hippopotamus", "hedgehog", "raccoon",
    "otter", "owl", "eagle", "peacock", "ostrich", "flamingo", "turkey", "shark", "whale", "octopus", "starfish", "snail", "spider", "bee",
    "beetle", "dragonfly", "caterpillar", "dinosaur"})
VEHICLES = frozenset({"car", "truck", "bus", "work vehicle", "ambulance", "fire truck", "formula 1", "tricycle", "crane"})  # 路上的车：两个模型都说是车、只是哪一种不一样时，照检测器的报
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)

EVERY = 1.0  # 两次看画面之间至少隔这么多秒（分块看一次要 5 次模型，约 0.5 秒 CPU）
GPU_EVERY = 0.2  # 满载档、在显卡上跑时（RTX 3090 分块看一次约 50 毫秒）
GPU_EVERY_NAMES = 0.5  # 显卡上还要给每个框起名/复查时（每个框再加约 9 毫秒）
APPEAR_S = 1.0  # 看得勤时按秒数确认：连续看到这么久才算出现
PAN_LOOKS = 5  # 判断画面平移时，最多和这么多次之前的画面比
GONE_S = 1.6  # 连续这么久看不到才算消失（真视频里检测器常常一连漏看几次，椅子没动也会「消失又出现」）
MIN_SCORE = 0.5
DFINE_SCORE = 0.6  # D-FINE 认识 365 类，猜错的机会也多，要求更有把握
DFINE_TOP = 2  # 复查 D-FINE 时，SigLIP 在它认识的所有名字里，要把这个名字排进前这么多名
AGREED = 0.1  # SigLIP 说得清楚时，门槛可以低这么多（D-FINE 0.6 -> 0.5）
SECOND_SCORE = 0.25  # SigLIP 排第一的名字，D-FINE 自己给的把握也有这么多：改用这个名字（D-FINE 常把正确的排在第二）
# 下面这些数是 SigLIP 的相似度，在公开照片（Open Images）上挑、换一批照片检查过，再用测试录像验证
RANK2_GAP, RANK2_LIKE = 0.03, 0.09  # D-FINE 的名字在 SigLIP 那里只排第二：和第一名最多差这么多，而且至少这么像
CLEAR_LEAD, CLEAR_LIKE = 0.02, 0.11  # D-FINE 把握不够，或者改用它的第二选择：要领先别的名字这么多，而且至少这么像
ANIMAL_LEAD, ANIMAL_LIKE = 0.02, 0.1  # 动物之间改名：比 D-FINE 说的那种像这么多，而且至少这么像
SURE, SURE_GAP = 0.8, 0.02  # D-FINE 很有把握：SigLIP 排第几都行，和第一名差得不多就留。装着面的盘子、插着花的盆，SigLIP 说的是里面的东西
WORD_LEAD, WORD_LIKE = 0.035, 0.128  # 改成 WORDS 里的名字：要比 D-FINE 的所有名字都像，领先这么多，而且至少这么像
CONFIRM = 2
MIN_CHANGE = 0.01  # 和上次看的画面相比变化小于 1% 就不跑模型
MAX_OBJECTS = 20  # 一个事件里最多列这么多个
TILES = 2  # 除了整张看一次，再切成 2×2 块分别看（小东西才看得见）；1 = 只看整张
OVERLAP = 0.15  # 相邻两块互相重叠的比例，跨在缝上的东西至少在一块里是完整的
NMS_IOU = 0.5  # 同一类的两个框重叠超过这么多，算同一个东西，留把握高的
INSIDE = 0.8  # 同一类的小框有这么多在大框里面：是被切开的半个，和大框是同一个东西
NMS_IOU_ANY = 0.7  # 不同类的两个框几乎重合：是同一个东西被认成了两样（整张看时常把小猫认成狗），留把握高的
THREADS = 4
PROPOSE_SCORE = 0.3  # 写了 names 时，检测器把握到这么多的框也拿去给 SigLIP 看（可能是 COCO 以外的东西）
NAME_SCORE = 0.5  # SigLIP 认为是某个自定义名字的把握至少这么多才改名
MAX_NAMED = 12  # 每次最多给这么多个框起名（按检测器把握从高到低）；再多的照检测器的结果
MIN_SIDE = 40  # 框的短边小于这么多像素：SigLIP 看不清（远处的小车会被当成界面、白卡车被改成杯子），不起名也不剔除
DRAWN = 0.4  # 这种小框里有这么多像素是同一个灰度：是按钮、小图标（公开照片上最多 0.23，网页上被叫成交通标志的按钮都在 0.49 以上）
SUSPECT_EVERY = 30.0  # 两次问模型「这个小东西是什么」至少隔这么多秒
SUSPECT_KEEP = 60.0  # 等着问的可疑变化最多留这么多秒，再旧就不问了
SUSPECT_GAP = 1.0  # 比较前后画面找可疑的小变化，至少隔这么多秒（隔太近，远处的东西看不出在挪）
SUSPECT_VIEW = 200  # 裁下来的图边长至少这么多像素（原图），让模型看到周围
SUSPECT_SIDE = 640  # 放大到这么大再给模型
SUSPECT_TEXT_S = 15.0  # 最近这么多秒出过字的地方不算可疑
ZOOM_SIDE = 0.15  # 放大再认：每次裁多大一块（边长占屏幕宽的比例；2560 宽时是 384 像素，正好是 nano 的输入大小）
ZOOM_GAP = 1.0  # 和这么多秒以前的画面比，看哪里在动（隔太近，远处的东西看不出在挪）
ZOOM_AGAIN = 2.0  # 放大看过、没认出东西的地方，这么多秒内不再看（动画、光标一直在变，不能一直为它跑模型）
LOOK_TILES = 800  # MCP 的 look_at 指定的一块，长边超过这么多像素时也分块看（nano 的输入只有 384）
ZOOM_KEEP = 1.0  # 放大后认出的东西动了，这么多秒都没再认出来，就不找它了
MIN_GAP = 5.0  # 两个 object 事件之间至少隔这么多秒，中间的变化合成一条（看视频、开车时东西来来去去，不合并每分钟五十多条）。
# 新出现的一类东西只和它自己上次报的时间比，不等别的东西：只露面一两秒的，等完就报不出来了
WINDOW_LIKE = frozenset({"tv", "laptop"})  # 检测器常把整个浏览器、播放器窗口认成这两样
WINDOW_SHARE = 0.3  # 它们占屏幕这么大一块时当作误报
ZOOM_CHECK = 3.0  # 放大后认出的东西停着不动时，隔这么多秒也重新认一次：暗画面里换了场景，看起来也像「没变」
ZOOM_MISSES = 3
PAD = 0.1  # 裁框时四边各多留框宽高的 10%，让 SigLIP 看到一点周围
SMALL, SMALL_PAD = 130, 0.5  # 短边不到这么多像素的框很糊：四边各多留长边的一半，看得到周围才认得出（远处的船、车）
UI = "(ui)"  # 「这其实是界面/窗口」：赢了就说明检测器认错了，丢掉这个框
UI_TEXTS = ["a screenshot of a computer program window", "a web page with text",
            "an icon or button of a user interface", "a desktop wallpaper"]
# 公平原则：自定义名字不能用来认人（敌人、玩家、角色……），否则等于绕开了「不认人」
PEOPLE = re.compile(r"\b(person|people|persons|player|players|enemy|enemies|human|humans|man|men|woman|women|soldier|soldiers|"
                    r"character|characters|opponent|opponents|npc|npcs|teammate|teammates)\b|人|玩家|敌|角色|队友|对手", re.I)


class Stopped(Exception):
    """插件关掉了，不用再下载。"""


def preprocess(bgr: np.ndarray, size: int, normalize: bool = True) -> np.ndarray:
    """BGR 画面 -> 模型输入 [1, 3, size, size]：整张缩放（不裁剪），RGB，按 ImageNet 均值/方差归一化（和 RF-DETR 训练时一样；D-FINE 不用）。"""
    if bgr.ndim == 2:
        bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
    small = cv2.resize(bgr, (size, size), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return ((rgb - MEAN) / STD if normalize else rgb).transpose(2, 0, 1)[None].astype(np.float32)


def _varint(n: int) -> bytes:
    out = bytearray()
    while n > 127:
        out.append(n & 127 | 128)
        n >>= 7
    return bytes(out) + bytes([n])


def _read_varint(data: bytes, at: int) -> tuple[int, int]:
    """返回 (数, 后面的位置)。"""
    n = shift = 0
    while True:
        b = data[at]
        n, at, shift = n | (b & 127) << shift, at + 1, shift + 7
        if b < 128:
            return n, at


def dfine_fix(data: bytes) -> bytes:
    """D-FINE 有一步是「矩阵乘 33 个数的一维向量」，DirectML 会悄悄算错（几乎什么都认不出，也不报错）。
    在模型文件的内容里把这组数的形状 [33] 改成 [33, 1]，结果一样，DirectML 就算对了。

    ONNX 是 protobuf：形状多写一个 1（两个字节 08 01），再把包着它的两层（这组数、整张图）的长度各加 2。"""
    name = b"/model/decoder/integral/Identity_output_0"
    tensor = b"\x08\x21\x10\x01\x42" + _varint(len(name)) + name + b"J\x84\x01"  # 形状 33、float、名字、132 字节的数
    start = data.index(tensor)
    size = _varint(len(tensor) + 132)
    if data[start - len(size):start] != size:
        raise ValueError("unexpected D-FINE model file")
    at = 0
    while True:  # 最外层里找到整张图（第 7 项）
        key, at = _read_varint(data, at)
        value, after = _read_varint(data, at)
        if key == 7 << 3 | 2:
            break
        at = after + (value if key & 7 == 2 else 0)
    return b"".join((data[:at], _varint(value + 2), data[after:start - len(size)], _varint(len(tensor) + 134),
                     b"\x08\x21\x08\x01", data[start + 2:]))


def postprocess(boxes: np.ndarray, logits: np.ndarray, names: dict[int, str], width: int, height: int,
                min_score: float, classes: set[str] | None = None, people: bool = False, second: float = 0.0) -> list[dict]:
    """模型输出 -> [{"name", "score", "bbox": [x, y, w, h]}]（bbox 是输入图片的像素），按把握从高到低。
    second > 0：把握有这么多的别的名字也带上（"also": {名字: 把握}，没有人），给 Namer 用。

    boxes [N, 4] 是 0~1 的 (中心x, 中心y, 宽, 高)；logits [N, 类别数] 每类单独 sigmoid（DETR 不用 NMS）。
    不认识的类别号、不在 classes 里的都丢掉；person 只有 people 为真时才留下。"""
    probs = 1.0 / (1.0 + np.exp(-logits))
    cls = probs.argmax(axis=1)
    score = probs[np.arange(len(cls)), cls]
    out = []
    for i in np.argsort(-score):
        if score[i] < min_score:
            break
        name = names.get(int(cls[i]))
        if not name or (name in EXCLUDED and not people) or (classes and name not in classes):
            continue
        cx, cy, bw, bh = (float(v) for v in boxes[i])
        x0, y0 = max(cx - bw / 2, 0.0), max(cy - bh / 2, 0.0)
        x1, y1 = min(cx + bw / 2, 1.0), min(cy + bh / 2, 1.0)
        if x1 <= x0 or y1 <= y0:
            continue
        also: dict[str, float] = {}
        for c in np.flatnonzero(probs[i] >= second) if second else ():
            n = names.get(int(c))
            if n and n != name and n not in EXCLUDED and (not classes or n in classes):
                also[n] = max(also.get(n, 0.0), float(probs[i, c]))
        out.append({"name": name, "score": round(float(score[i]), 3),
                    "bbox": [round(x0 * width), round(y0 * height), round((x1 - x0) * width), round((y1 - y0) * height)],
                    **({"also": also} if also else {})})
    return out


def tile_boxes(width: int, height: int, n: int) -> list[tuple[int, int, int, int]]:
    """把画面切成 n×n 块（互相重叠 OVERLAP），返回每块的 (x, y, w, h)。n <= 1 时没有块。"""
    if n <= 1:
        return []
    out = []
    tw, th = width / (n - (n - 1) * OVERLAP), height / (n - (n - 1) * OVERLAP)
    for row in range(n):
        for col in range(n):
            x, y = round(col * tw * (1 - OVERLAP)), round(row * th * (1 - OVERLAP))
            out.append((x, y, min(round(tw), width - x), min(round(th), height - y)))
    return out


def iou(a: list[int], b: list[int]) -> float:
    ix = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def inside(a: list[int], b: list[int]) -> float:
    """两个框重叠部分占小的那个框的比例：1 = 小框整个在大框里面。"""
    ix = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    small = min(a[2] * a[3], b[2] * b[3])
    return ix * iy / small if small > 0 else 0.0


def merge(objects: list[dict]) -> list[dict]:
    """整张和各块找到的合在一起，按把握从高到低。算同一个东西、只留一个的情况：
    同一类、框重叠超过 NMS_IOU，或块里找到的小框几乎整个（INSIDE）在大框里（块里切出的半只猫 + 整张里的整只猫）——留把握高的，框用大的；
    （只对块里的小框这样做：整张里一个大框套着一个小框，可能真是两样东西，比如全屏误报的 tv 套着一个播放器）
    不同类、框几乎重合（超过 NMS_IOU_ANY）——留把握高的。"""
    kept: list[dict] = []
    for o in sorted(objects, key=lambda o: -o["score"]):
        for k in kept:
            if k["name"] == o["name"]:
                small = min(k, o, key=lambda b: b["bbox"][2] * b["bbox"][3])
                if iou(k["bbox"], o["bbox"]) >= NMS_IOU or (small.get("tile") and inside(k["bbox"], o["bbox"]) >= INSIDE):
                    if o["bbox"][2] * o["bbox"][3] > k["bbox"][2] * k["bbox"][3]:
                        k["bbox"] = list(o["bbox"])
                    break
            elif iou(k["bbox"], o["bbox"]) >= NMS_IOU_ANY:
                break
        else:
            kept.append(dict(o))
    for k in kept:
        k.pop("tile", None)
    return kept


def uncut(objects: list[dict], part: tuple[int, int, int, int], width: int, height: int) -> list[dict]:
    """在 part（x, y, w, h）这一块里找到的东西 -> 整张图的坐标。碰到这一块内侧边缘的（被切开的半个）丢掉。"""
    x, y, w, h = part
    out = []
    for o in objects:
        bx, by, bw, bh = o["bbox"]
        if not ((bx <= 2 and x > 0) or (by <= 2 and y > 0) or
                (bx + bw >= w - 2 and x + w < width) or (by + bh >= h - 2 and y + h < height)):
            out.append({**o, "bbox": [bx + x, by + y, bw, bh]})
    return out


def detect_tiled(detector, bgr: np.ndarray, tiles: int = TILES, min_score: float = MIN_SCORE,
                 classes: set[str] | None = None, people: bool = False) -> list[dict]:
    """整张看一次，再分块看（模型输入只有 384×384，整屏缩下去小东西就没了）。

    块里的框碰到块的内侧边缘（不是画面边缘）就丢掉：那是被切开的半个东西，整张或旁边的块里有完整的。"""
    extra = {"people": True} if people else {}
    found = detector.detect(bgr, min_score, classes, **extra)
    height, width = bgr.shape[:2]
    for x, y, w, h in tile_boxes(width, height, tiles):
        found += [{**o, "tile": True} for o in uncut(detector.detect(bgr[y:y + h, x:x + w], min_score, classes, **extra), (x, y, w, h), width, height)]
    return merge(found)


def parse_names(items) -> list[tuple[str, list[str]]]:
    """配置里的 names（写法和 builtin:labels 的 labels 一样，至少 1 个）。认人的名字直接报错（公平原则）。"""
    names = parse_labels(items, min_count=1)
    for name, texts in names:
        if any(PEOPLE.search(t) for t in [name, *texts]):
            raise ValueError(tr("names 里的「{n}」像是在认人；Glance 不认人（公平原则）",
                                "\"{n}\" in names looks like it recognizes people; Glance doesn't (fair-play rule)", n=name))
        if name == UI:
            raise ValueError(tr("名字不能叫 {n}", "A name can't be {n}", n=UI))
    return names


def parse_replaces(items) -> dict[str, str]:
    """names 里写了 "replaces": "remote"（或列表）的项：检测器的这一类直接叫这个名字。-> {类别: 名字}"""
    out: dict[str, str] = {}
    for item in items or []:
        if not isinstance(item, dict) or not item.get("replaces"):
            continue
        raw = item["replaces"]
        name = str(item.get("name") or item.get("text"))
        for c in (raw if isinstance(raw, list) else [raw]):
            c = str(c).strip().lower()
            if c in EXCLUDED:
                raise ValueError(tr("不能替换 {c}（公平原则：不认人）", "Can't replace {c} (fair-play rule: no people)", c=c))
            if c in out:
                raise ValueError(tr("{c} 被替换了两次", "{c} is replaced twice", c=c))
            out[c] = name
    return out


def drawn(bgr: np.ndarray, bbox: list[int]) -> bool:
    """框里大半是同一个颜色：画出来的按钮、图标，不是拍到的东西。"""
    x, y, w, h = bbox
    part = bgr[y:y + h, x:x + w]
    return part.size > 0 and bool(np.bincount(cv2.cvtColor(part, cv2.COLOR_BGR2GRAY).ravel()).max() >= DRAWN * part.shape[0] * part.shape[1])


def crop(bgr: np.ndarray, bbox: list[int], small: bool = False) -> np.ndarray:
    """按框裁一块，四边各多留 PAD；small：框很小时多留一些（见 SMALL）。"""
    x, y, w, h = bbox
    px, py = int(w * PAD), int(h * PAD)
    if small and min(w, h) < SMALL:
        px = py = int(max(w, h) * SMALL_PAD)
    return bgr[max(y - py, 0):y + h + py, max(x - px, 0):x + w + px]


class Namer:
    """用 SigLIP 2 再看一眼每个框：起自定义名字（names），或者认出「其实是界面」丢掉（recheck）。

    每个框只在这几个里选：检测器给的类别、自定义名字、界面（UI）。不在 80 类里乱选，免得把好好的猫改成别的。"""

    def __init__(self, coco: list[str], names: list[tuple[str, list[str]]], model_dir: Path,
                 device: str = "auto", threads: int = THREADS, labeler=None, replaces: dict[str, str] | None = None,
                 top: int = 0, words: tuple[str, ...] = ()):
        self.custom = [n for n, _ in names]
        # replaces：检测器的某一类直接换成自定义名字（如 remote -> 遥控器）。意思一样的两个名字放在一起比，
        # 把握会对半分，同一张图里会一个叫 remote、一个叫遥控器，所以这种情况由配置写明，不让它们比
        self.replaces = dict(replaces or {})
        unknown = [c for c in self.replaces if c not in coco]
        if unknown:
            raise ValueError(tr("replaces 里的 {c} 不是检测器认识的类别", "{c} in replaces is not a detector class", c=", ".join(unknown)))
        taken = {*coco, *self.custom}
        words = [w for w in words if w not in taken]
        labels = [(c, [f"a photo of a {c}"]) for c in [*coco, *words]] + names + [(UI, UI_TEXTS)]
        self.labeler = labeler or Labeler(labels, model_dir, device, threads)
        self.index = {n: i for i, (n, _) in enumerate(labels)}
        self.words, self.labels = words, [n for n, _ in labels]
        self.animals = [i for i, n in enumerate(self.labels) if n in ANIMALS]
        self.coco, self.top = len(coco), top  # top > 0：检测器给的名字要排进 SigLIP 心里的前 top 名，否则当作认错（见 _judge）
        self.lock = threading.Lock()  # 和 Detector.lock 一样

    def _judge(self, o: dict, emb: np.ndarray, min_score: float) -> dict | None:
        """top > 0 时：两个模型合起来决定这个框叫什么；None = 说不准，不报。"""
        if o["score"] < round(min_score - AGREED, 3):
            return None
        like = self.labeler.text_embs @ emb
        ui, names, words = like[self.index[UI]], like[:self.coco], like[self.coco:self.coco + len(self.words)]
        first, word = float(names.max()), float(words.max()) if len(words) else -1.0
        own = float(like[self.index[o["name"]]])
        rank = int((names > own).sum()) + 1
        renamed = {**o, "detector_name": o["name"], "named_by": "siglip"}
        if o["name"] in ANIMALS and o["score"] >= min_score:
            best = max(self.animals, key=lambda i: like[i])
            if like[best] >= max(own + ANIMAL_LEAD, ANIMAL_LIKE, ui):
                return {**renamed, "name": self.labels[best]}
        if word >= max(first + WORD_LEAD, WORD_LIKE, ui):
            return {**renamed, "name": self.words[int(words.argmax())]}
        if own >= ui:
            if rank == 1 and (o["score"] >= min_score or own >= max(word + CLEAR_LEAD, CLEAR_LIKE)):
                return o
            if 1 < rank <= self.top and o["score"] >= min_score and own >= max(first - RANK2_GAP, RANK2_LIKE):
                return o
            if o["score"] >= SURE and own >= max(first, word) - SURE_GAP:
                return o
        if rank > 1 and first >= max(own + CLEAR_LEAD, CLEAR_LIKE, ui):
            name = self.labels[int(names.argmax())]
            if o.get("also", {}).get(name, 0) >= SECOND_SCORE:
                return {**renamed, "name": name}
        if o["name"] in VEHICLES and max(first, word) >= ui and self.labels[int(like[:-1].argmax())] in VEHICLES:
            return o
        return None

    def name(self, bgr: np.ndarray, objects: list[dict], min_score: float, name_score: float = NAME_SCORE) -> list[dict]:
        """返回留下的框（按检测器把握从高到低）。改了名的带 named_by="siglip"、detector_name；都带 name_score。
        检测器把握低于 min_score 的框，只有被改成自定义名字、或 SigLIP 也这么认为（见 _judge）才留下。"""
        out = []
        look = []
        for o in objects:  # 小框和排在 MAX_NAMED 之后的：照检测器的结果（replaces 照样换名字）；小框是画出来的图标就丢掉
            small = min(o["bbox"][2], o["bbox"][3]) < MIN_SIDE
            if not small and len(look) < MAX_NAMED:
                look.append(o)
            elif small and self.top and drawn(bgr, o["bbox"]):
                continue
            elif o["score"] >= min_score:
                alias = self.replaces.get(o["name"])
                out.append({**o, "name": alias, "detector_name": o["name"], "named_by": "replaces"} if alias else dict(o))
        with self.lock:
            embs = list(self.labeler.embed([crop(bgr, o["bbox"], small=self.top > 0) for o in look])) if look else []
            if self.top:  # 小框连着周围看说不准的，再只看框里：杯子、椅子常要这样
                again = [i for i, o in enumerate(look) if min(o["bbox"][2:]) < SMALL and o["name"] not in EXCLUDED
                         and not self._judge(o, embs[i], min_score)]
                for i, emb in zip(again, self.labeler.embed([crop(bgr, look[i]["bbox"]) for i in again]) if again else []):
                    embs[i] = emb
        for o, emb in zip(look, embs):
            alias = self.replaces.get(o["name"])
            cand = [alias, UI] if alias else [o["name"], *[c for c in self.custom if c not in self.replaces.values()], UI]
            s = scores(emb, self.labeler.text_embs[[self.index.get(c, self.index[UI]) for c in cand]])
            best = int(s.argmax())
            judge = self.top and not alias and o["name"] not in EXCLUDED and not (0 < best < len(cand) - 1 and s[best] >= name_score)
            if judge:
                told = self._judge(o, emb, min_score)
                if told:
                    out.append({**told, "name_score": round(float(s[0]), 3)})
                continue
            if cand[best] == UI:
                continue  # 其实是窗口/网页/图标：检测器认错了
            if alias:
                if o["score"] >= min_score:
                    out.append({**o, "name": alias, "detector_name": o["name"], "named_by": "replaces",
                                "name_score": round(float(s[0]), 3)})
            elif 0 < best < len(cand) - 1 and s[best] >= name_score:
                out.append({**o, "name": cand[best], "detector_name": o["name"], "named_by": "siglip",
                            "name_score": round(float(s[best]), 3)})
            elif o["score"] >= min_score:
                out.append({**o, "name_score": round(float(s[0]), 3)})
        # 被 SigLIP 改了名的大框（比如「床」被改成「猫」），如果只是套着已经找到的同名小框：SigLIP 看到的是里面的猫，
        # 不是这个框本身。改回检测器的名字（把握够才留，不够就丢）
        area = lambda b: b["bbox"][2] * b["bbox"][3]
        final = []
        for o in out:
            if o.get("named_by") == "siglip" and any(
                    k is not o and k["name"] == o["name"] and area(k) < area(o) and inside(k["bbox"], o["bbox"]) >= INSIDE for k in out):
                if o["score"] >= min_score and o["name"] in self.custom:
                    final.append({k: v for k, v in o.items() if k not in ("detector_name", "named_by", "name_score")} | {"name": o["detector_name"]})
                continue
            final.append(o)
        final = [{k: v for k, v in o.items() if k != "also"} for o in final]
        return merge(final) if self.top else sorted(final, key=lambda o: -o["score"])  # 改了名以后，几个框可能是同一样东西了


def whole_window(o: dict, width: int, height: int) -> bool:
    """占了一大块屏幕的 tv / laptop：多半是把软件窗口认成了显示屏。"""
    return o["name"] in WINDOW_LIKE and o["bbox"][2] * o["bbox"][3] >= WINDOW_SHARE * width * height


def net_changes(changes: list[dict]) -> list[dict]:
    """攒下来的变化合成最后的结果：出现又消失的不用说；一直在移动的只说从哪到哪；消失的不用再说它移动过。"""
    out: dict[int, dict] = {}
    for c in changes:
        old = out.pop(c["id"], None)
        if old is None or c["change"] in ("left", "taken"):
            out[c["id"]] = c
        elif c["change"] == "gone":
            if old["change"] != "appear":
                out[c["id"]] = c
        elif old["change"] == "move":
            if c["change"] != "move":
                out[c["id"]] = c
            elif c["region"] != old["from_region"]:  # 又回到原来那一格的不用说
                out[c["id"]] = {**c, "from_region": old["from_region"]}
        else:  # 出现（或没人看着）以后又移动：还是说它出现，位置用新的
            out[c["id"]] = {**old, "bbox": c["bbox"], "region": c["region"]}
    return list(out.values())


def summary(objects: list[dict]) -> str:
    """「cat ×2, remote」：看到了哪些东西、各几个（按名字排，用来判断「变没变」，不看位置和把握）。"""
    counts: dict[str, int] = {}
    for o in objects:
        counts[o["name"]] = counts.get(o["name"], 0) + 1
    return ", ".join(n if c == 1 else f"{n} ×{c}" for n, c in sorted(counts.items()))


class Detector:
    """RF-DETR 或 D-FINE 的 ONNX 模型。detect(图片) -> 找到的东西（见 postprocess）。"""

    def __init__(self, model_dir: Path, device: str = "auto", threads: int = THREADS):
        config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        self.names = {int(k): str(v) for k, v in (config.get("id2label") or {}).items()}
        pre = json.loads((model_dir / "preprocessor_config.json").read_text(encoding="utf-8"))
        self.size = int((pre.get("size") or {}).get("height") or 512)
        self.normalize = config.get("model_type") != "d_fine"
        data = None
        if not self.normalize:
            names = {k: DFINE_NAMES.get(v.lower(), v.lower()) for k, v in self.names.items()}
            self.names = {k: v for k, v in names.items() if v != "none" and v not in WORN}
            data = dfine_fix((model_dir / "model.onnx").read_bytes())
        self.session = open_session(model_dir / "model.onnx", device, threads, dims={"batch_size": 1, "height": self.size, "width": self.size}, data=data, check=lambda s: s.run(
            None, {"pixel_values": np.zeros((1, 3, self.size, self.size), np.float32)}))
        self.device = self.session.get_providers()[0].replace("ExecutionProvider", "")
        self.outputs = [o.name for o in self.session.get_outputs()]
        self.second = 0.0  # 见 postprocess
        self.lock = threading.Lock()  # 插件线程和 look_at 都会来；DirectML 的模型不能两个线程同时跑

    def detect(self, bgr: np.ndarray, min_score: float = MIN_SCORE, classes: set[str] | None = None,
               people: bool = False) -> list[dict]:
        with self.lock:
            out = dict(zip(self.outputs, self.session.run(None, {"pixel_values": preprocess(bgr, self.size, self.normalize)})))
        h, w = bgr.shape[:2]
        return postprocess(out["pred_boxes"][0], out["logits"][0], self.names, w, h, min_score, classes, people, self.second)


def suspect_crop(bgr: np.ndarray, bbox: list[int]) -> np.ndarray:
    """以 bbox 为中心裁一块方图（碰到画面边缘就往里挪），放大到 SUSPECT_SIDE。"""
    h, w = bgr.shape[:2]
    side = min(max(SUSPECT_VIEW, 3 * max(bbox[2:])), h, w)
    x = min(max(bbox[0] + bbox[2] // 2 - side // 2, 0), w - side)
    y = min(max(bbox[1] + bbox[3] // 2 - side // 2, 0), h - side)
    return cv2.resize(bgr[y:y + side, x:x + side], (SUSPECT_SIDE, SUSPECT_SIDE), interpolation=cv2.INTER_CUBIC)


def suspect_prompt(direction: str, people: bool = False) -> str:
    if people:
        return tr('这是屏幕上一小块画面的放大图。图中间附近有个很小的东西在向{d}移动。它是什么？'
                  '只用 JSON 回答：{{"real": 看得出是什么东西（或者是个人）时为 true；看不清、是鼠标/文字/按钮/进度条等界面元素时为 false, '
                  '"what": "一句话，不超过 20 个字，看不清就写空字符串"}}。是人时只说「一个人」和在做什么，不要猜是谁。',
                  'This is an enlarged crop of a small part of the screen. Something very small near the middle is moving {d}. What is it? '
                  'Answer in JSON only: {{"real": true if you can tell what it is (a thing or a person); false if unclear, or if it is a '
                  'mouse pointer, text, button, progress bar or other UI, "what": "one short sentence, empty if unclear"}}. '
                  'For a person, only say "a person" and what they are doing; do not guess who.', d=direction_label(direction))
    return tr('这是屏幕上一小块画面的放大图。图中间附近有个很小的东西在向{d}移动。它是什么？'
              '只用 JSON 回答：{{"real": 看得出是什么东西时为 true；看不清、是鼠标/文字/按钮/进度条等界面元素、或者是人时为 false, '
              '"what": "一句话，不超过 20 个字，看不清就写空字符串"}}。不要描述人。',
              'This is an enlarged crop of a small part of the screen. Something very small near the middle is moving {d}. What is it? '
              'Answer in JSON only: {{"real": true if you can tell what thing it is; false if unclear, if it is a mouse pointer, text, '
              'button, progress bar or other UI, or if it is a person, "what": "one short sentence, empty if unclear"}}. '
              'Do not describe people.', d=direction_label(direction))


def parse_suspect(text: str, people: bool = False) -> str:
    """模型的回答 -> 是什么；看不清、是界面、不是要的格式时是空字符串；是人时也是，除非 people 为真。"""
    m = re.search(r"\{.*\}", text, re.S)
    try:
        data = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        return ""
    what = " ".join(str(data.get("what") or "").split())
    return "" if data.get("real") is not True or (not people and PEOPLE.search(what)) else what


class SuspectAsker:
    """可疑的小变化 -> 问看图模型。不求及时：一次只问一个，每 every_s 秒最多一次；等着的只留最新的一个。
    问的时候在自己的线程里，不耽误看画面。"""

    def __init__(self, options, log_dir: Path | None = None, post=None, threaded: bool = True):
        from .model_plugin import USAGE_FILE, Model

        if not isinstance(options, dict):
            raise ValueError(tr('builtin:objects 的 suspect 要写成 {"apps": [...], ...}', 'suspect of builtin:objects must be {"apps": [...], ...}'))
        apps = options.get("apps") or []
        self.apps = {str(a).lower() for a in (apps if isinstance(apps, list) else [apps])}
        if not self.apps:
            raise ValueError(tr("suspect 必须写 apps（只在这几个程序里留意小变化，比如视频播放器；不要写游戏）",
                                "suspect needs apps (small changes are only watched in these programs, e.g. a video player; don't list games)"))
        self.every = max(float(options.get("every_s", SUSPECT_EVERY)), 1.0)
        self.model = Model(options, "local", post, log_dir / USAGE_FILE if log_dir else None)
        self.threaded = threaded
        self.watch = SuspectWatch()
        self.waiting: dict | None = None
        self.last_ask = self.last_look = float("-inf")
        self.asked = self.told = 0
        self.busy = False

    def look(self, ctx, img: np.ndarray, gray: np.ndarray, ignore: list[list[int]], origin: tuple[int, int],
             app: str, screen: int | None, stop: threading.Event, people: bool = False) -> None:
        now = ctx.now()
        if now - self.last_look < SUSPECT_GAP * 0.95:
            return
        self.last_look = now
        h, w = img.shape[:2]
        for s in self.watch.feed(gray, w, h, ignore):
            x, y, bw, bh = s["bbox"]
            self.waiting = {**s, "image": suspect_crop(img, s["bbox"]), "bbox": [x + origin[0], y + origin[1], bw, bh],
                            "app": app, "screen": screen, "ts": now, "people": people}
        if self.waiting is not None and now - self.waiting["ts"] > SUSPECT_KEEP:
            self.waiting = None
        if self.waiting is None or self.busy or now - self.last_ask < self.every or not self.model.usable(ctx, now):
            return
        item, self.waiting = self.waiting, None
        self.last_ask, self.busy = now, True
        if self.threaded:
            threading.Thread(target=self._ask, args=(ctx, item, stop), name="objects-suspect", daemon=True).start()
        else:
            self._ask(ctx, item, stop)

    def _ask(self, ctx, item: dict, stop: threading.Event) -> None:
        from .model_plugin import encode_jpeg

        try:
            self.asked += 1
            reply = self.model.call(ctx, suspect_prompt(item["direction"], item["people"]), encode_jpeg(item["image"]))
            what = parse_suspect(reply[0], item["people"]) if reply else ""
            if not what or stop.is_set():
                return
            self.told += 1
            ctx.emit("model", text=tr("{w}有个小东西在向{d}移动，可能是：{t}", "Something small moving {d} ({w}), maybe: {t}",
                                      w=region_label(item["region"]), d=direction_label(item["direction"]), t=what),
                     trigger="suspect", provider=self.model.provider.name, model=self.model.provider.model,
                     latency_ms=reply[1], cost_usd=round(reply[2], 6))
        finally:
            self.busy = False


class Zoomer:
    """放大再认（zoom）：余光发现哪里在动，就把原图上那一小块裁出来，让检测器单独认一次。

    每次最多看三块：一块跟着已经认出、还在动的东西，一块去看别处的动静，偶尔一块复查。停着不动的几秒才复查一次，平时算它还在；
    整张/分块也能看到的就不用管了。"""

    def __init__(self):
        self.runs = 0  # 放大看过几次
        self.reset()

    def reset(self) -> None:
        self.grays: list[tuple[float, np.ndarray, list]] = []  # 最近 ZOOM_GAP 秒的（时间, 画面, 当时已经认出的框），第一张最旧
        self.waiting: dict[tuple[int, int], float] = {}  # 小格 -> 从什么时候开始等着看（刚看过的是看它的时间）
        self.looked: dict[tuple[int, int], float] = {}  # 小格 -> 上次放大看它的时间
        self.found: list[dict] = []  # 放大后认出的 {"obj", "gray"（认出时的画面）, "seen"（最后认出的时间）, "tried"（最后去看的时间）, "ok"（真的认出来的时间）, "misses"}

    def look(self, detect, img: np.ndarray, gray: np.ndarray, known: list[dict], places: list[list[int]], now: float) -> list[dict]:
        """detect(裁下来的图) -> 找到的东西；known：整张/分块已经认出的；places：不用看的地方（正在出字）。返回放大后才认出的东西。"""
        height, width = img.shape[:2]
        self.grays.append((now, gray, [k["bbox"] for k in known]))
        while len(self.grays) > 2 and now - self.grays[1][0] >= ZOOM_GAP * 0.95:
            self.grays.pop(0)
        _, old, known_then = self.grays[0]
        if old.shape != gray.shape or picture_shift(old, gray) != (0.0, 0.0) or camera_moving(old, gray):
            last = self.grays[-1]
            self.reset()  # 镜头在动：到处都在变
            self.grays = [last]
            return []

        def new(o: dict, others: list[dict]) -> bool:
            return not any(overlap(o["bbox"], k["bbox"]) >= 0.3 or inside(o["bbox"], k["bbox"]) >= INSIDE for k in others)

        def zoom(x: float, y: float) -> list[dict]:
            """以 (x, y) 为中心放大看一次，只要还没认出的。"""
            side = min(round(ZOOM_SIDE * width), height, width)
            x0, y0 = min(max(round(x - side / 2), 0), width - side), min(max(round(y - side / 2), 0), height - side)
            self.runs += 1
            return [o for o in uncut(detect(img[y0:y0 + side, x0:x0 + side]), (x0, y0, side, side), width, height) if new(o, known)]

        self.found = [f for f in self.found if new(f["obj"], known)]
        stay = [f for f in self.found if not box_changed(f["gray"], gray, f["obj"]["bbox"], width)]
        moved = [f for f in self.found if not any(f is s for s in stay)]
        for f in stay:
            f["seen"] = now
        stale = [f for f in stay if now - f["ok"] >= ZOOM_CHECK and not np.array_equal(f["gray"], gray)]
        if stale:  # 看起来没变，但画面别处变了：最久没真的认过的那个，去认一次；连着 ZOOM_MISSES 次认不出就是不在了
            f = min(stale, key=lambda f: f["ok"])
            x, y, w, h = f["obj"]["bbox"]
            if any(o["name"] == f["obj"]["name"] and overlap(o["bbox"], f["obj"]["bbox"]) >= 0.3 for o in zoom(x + w / 2, y + h / 2)):
                f["ok"], f["misses"] = now, 0
            else:
                f["misses"] += 1
                if f["misses"] >= ZOOM_MISSES:
                    stay = [s for s in stay if s is not f]
        fresh: list[dict] = []
        if moved:  # 跟着：最久没看的那个，它旁边的也一起看到了
            target = min(moved, key=lambda f: f["tried"])
            target["tried"] = now
            x, y, w, h = target["obj"]["bbox"]
            fresh = [o for o in zoom(x + w / 2, y + h / 2) if box_changed(old, gray, o["bbox"], width)
                     or any(overlap(o["bbox"], f["obj"]["bbox"]) > 0 for f in moved)]
        cell = ZOOM_SIDE / 2
        seen = [*known, *(f["obj"] for f in stay), *fresh]
        ignore = [[v / width for v in b] for b in [*(o["bbox"] for o in seen), *known_then, *places]]  # 认出的东西刚离开的地方也不用看
        moving = moving_cells(old, gray, cell, ignore)
        self.waiting = {c: self.waiting.get(c, now) for c in moving}
        ready = [c for c in moving if now - self.looked.get(c, float("-inf")) >= ZOOM_AGAIN]
        if ready:  # 看别处：等得最久的先看，一样久的看变得多的
            c = min(ready, key=lambda c: (self.waiting[c], -moving[c]))
            self.looked[c] = self.waiting[c] = now
            # 只要在动的；旁边停着的车不要，不然看别处时它们就「消失」了
            fresh += [o for o in zoom((c[0] + 0.5) * cell * width, (c[1] + 0.5) * cell * width)
                      if box_changed(old, gray, o["bbox"], width) and new(o, fresh)]
        stay = [f for f in stay if new(f["obj"], fresh)]
        # 动了、这次没再认出来的：先记着去哪里找，超过 ZOOM_KEEP 秒就算了。位置已经不对，不放进结果
        lost = [f for f in moved if now - f["seen"] < ZOOM_KEEP and new(f["obj"], fresh)]
        self.found = [*stay, *lost, *({"obj": o, "gray": gray, "seen": now, "tried": now, "ok": now, "misses": 0} for o in fresh)]
        return [f["obj"] for f in stay] + fresh


class ObjectsPlugin:
    """builtin:objects。options 见模块说明和 README。"""

    PLUGIN = {"name": "builtin:objects", "events": ["focus", "lifecycle"]}

    def __init__(self, options: dict, detector_factory=None, start_thread: bool = True, namer_factory=None,
                 log_dir: Path | None = None, post=None, full: bool = False):
        self.full = full  # 满载档：在显卡上看得更勤
        self.on_gpu = gpu.available() and options.get("device") != "cpu"
        big = self.on_gpu and gpu.room(gpu.OBJECTS_MB)
        self.model = str(options.get("model") or ("dfine-l" if big else "nano")).lower()
        if self.model not in MODELS:
            raise ValueError(tr("builtin:objects 的 model 只能是 {m}，现在是 {v!r}", "model of builtin:objects must be one of {m}, not {v!r}",
                                m=" / ".join(MODELS), v=self.model))
        self.dfine = self.model.startswith("dfine")
        self.every = max(float(options.get("every_s", EVERY)), 0.05)
        self.min_score = float(options.get("min_score", DFINE_SCORE if self.dfine else MIN_SCORE))
        self.tiles = max(int(options.get("tiles", TILES)), 1)
        self.confirm = max(int(options.get("confirm", CONFIRM)), 1)
        self.gone = self.confirm
        self.user_set = {k for k in ("every_s", "confirm") if k in options}  # 用户写了的，用上显卡时也不改
        self.min_change = float(options.get("min_change", MIN_CHANGE))
        self.model_dir = Path(options.get("model_dir") or Path("models") / MODELS[self.model][1])
        self.download = bool(options.get("download", True))
        self.device = str(options.get("device", "auto"))
        self.threads = int(options.get("threads", THREADS))
        classes = options.get("classes") or []
        self.classes = {str(c).lower() for c in (classes if isinstance(classes, list) else [classes])} or None
        apps = options.get("apps") or []
        self.apps = {str(a).lower() for a in (apps if isinstance(apps, list) else [apps])}
        people = options.get("people_apps") or []
        self.people_apps = {str(a).lower() for a in (people if isinstance(people, list) else [people])}
        self.people = False  # 现在前台的程序看不看人
        self.factory = detector_factory or (lambda: Detector(self.model_dir, self.device, self.threads))
        # 第 2 步：SigLIP 给框起名字（names）/ 剔除其实是界面的框（recheck）。用和 builtin:labels 同一个模型文件夹
        self.names = parse_names(options["names"]) if options.get("names") else []
        self.replaces = parse_replaces(options.get("names"))
        self.recheck = bool(options.get("recheck", bool(self.names)))
        self.auto_recheck = "recheck" not in options and not self.names and (not full or self.dfine) and (big or not self.on_gpu)  # 日常档（D-FINE 不分档）、模型在显卡上跑时，加载后自动打开
        self.name_score = float(options.get("name_score", NAME_SCORE))
        self.propose_score = float(options.get("propose_score", PROPOSE_SCORE))
        self._sizes: dict[Path, int] = {}  # 这次在下载的文件 -> 已经下好多少字节
        self.failed = ""  # 下载或加载出了什么错
        self._to_get, self._told, self._told_at = 0, -1, 0.0  # 一共要下载多少 MB；上次报的百分之几、什么时候
        self.siglip_dir = Path(options.get("siglip_dir") or Path("models") / SIGLIP_NAME)
        self.namer_factory = namer_factory or (lambda det: Namer(
            [n for n in dict.fromkeys(det.names.values()) if self.people_apps or n not in EXCLUDED], self.names, self.siglip_dir, self.device, self.threads,
            replaces=self.replaces, top=DFINE_TOP if self.dfine else 0, words=WORDS if self.dfine and not self.classes else ()))
        self.namer = None
        self.tracker = ObjectTracker(self.confirm) if options.get("track", True) else None
        self.suspect = SuspectAsker(options["suspect"], log_dir, post, threaded=start_thread) if options.get("suspect") else None
        self.zoom = Zoomer() if options.get("zoom") else None
        self.second = SecondLook(options["second_look"], post) if wanted(options) else None
        self.want_background = options.get("background")  # 没写（None）：检测模型在显卡上跑才打开
        if self.want_background is None and self.on_gpu and not big:
            self.want_background = False
        self.background_dir = Path(options.get("background_dir") or Path("models") / background.FOLDER)
        self.background = None  # 加载好的 background.Background
        self.pictures = None  # 加载好的 pictures.Pictures：每张图整个是什么
        self.scenery: list[dict] = []  # 上次认出的背景
        self._second_thread: threading.Thread | None = None
        self.raw: list[dict] = []  # 上次认出的，还没经过 second_look
        self.base: list[dict] = []  # 上次整张/分块看到的（不含放大后才认出的）
        self.start_thread = start_thread
        self.ctx = None
        self.detector = None
        self.app = ""
        self.screen: int | None = None
        self.origins: dict[int, tuple[int, int]] = {}  # 屏幕编号 -> 左上角在虚拟桌面的坐标
        self.behind: dict[str, dict] = {}  # 每种背景最后一次看到的样子
        self.levels: dict[str, int] = {}  # 已经算数的「看到了什么」：名字 -> 几个（CROWD 个以上都算 CROWD）
        self.flips: dict[str, int] = {}  # 和 levels 不一样的名字 -> 已经连续几次不一样
        self.last_names: str | None = None  # 上一个事件的 names（确切数目）
        self.min_gap = max(float(options.get("min_gap_s", MIN_GAP)), 0.0)
        self.told_at = float("-inf")  # 上一个事件的时间
        self.named_at: dict[str, float] = {}  # 每一类东西上次报出去的时间
        self.new_kind = False  # 刚出现了一类东西，而且最近 min_gap 秒没报过它
        self.held: list[dict] = []  # 还没报出去的变化
        self.held_set = False  # 「看到了什么」变了，还没报出去
        self.last_thumb = None
        self.last_gray = None  # 上次跑模型时的画面（fine_gray），看东西所在的地方变没变、画面平移了多少
        self.pan_from, self.pan_age = None, 0  # 用来判断画面平移的旧画面，和它是几次之前的
        self.last_screen: int | None = None
        self.last: tuple | None = None  # 上一次模型的结果 (objects, 毫秒, 颜色分布)；坐标是这块屏幕内的
        self.runs = 0
        self.total_ms = 0.0
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def setup(self, ctx) -> None:
        self.ctx = ctx
        if self.suspect is not None:
            ctx.log.info(self.suspect.model.privacy_note(True, tr("物体插件：可疑的小变化", "Objects plugin: suspicious small changes")))
            self.suspect.model.load_usage(ctx)
        if self.start_thread:  # 下载和加载模型可能要很久，放在自己的线程里，不卡 Glance 启动
            self._thread = threading.Thread(target=self._loop, name="objects", daemon=True)
            self._thread.start()
            if self.second is not None:
                self._second_thread = threading.Thread(target=self.second.run, args=(ctx.log, self._stop), name="objects-second-look", daemon=True)
                self._second_thread.start()

    def on_event(self, event: dict) -> None:
        kind = event.get("type")
        if kind == "lifecycle" and event.get("screens"):
            with self._lock:
                self.origins = {s["screen"]: (int(s["left"]), int(s["top"])) for s in event["screens"]}
        elif kind == "focus":
            with self._lock:
                self.app = event.get("app") or ""
                self.screen = event.get("screen")
            self._wake.set()

    def shutdown(self) -> None:
        self._stop.set()
        self._wake.set()
        if self.second is not None:
            self.second.wake()
        for thread in (self._thread, self._second_thread):
            if thread is not None:
                thread.join(5)
        if self.ctx is not None and self.runs:
            self.ctx.log.info(tr("物体插件：看了 %d 次，平均每次 %.0f 毫秒", "Objects plugin: %d looks, %.0f ms each on average"),
                              self.runs, self.total_ms / self.runs)
        if self.ctx is not None and self.second is not None and self.second.asked:
            self.ctx.log.info(tr("再看一眼：问了 %d 次，%d 次说认错了", "Second look: asked %d times, %d times the name was wrong"),
                              self.second.asked, self.second.dropped)
        if self.ctx is not None and self.suspect is not None and self.suspect.asked:
            self.ctx.log.info(tr("物体插件：可疑的小变化问了模型 %d 次，报告了 %d 次", "Objects plugin: asked the model about small changes %d times, reported %d"),
                              self.suspect.asked, self.suspect.told)

    def missing(self) -> dict[str, int]:
        """按现在的设置，还要下载哪些模型：{名字: MB}。"""
        if not self.download:
            return {}
        out = {}
        if any(not (self.model_dir / n).is_file() for n in MODEL_FILES):
            out[self.model] = MODEL_MB[self.model]
        scenery = self.want_background or (self.want_background is None and self.on_gpu)
        if self.names or self.recheck or (self.auto_recheck and self.on_gpu) or scenery:
            if mb := sum(size for n, size in SIGLIP_MB.items() if not (self.siglip_dir / n).is_file()):
                out[SIGLIP_NAME] = mb
        if scenery and any(not (self.background_dir / n).is_file() for n in background.MODEL_FILES):
            out[background.FOLDER] = background.SIZE_MB
        return out

    def _download(self, folder: Path, *where, **kw) -> None:
        """下载，边下边发 download 事件（图形界面的进度从这里来）。"""
        def progress(path: Path, size: int) -> None:
            if self._stop.is_set():
                raise Stopped
            self._sizes[path] = size
            got = min(int(sum(self._sizes.values()) / 1e6), self._to_get)
            percent, now = 100 * got // max(self._to_get, 1), time.monotonic()
            if percent != self._told and now - self._told_at >= 1:
                self._told, self._told_at = percent, now
                self._tell_download("downloading", got)

        download(folder, *where, log=self.ctx.log.info, progress=progress, **kw)

    def _tell_download(self, state: str, got: int, error: str = "") -> None:
        text = {"downloading": f"Downloading object models: {got} of {self._to_get} MB", "done": "Object models downloaded",
                "failed": f"Downloading object models failed: {error}"}[state]
        self.ctx.emit("download", what="objects", state=state, done_mb=got, total_mb=self._to_get, **({"error": error} if error else {}),
                      text=text, priority="low")

    def load(self) -> bool:
        """报告下载的开始和结果，中间是 _load。"""
        need = self.missing()
        self._to_get = sum(need.values())
        if need:
            self.ctx.log.info(tr("物体插件：第一次用，要下载 %s，一共约 %d MB", "Objects plugin: first use, downloading %s, about %d MB in total"), ", ".join(need), self._to_get)
            self._tell_download("downloading", 0)
        self.failed = ""
        ok = self._load()
        if need and not self._stop.is_set():
            left = self.missing()
            broken = bool(left) and bool(self.failed)
            self._tell_download("failed" if broken else "done", self._to_get - sum(left.values()), self.failed if broken else "")
        return ok

    def _load(self) -> bool:
        """下载（需要时）并加载模型。失败时写一行提示，返回 False。"""
        missing = [n for n in MODEL_FILES if not (self.model_dir / n).is_file()]
        try:
            if missing:
                if not self.download:
                    self.ctx.log.warning(tr("物体插件：%s 里缺少模型文件 %s，而且 download 关掉了",
                                            "Objects plugin: model files %s missing in %s and download is off"),
                                         self.model_dir, ", ".join(missing))
                    return False
                self._download(self.model_dir, MODEL_URL.format(repo=MODELS[self.model][0]), files=MODEL_FILES)
            if (self.names or self.recheck) and any(not (self.siglip_dir / n).is_file() for n in SIGLIP_FILES):
                if not self.download:
                    raise FileNotFoundError(tr("{d} 里缺少 SigLIP 模型文件", "SigLIP model files missing in {d}", d=self.siglip_dir))
                self._download(self.siglip_dir)
            started = time.perf_counter()
            self.detector = self.factory()
            if self.auto_recheck and getattr(self.detector, "device", "CPU") != "CPU":
                self._auto_recheck()
            elif self.names or self.recheck:
                self.namer = self._make_namer(self.detector)
            if self.want_background or (self.want_background is None and getattr(self.detector, "device", "CPU") != "CPU"):
                self._load_background()
            if self.full and getattr(self.detector, "device", "CPU") != "CPU":
                self._use_gpu_pace()
        except Stopped:
            return False
        except Exception as e:  # 下载断了、文件坏了、缺库：插件不工作，Glance 照常运行
            self.failed = str(e)
            self.ctx.log.warning(tr("物体插件用不了：%s", "Objects plugin unavailable: %s"), e)
            return False
        self.ctx.log.info(tr("物体插件：模型已加载（%s%s，%s，%.1f 秒），只在本机处理",
                             "Objects plugin: model loaded (%s%s, %s, %.1f s), processed on this computer only"),
                          MODELS[self.model][1], (tr(" + SigLIP 2，%d 个自定义名字", " + SigLIP 2, %d custom names") % len(self.names)) if self.namer else "",
                          getattr(self.detector, "device", "?"), time.perf_counter() - started)
        return True

    def _auto_recheck(self) -> None:
        """没写 recheck、模型在显卡上跑：打开复查。复查的模型用不了时照常认东西，只是不复查。"""
        try:
            if any(not (self.siglip_dir / n).is_file() for n in SIGLIP_FILES):
                if not self.download:
                    return
                self._download(self.siglip_dir)
            self.namer = self._make_namer(self.detector)
            self.recheck = True
        except Stopped:
            raise
        except Exception as e:
            self.failed = str(e)
            self.ctx.log.warning(tr("物体插件：复查用不了，不复查继续认：%s", "Objects plugin: re-check unavailable, going on without it: %s"), e)

    def _load_background(self) -> None:
        """认背景的模型用不了时照常认东西，只是不认背景。"""
        try:
            if self.download:
                self._download(self.background_dir, background.MODEL_URL, files=background.MODEL_FILES)
                self._download(self.siglip_dir)
            self.background = background.Background(self.background_dir, self.siglip_dir, self.device, self.threads)
            self.pictures = self._make_pictures(self.namer)
        except Stopped:
            raise
        except Exception as e:
            self.failed = str(e)
            self.ctx.log.warning(tr("物体插件：认不了背景，只认东西：%s", "Objects plugin: can't recognize backgrounds, objects only: %s"), e)

    def _look_background(self, img: np.ndarray, objects: list[dict], masks: bool = False) -> list[dict]:
        """这张图里的背景；检测器已经认出同名的（比如花）就不重复说。"""
        if self.background is None:
            return []
        names, out = {o["name"] for o in objects}, []
        found = self.background.look(img, masks=True) if masks else self.background.look(img)  # 算远近时不认「整张图是什么」：一整张图没有一个远近
        for b in found + (self.pictures.look(img) if self.pictures is not None and not masks else []):
            if b["name"] not in names and (not self.classes or b["name"] in self.classes):
                names.add(b["name"])
                out.append(b)
        return out

    def _make_pictures(self, namer):
        """认「这张图是什么」要和很多名字比，用 D-FINE 起名时现成的那几百个；没有它们（nano、没开复查）就不认。"""
        if namer is None or not self.dfine or not getattr(namer, "words", None):
            return None
        names = namer.labels[:namer.coco + len(namer.words)]
        vocab = {n: namer.labeler.text_embs[i] for i, n in enumerate(names) if n not in EXCLUDED}
        return pictures.Pictures(self.siglip_dir, vocab, self.device, self.threads)

    def _make_namer(self, detector):
        namer = self.namer_factory(detector)
        if self.dfine:
            detector.second = SECOND_SCORE
        return namer

    def _look_score(self) -> float:
        """有 SigLIP 复查时，把握到多少的框就拿去给它看。"""
        if self.names:
            return self.propose_score
        return round(self.min_score - AGREED, 3) if self.dfine else self.min_score

    def _use_gpu_pace(self) -> None:
        """模型在显卡上跑：看得更勤。"""
        if "every_s" not in self.user_set:
            self.every = GPU_EVERY_NAMES if self.namer is not None else GPU_EVERY
        if "confirm" not in self.user_set:
            self.confirm = max(round(APPEAR_S / self.every), CONFIRM)
            self.gone = max(round(GONE_S / self.every), CONFIRM)
        if self.tracker is not None:
            self.tracker.confirm, self.tracker.gone, self.tracker.fast = self.confirm, self.gone, self.every <= 0.5

    def _loop(self) -> None:
        try:
            if not self.load():
                return
            fails = 0
            while not self._stop.is_set():
                started = time.monotonic()
                try:
                    self.step()
                    fails = 0
                except Exception as e:  # 这一次没看成：歇一会儿再看，越错歇得越久
                    fails += 1
                    self.ctx.log.warning(tr("物体插件：出错了，稍后再试：%s", "Objects plugin: error, trying again soon: %s"), e)
                    self._stop.wait(min(2 ** fails, 60))
                self._wake.wait(max(self.every * self.ctx.slower() - (time.monotonic() - started), 0))
                self._wake.clear()
        finally:  # 运行中途也会被关掉（AI 自动）：CPU 上的模型马上放掉内存；显卡上的留着下次用（见 gpu.py）
            self.detector = self.namer = self.background = self.pictures = None

    def step(self) -> None:
        """看一次画面（测试里直接调用它）。"""
        with self._lock:
            screen, app = self.screen, self.app
            origin = self.origins.get(screen, (0, 0)) if screen else (
                min((o[0] for o in self.origins.values()), default=0), min((o[1] for o in self.origins.values()), default=0))
        if self.apps and app.lower() not in self.apps:
            # 不在 apps 里的程序不看；回来时从头确认，重新发
            self._forget()
            return
        people = app.lower() in self.people_apps
        if people != self.people:  # 看人和不看人的程序之间切换：从头来，不把上一个程序里的人带过来
            self._forget()
            self.people = people
        img = self.ctx.grab(screen=screen) if screen else self.ctx.grab()
        if img is None:
            return
        if screen != self.last_screen:  # 换了屏幕：坐标不是一回事了，重新编号
            self.last_screen, self.last_gray, self.pan_from = screen, None, None
            if self.tracker is not None:
                self.tracker.reset()
            if self.zoom is not None:
                self.zoom.reset()
        height, width = img.shape[:2]
        gray = fine_gray(img) if self.tracker is not None or self.suspect is not None or self.zoom is not None else None
        if self.suspect is not None:
            if app.lower() in self.suspect.apps:
                self.suspect.look(self.ctx, img, gray, self._known_places(origin), origin, app, screen, self._stop, people)
            else:
                self.suspect.watch.reset()
        small = thumb(img)
        still = self.last_thumb is not None and changed(small, self.last_thumb) < self.min_change
        if still and self.tracker is not None and self.last_gray is not None:
            # 小东西挪开了，整个画面算下来几乎没变：看它原来待的地方变没变
            still = not any(box_changed(self.last_gray, gray, o["bbox"], width) for o in self.tracker.confirmed())
        shift, camera, started = (0.0, 0.0), False, time.perf_counter()
        if not still:
            self.last_thumb = small
            if self.tracker is not None and self.tracker.tracks and self.last_gray is not None:
                shift, camera = self._pan(gray)
            self.last_gray = gray
            started = time.perf_counter()
            if self.namer is not None:  # 先多框一些（names 时连把握低的也要），再让 SigLIP 起名、剔除
                proposals = detect_tiled(self.detector, img, self.tiles, self._look_score(), self.classes, people)
                self.raw = self.namer.name(img, proposals, self.min_score, self.name_score)
            else:
                self.raw = detect_tiled(self.detector, img, self.tiles, self.min_score, self.classes, people)
            self.base = self.raw = [o for o in self.raw if not whole_window(o, width, height)]
            self.scenery = self._look_background(img, self.raw)
        if self.second is not None:  # 画面没变也要过一遍：看图模型可能刚回答
            self.base = self.second.filter(img, self.raw, crop)
        zoomed = self._zoom(img, gray, origin, people) if self.zoom is not None else []
        if still and not zoomed and (self.last is None or len(self.last[0]) == len(self.base[:MAX_OBJECTS]) + len(self.scenery)):
            # 画面没变，也没有放大后才认出的东西：不跑模型，结果和上次一样。新结果还在确认中时，这也算一次确认
            if self.last is not None and (self.flips or self.held or self.held_set or (self.tracker is not None and self.tracker.pending())):
                self._decide(*self.last, app, screen, origin, (width, height))
            return
        objects = self.base[:MAX_OBJECTS] + zoomed + self.scenery
        ms = int((time.perf_counter() - started) * 1000)
        self.runs += 1
        self.total_ms += ms
        looks = [look_of(img, o["bbox"]) for o in objects if not o.get("background")] if self.tracker is not None and self.tracker.fast else None
        self.last = (objects, ms, looks)
        self._decide(objects, ms, looks, app, screen, origin, (width, height), shift, camera)

    def _zoom(self, img: np.ndarray, gray: np.ndarray, origin: tuple[int, int], people: bool) -> list[dict]:
        """放大后才认出的东西（见 Zoomer），和整张/分块看到的一样经过起名和复查。"""
        extra = {"people": True} if people else {}
        found = self.zoom.look(lambda part: self.detector.detect(part, self.min_score, self.classes, **extra),
                               img, gray, self.base, self._text_places(origin), self.ctx.now())
        if self.namer is not None and found:
            found = self.namer.name(img, found, self.min_score, self.name_score)
        return self.second.filter(img, found, crop) if self.second is not None and found else found

    def look_at(self, img: np.ndarray, masks: bool = False, background: bool = True) -> tuple[list[dict], str]:
        """MCP 的 look_at 用：单独认一次这张裁图，不影响平时的跟踪和事件。返回 (找到的东西, 没去认的原因)，bbox 是裁图里的像素。"""
        with self._lock:
            app = self.app.lower()
        detector, namer = self.detector, self.namer
        if detector is None:
            return [], "the detector is still loading or failed to load"
        if self.apps and app not in self.apps:
            return [], "builtin:objects is set to look only at other apps"
        people = app in self.people_apps
        tiles = self.tiles if max(img.shape[:2]) > LOOK_TILES else 1
        found = detect_tiled(detector, img, tiles, self._look_score() if namer is not None else self.min_score, self.classes, people)
        if namer is not None:
            found = namer.name(img, found, self.min_score, self.name_score)
        return found[:MAX_OBJECTS] + (self._look_background(img, found, masks) if background else []), ""

    def _pan(self, gray: np.ndarray) -> tuple[tuple[float, float], bool]:
        """(画面整体平移了多少, 是不是镜头在动但不是简单的平移)。看得勤时，镜头慢慢转，每次只差一两个像素、看不出来，所以和一张旧一点的比，攒够了再扣。"""
        if self.pan_from is None:
            self.pan_from, self.pan_age = self.last_gray, 0
        shift = picture_shift(self.pan_from, gray)
        camera = shift == (0.0, 0.0) and camera_moving(self.pan_from, gray)
        self.pan_age += 1
        if shift != (0.0, 0.0) or camera or self.pan_age >= PAN_LOOKS:
            self.pan_from, self.pan_age = gray, 0
        return shift, camera

    def _forget(self) -> None:
        self.levels, self.flips, self.last_thumb, self.last, self.last_names = {}, {}, None, None, None
        self.behind = {}
        self.last_gray = self.pan_from = None
        self.base = self.raw = self.scenery = []
        self.held, self.held_set, self.told_at = [], False, float("-inf")
        self.named_at, self.new_kind = {}, False
        if self.zoom is not None:
            self.zoom.reset()
        if self.tracker is not None:
            self.tracker.reset()
        if self.suspect is not None:
            self.suspect.watch.reset()
            self.suspect.waiting = None

    def _known_places(self, origin: tuple[int, int]) -> list[list[int]]:
        """不用当成「可疑」的地方：已经认出的东西（四周放宽一半，它可能挪了一点）、最近出过字的地方。"""
        out = []
        for o in self.last[0] if self.last else []:
            x, y, w, h = o["bbox"]
            out.append([x - w // 2, y - h // 2, 2 * w, 2 * h])
        return out + self._text_places(origin)

    def _text_places(self, origin: tuple[int, int]) -> list[list[int]]:
        out = []
        for e in self.ctx.recent("text", SUSPECT_TEXT_S):
            if e.get("bbox"):
                x, y, w, h = e["bbox"]
                out.append([x - origin[0] - h, y - origin[1] - h // 2, w + 2 * h, 2 * h])
        return out

    def _decide(self, objects: list[dict], ms: int, looks: list | None, app: str, screen: int | None, origin: tuple[int, int],
                size: tuple[int, int], shift: tuple[float, float] = (0.0, 0.0), camera: bool = False) -> None:
        things = [o for o in objects if not o.get("background")]  # 背景不编号、不跟踪：镜头一动，它们的框就跟着变
        changes = self.tracker.update(things, *size, shift, self.ctx.now(), self.people, camera, looks) if self.tracker is not None else []
        new_set = self._count(objects)
        self.held, self.held_set = net_changes(self.held + changes), self.held_set or new_set
        if not self.held and not self.held_set:
            return
        now = self.ctx.now()
        urgent = self.new_kind or any(c["change"] in ("left", "taken") for c in self.held)  # 新的一类东西、包的事不等
        if now - self.told_at < self.min_gap and not urgent:
            return
        changes, new_set, self.held, self.held_set = self.held, self.held_set, [], False
        self.new_kind = False
        if self.tracker is not None:  # 等的时候又跟丢了的，不说它出现
            here = {o["id"] for o in self.tracker.confirmed()}
            changes = [c for c in changes if c["change"] != "appear" or c["id"] in here]
        objects = self._settled(objects)
        seen = summary(objects)
        if not changes and seen == (self.last_names or ""):  # 变了又变回去了
            return
        self.told_at = now
        self.named_at.update(dict.fromkeys({*self.levels, *(o["name"] for o in objects)}, now))
        previous, self.last_names = self.last_names, seen
        what = tr("；", "; ").join(change_text(c) for c in changes)
        if not new_set and what:  # 还是这些东西，只是动了
            text = what
        else:
            text = tr("看到：{s}", "Objects: {s}", s=seen) if seen else tr("看不到认识的东西了", "No known objects in view")
            if what and previous:  # 第一次看到时，每个都是「出现」，不用再说一遍
                text += " | " + what
        ids = {} if self.tracker is None else {tuple(o["bbox"]): o["id"] for o in self.tracker.confirmed() if o["followed"]}
        out = []
        for o in objects:  # 换成虚拟桌面坐标（和 text / icon 事件一样）
            number = ids.get(tuple(o["bbox"]))
            out.append({**o, "bbox": _move(o["bbox"], origin), **({"id": number} if number else {})})
        fields = {"objects": out, "names": seen, "previous": previous or None, "app": app,
                  "model": MODELS[self.model][1], "latency_ms": ms, "text": text}
        if changes:
            fields["changes"] = [{**c, "bbox": _move(c["bbox"], origin)} for c in changes]
        if screen:
            fields["screen"] = screen
        self.ctx.emit("object", **fields)

    def _count(self, objects: list[dict]) -> bool:
        """更新「看到了什么」（levels）。每个名字各自确认，一样东西闪来闪去不耽误别的。有值得说的变化时返回 True。

        3 个以上只算「很多」：车流里车的数目每次都在变（11、8、9……），按确切数目比就永远确认不了。"""
        now: dict[str, int] = {}
        for o in objects:
            if o.get("background"):
                self.behind[o["name"]] = o
            else:
                self.behind.pop(o["name"], None)
            now[o["name"]] = min(now.get(o["name"], 0) + 1, CROWD)
        news = False
        for name in {*now, *self.levels, *self.flips}:
            old, new = self.levels.get(name, 0), now.get(name, 0)
            if new == old:
                self.flips.pop(name, None)
                continue
            self.flips[name] = self.flips.get(name, 0) + 1
            if self.flips[name] < (self.confirm if new > old else self.gone):
                continue
            del self.flips[name]
            if new:
                self.levels[name] = new
            else:
                self.levels.pop(name)
            if not (name in CARRIED and (now.get("person") or self.levels.get("person"))):  # 路人的包多了少了不用说
                news = True
                if not old and self.ctx.now() - self.named_at.get(name, float("-inf")) >= self.min_gap:
                    self.new_kind = True
        return news

    def _settled(self, objects: list[dict]) -> list[dict]:
        """要报出去的东西：数目算数了的照这一次看到的；还在闪的用跟踪确认过的。"""
        tracked = self.tracker.confirmed() if self.tracker is not None else []
        out = []
        for name in {*(o["name"] for o in objects), *self.levels}:
            here = [o for o in objects if o["name"] == name]
            if name in self.flips or name not in self.levels:
                here = [{k: v for k, v in o.items() if k not in ("id", "followed")} for o in tracked if o["name"] == name]
                if not here and name in self.behind and name in self.levels:  # 背景不跟踪：漏看一次，照上次看到的说
                    here = [self.behind[name]]
            out += here
        return sorted(out, key=lambda o: (bool(o.get("background")), -o["score"], o["name"]))  # 背景排在后面


def _move(bbox: list[int], origin: tuple[int, int]) -> list[int]:
    return [bbox[0] + origin[0], bbox[1] + origin[1], bbox[2], bbox[3]]


def download_size(argv: list[str]) -> int:
    """python -m glance download-size objects second_look：开这些功能要先下载多少。最后一行是 JSON，图形界面用它（界面自己不碰显卡）。"""
    from . import second_look, selection

    config = selection.read_config()
    options = next((p.get("options") or {} for p in config.get("plugins") or [] if isinstance(p, dict) and p.get("name") == "builtin:objects"), {})
    out = {"mb": 0, "small": False, "free_mb": shutil.disk_usage(".").free // 10**6}
    if "objects" in argv:
        plugin = ObjectsPlugin({k: v for k, v in options.items() if k not in ("second_look", "suspect")}, start_thread=False, full=config.get("power") == "full")
        out["mb"], out["small"] = sum(plugin.missing().values()), plugin.model == "nano"
    if "second_look" in argv:
        out["mb"] += second_look.download_mb(options)
    print(json.dumps(out))
    return 0


def object_test(argv: list[str]) -> int:
    """python -m glance object-test 图片.png ... [--model nano] [--tiles 2] [--min-score 0.5] [--recheck] [--config 文件]：
    用物体检测模型看截图。配置里有 builtin:objects 时用它的 options（names 等），命令行参数优先。"""
    import argparse

    from . import selection

    parser = argparse.ArgumentParser(prog="glance object-test",
                                     description=tr("用 builtin:objects 的模型看截图，打印找到的东西", "Run builtin:objects' detector on screenshots"))
    parser.add_argument("images", nargs="+")
    parser.add_argument("--model", default=None, choices=MODELS)
    parser.add_argument("--min-score", type=float, default=None)
    parser.add_argument("--model-dir", default=None)
    parser.add_argument("--tiles", type=int, default=None, help=tr("切成几×几块再看（1 = 只看整张）", "Also look at N×N tiles (1 = whole picture only)"))
    parser.add_argument("--people", action="store_true", help=tr("也看人（和 people_apps 一样）", "Also detect people (like people_apps)"))
    parser.add_argument("--recheck", action="store_true", help=tr("用 SigLIP 再看一眼每个框，剔除其实是界面的框", "Re-check each box with SigLIP and drop boxes that are really UI"))
    parser.add_argument("--background", action="store_true", help=tr("也认背景：树、天空、房子……", "Also recognize backgrounds: trees, sky, buildings..."))
    parser.add_argument("--no-names", action="store_true", help=tr("不用配置里的 names", "Ignore names from the config"))
    parser.add_argument("--config", default=None, help=tr("配置文件（默认 glance-config.json）", "config file (default glance-config.json)"))
    args = parser.parse_args(argv)
    config = selection.read_config(Path(args.config)) if args.config else selection.read_config()
    entry = next((p for p in config.get("plugins") or [] if isinstance(p, dict) and p.get("name") == "builtin:objects"), None)
    options = dict((entry or {}).get("options") or {})
    for key, value in (("model", args.model), ("min_score", args.min_score), ("model_dir", args.model_dir), ("tiles", args.tiles)):
        if value is not None:
            options[key] = value
    if args.recheck:
        options["recheck"] = True
    if args.no_names:
        options.pop("names", None)
    if args.background:
        options["background"] = True
    if args.people:
        options["people_apps"] = ["object-test"]
    try:
        plugin = ObjectsPlugin(options, start_thread=False)
    except ValueError as e:
        print(e)
        return 1
    if any(not (plugin.model_dir / n).is_file() for n in MODEL_FILES):
        download(plugin.model_dir, MODEL_URL.format(repo=MODELS[plugin.model][0]), log=print, files=MODEL_FILES)
    detector = plugin.factory()
    namer = None
    if plugin.names or plugin.recheck:
        if any(not (plugin.siglip_dir / n).is_file() for n in SIGLIP_FILES):
            download(plugin.siglip_dir, log=print)
        namer = plugin._make_namer(detector)
    if plugin.want_background or (plugin.want_background is None and detector.device != "CPU"):
        download(plugin.background_dir, background.MODEL_URL, log=print, files=background.MODEL_FILES)
        download(plugin.siglip_dir, log=print)
        plugin.background = background.Background(plugin.background_dir, plugin.siglip_dir, plugin.device, plugin.threads)
        plugin.pictures = plugin._make_pictures(namer)
    print(tr("设备：{d}", "Device: {d}", d=detector.device) + (tr("，SigLIP 起名/复查：开", ", SigLIP naming/recheck: on") if namer else ""))
    for path in args.images:
        img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)  # 支持中文路径
        if img is None:
            print(tr("{p}：读不了这张图", "{p}: can't read this image", p=path))
            continue
        detector.detect(img)  # 第一次跑会慢一些，不算
        started = time.perf_counter()
        if namer is not None:
            proposals = detect_tiled(detector, img, plugin.tiles, plugin._look_score(), plugin.classes, args.people)
            objects = namer.name(img, proposals, plugin.min_score, plugin.name_score)
            dropped = [o for o in proposals if o["score"] >= plugin.min_score and
                       not any(k["bbox"] == o["bbox"] for k in objects)]
        else:
            objects, dropped = detect_tiled(detector, img, plugin.tiles, plugin.min_score, plugin.classes, args.people), []
        objects = objects + plugin._look_background(img, objects)
        ms = (time.perf_counter() - started) * 1000
        print(f"{path}  ({ms:.0f} ms)  {summary(objects) or '-'}")
        for o in objects:
            x, y, w, h = o["bbox"]
            how = (f"  <- {o['detector_name']}" + (f", SigLIP {o['name_score'] * 100:.0f}%" if "name_score" in o else
                                                   tr("（框太小，没让 SigLIP 看）", " (box too small, SigLIP skipped)")) if o.get("named_by") else
                   (f"  (SigLIP {o['name_score'] * 100:.0f}%)" if "name_score" in o else ""))
            print(f"  {o['score'] * 100:5.1f}%  {o['name']}  ({x},{y}) {w}x{h}{how}")
        for o in dropped:
            x, y, w, h = o["bbox"]
            print(tr("  丢掉  {n} {p:.0f}%  ({x},{y}) {w}x{h}：SigLIP 认为是界面，或改名后和小框重复", "  dropped  {n} {p:.0f}%  ({x},{y}) {w}x{h}: SigLIP says UI, or a duplicate after renaming",
                     n=o["name"], p=o["score"] * 100, x=x, y=y, w=w, h=h))
    return 0


if __name__ == "__main__":
    sys.exit(object_test(sys.argv[1:]))
