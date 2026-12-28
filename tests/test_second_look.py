"""再看一眼（second_look）的测试：假的模型、假的显存、假的时钟，不联网。

运行：python -m tests.test_second_look
"""

import logging

import numpy as np
import pytest

from glance import providers
from glance.objects import ObjectsPlugin, crop
from glance.second_look import AGAIN, CHECK, IDLE, KEEP, REST, WAIT, SecondLook
from tests.test_objects import FakeCtx, FakeDetector, obj

LOG = logging.getLogger("glance.test")
IMG = np.zeros((200, 300, 3), np.uint8)


class World:
    """Ollama、显存、时钟都是假的。wrong：模型说不对的名字。"""

    def __init__(self, free=8000, wrong=("lamp",)):
        self.free, self.wrong, self.now, self.calls, self.error = free, wrong, 100.0, [], None

    def post(self, url, body, headers, timeout):
        if url.endswith("/api/pull"):
            self.calls.append("pull")
            self.error = None
            return {}
        if self.error:
            raise providers.ProviderError(self.error)
        if body.get("keep_alive") == 0:
            self.calls.append("unload")
        elif not body["messages"]:
            self.calls.append("load")
        else:
            assert body["options"]["temperature"] == 0 and body["think"] is False and body["messages"][0]["images"]
            name = body["messages"][0]["content"].split("Is the main thing in it a ")[1].split("?")[0]
            self.calls.append(name)
            return {"message": {"content": "No." if name in self.wrong else "Yes"}}
        return {}

    def look(self, **options):
        return SecondLook(options or True, self.post, lambda: self.free, lambda: self.now)


def names(look, *objects):
    return [o["name"] for o in look.filter(IMG, list(objects), crop)]


def test_wrong_name_is_dropped_and_asked_only_once():
    w = World()
    look = w.look()
    car, lamp = obj("car"), obj("lamp", bbox=(150, 20, 50, 60))
    assert names(look, car, lamp) == ["car", "lamp"]  # 模型还没加载：和平时一样
    while look.step(LOG):
        pass
    assert names(look, car, lamp) == ["car"] and look.dropped == 1
    w.now += 3
    assert names(look, car, lamp) == ["car"] and not look.step(LOG)
    assert w.calls == ["load", "car", "lamp"]
    w.now += AGAIN  # 太久没看到：忘了，从头来
    names(look, lamp)
    assert look.step(LOG) and w.calls[-1] == "lamp"


def test_new_things_wait_a_little_for_the_answer():
    w = World(wrong=())
    look = w.look()
    names(look, obj("cup"))
    look.step(LOG)
    car = obj("car", bbox=(100, 100, 50, 50))
    assert names(look, car) == []
    w.now += WAIT
    assert names(look, car) == ["car"]  # 等不到回答：照报
    while look.step(LOG):
        pass
    assert names(look, obj("car", bbox=(10, 100, 50, 50))) == ["car"]  # 刚确认过有车，挪了位置也不用从头等


def test_people_are_never_asked():
    w = World()
    look = w.look()
    assert names(look, obj("person")) == ["person"] and not look.step(LOG) and w.calls == []


def test_memory_decides_when_to_load_and_unload():
    w = World(free=3000)
    look = w.look()
    dog = obj("dog")
    assert names(look, dog) == ["dog"]
    assert not look.step(LOG) and w.calls == ["unload"]  # 显存不够：先清掉上次可能留下的模型，只清一次
    w.calls.clear()
    w.now += CHECK
    names(look, dog)
    assert not look.step(LOG) and w.calls == []  # 还是不够：不加载，照平时报
    w.free = 8000
    assert not look.step(LOG) and w.calls == []  # 歇一会儿再看
    w.now += REST
    names(look, dog)
    assert look.step(LOG) and w.calls == ["load", "dog"]
    w.free = 500  # 开了大型游戏
    w.now += 3
    assert not look.step(LOG) and w.calls[-1] == "unload" and not look.loaded
    w.free, w.now = 8000, w.now + REST
    names(look, obj("cat"))
    assert look.step(LOG) and w.calls[-2:] == ["load", "cat"]
    w.now += IDLE
    assert not look.step(LOG) and w.calls[-1] == "unload"  # 一会儿没东西要问


def test_own_leftover_model_does_not_block_it():
    """上次被强行关掉，模型还占着显存：清掉以后几秒内就能加载。"""
    w = World(free=3000)
    look = w.look()
    names(look, obj("dog"))
    assert not look.step(LOG) and w.calls == ["unload"]
    w.free, w.now = 6000, w.now + CHECK
    names(look, obj("dog"))
    assert look.step(LOG) and w.calls == ["unload", "load", "dog"]


def test_unknown_memory_or_no_ollama_changes_nothing():
    w = World(free=None)
    look = w.look()
    assert names(look, obj("lamp")) == ["lamp"] and not look.step(LOG) and w.calls == []
    w.free, w.error, w.now = 8000, "not running", w.now + REST
    assert names(look, obj("lamp")) == ["lamp"] and not look.step(LOG)
    w.now += KEEP - 1
    assert names(look, obj("lamp")) == ["lamp"] and not look.loaded


def test_missing_model_is_downloaded_once():
    w = World()
    w.error = 'HTTP 404: model "qwen" not found'
    look = w.look()
    names(look, obj("car"))
    assert look.step(LOG) and w.calls == ["pull", "load", "car"]
    w.error = "model not found"
    off = w.look(download=False)
    names(off, obj("car"))
    assert not off.step(LOG) and w.calls == ["pull", "load", "car"]


def test_only_models_on_this_pc():
    with pytest.raises(ValueError):
        SecondLook({"base_url": "https://example.com"})


def test_plugin_drops_it_even_when_the_picture_stays_still():
    w = World()
    ctx = FakeCtx()
    plugin = ObjectsPlugin({"second_look": True, "model": "nano", "tiles": 1}, detector_factory=lambda: FakeDetector([[obj("car"), obj("lamp", bbox=(80, 20, 50, 50))]]),
                           start_thread=False)
    plugin.second = w.look()
    plugin.setup(ctx)
    plugin.detector = plugin.factory()
    plugin.step()
    while plugin.second.step(LOG):
        pass
    for _ in range(4):
        plugin.step()
    assert plugin.detector.calls == 1 and ctx.events[-1]["names"] == "car"
    assert ObjectsPlugin({"model": "nano"}, start_thread=False).second is None  # 默认关


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
