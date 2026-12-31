"""模型提供方：把「提示词 + 可选的一张图」发给模型，拿回一段文字。

三种接口，都直接用标准库 urllib 发 HTTP 请求，不装各家的 SDK：
- ollama：本机的 Ollama（默认 http://localhost:11434），/api/chat，图片放在 images 字段（base64）
- openai：OpenAI 兼容接口（/chat/completions）。OpenAI、OpenRouter、DeepSeek、通义千问兼容模式、
  LM Studio、vLLM 都是这种写法，改 base_url 就行。图片用 image_url（data URL）
- anthropic：Claude（/v1/messages）

API Key 只从环境变量读（配置里写环境变量的名字，如 "api_key_env": "GLANCE_API_KEY"），
不写进 glance-config.json。
"""

import base64
import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from urllib.parse import urlparse

from .i18n import tr

TIMEOUT = 30.0  # 云端模型每次调用最多等这么多秒
LOCAL_TIMEOUT = 120.0  # 本机模型：第一次要把模型读进显存（27b 约 45 秒），多等一会儿
MAX_TOKENS = 400  # 回答最多这么多 token（anthropic 必须填；其他接口也用它限制长度）
NUM_CTX = 8192  # Ollama 的上下文长度。不写时 Ollama 按显存定（24 GB 显卡是 32k），KV 缓存白占好几 GB 显存

DEFAULT_URLS = {
    "ollama": "http://localhost:11434",
    "openai": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com",
}
DEFAULT_KEY_ENV = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}
ANTHROPIC_VERSION = "2023-06-01"


@dataclass
class Reply:
    text: str
    input_tokens: int = 0  # 接口告诉我们的 token 数；不告诉就是 0
    output_tokens: int = 0


class ProviderError(Exception):
    """调用失败（连不上、超时、接口报错）。message 是给人看的中文说明。"""


def is_local(base_url: str) -> bool:
    """这个地址是不是本机（不会把数据发出这台电脑）。"""
    host = (urlparse(base_url).hostname or "").lower()
    return host in ("localhost", "127.0.0.1", "::1") or host.endswith(".localhost")


def host_of(base_url: str) -> str:
    return urlparse(base_url).hostname or base_url


# 本机地址不走代理：开了 Clash 等系统代理时，发给 localhost 的请求也可能被转到代理上而失败
_NO_PROXY = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _post(url: str, body: dict, headers: dict, timeout: float) -> dict:
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST",
                                 headers={"Content-Type": "application/json", **headers})
    opener = _NO_PROXY if is_local(url) else urllib.request.build_opener()
    try:
        with opener.open(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:300]
        raise ProviderError(tr("{h} 返回 HTTP {c}：{d}", "{h} returned HTTP {c}: {d}", h=host_of(url), c=e.code, d=detail)) from None
    except urllib.error.URLError as e:
        hint = ""
        if is_local(url) and ":11434" in url:
            hint = tr("。Ollama 可能没在运行：从开始菜单打开 Ollama 应用，或者运行 ollama serve",
                      ". Ollama may not be running: open the Ollama app from the Start menu, or run ollama serve")
        raise ProviderError(tr("连不上 {h}：{r}", "Can't connect to {h}: {r}", h=host_of(url), r=e.reason) + hint) from None
    except TimeoutError:
        raise ProviderError(tr("{h} 超过 {n:g} 秒没有回答", "{h} gave no answer within {n:g} seconds", h=host_of(url), n=timeout)) from None
    except json.JSONDecodeError:
        raise ProviderError(tr("{h} 返回的不是 JSON", "{h} did not return JSON", h=host_of(url))) from None


class Provider:
    """所有提供方的共同接口。post 可以换成假的（测试用，不联网）。"""

    name = ""

    def __init__(self, model: str, base_url: str | None = None, api_key_env: str | None = None,
                 max_tokens: int = MAX_TOKENS, post=_post):
        if not model:
            raise ValueError(tr("{p} 必须在配置里写 model（模型名）", "{p} needs a model (model name) in the config", p=self.name))
        self.model = model
        self.base_url = (base_url or DEFAULT_URLS[self.name]).rstrip("/")
        self.max_tokens = max_tokens
        self._post = post
        self.api_key = ""
        env = api_key_env or DEFAULT_KEY_ENV.get(self.name)
        if env:
            self.api_key = os.environ.get(env, "")
            if not self.api_key and not is_local(self.base_url):
                raise ValueError(tr("环境变量 {env} 里没有 API Key（{p} 需要它）", "No API key in environment variable {env} ({p} needs one)",
                                    env=env, p=self.name))

    @property
    def local(self) -> bool:
        return is_local(self.base_url)

    @property
    def default_timeout(self) -> float:
        return LOCAL_TIMEOUT if self.local else TIMEOUT

    def chat(self, prompt: str, images=None, timeout: float = TIMEOUT, system: str | None = None) -> Reply:
        """images：一张 jpg（bytes）、几张 jpg 的列表，或 None。

        system：每次都一样的说明（系统提示词）。放在最前面、每次一字不差，本机模型可以复用上次算好的部分。
        """
        raise NotImplementedError

    def warm_up(self, timeout: float = LOCAL_TIMEOUT) -> None:
        """提前把模型读进显存（只有本机模型需要）。默认什么都不做。"""

    def unload(self, timeout: float = 30) -> None:
        """把模型从显存里放掉（只有本机模型需要）。默认什么都不做。"""


def _images(images) -> list[bytes]:
    if images is None:
        return []
    if isinstance(images, (bytes, bytearray)):
        return [bytes(images)]
    return list(images)


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


class Ollama(Provider):
    name = "ollama"

    def __init__(self, *args, num_ctx: int = NUM_CTX, temperature: float | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.num_ctx = num_ctx  # 每次都发同一个值：值一变 Ollama 就要重新加载模型
        self.temperature = temperature  # 不写就用模型自己的
        self.think_off = True  # Qwen3.5 默认会先「思考」很久；发 think: false 关掉。不支持就不再发

    def chat(self, prompt, images=None, timeout=TIMEOUT, system=None):
        msg = {"role": "user", "content": prompt}
        if images := _images(images):
            msg["images"] = [_b64(i) for i in images]
        messages = ([{"role": "system", "content": system}] if system else []) + [msg]
        body = {"model": self.model, "messages": messages, "stream": False,
                "options": {"num_predict": self.max_tokens, "num_ctx": self.num_ctx}}
        if self.temperature is not None:
            body["options"]["temperature"] = self.temperature
        if self.think_off:
            try:
                data = self._post(f"{self.base_url}/api/chat", {**body, "think": False}, {}, timeout)
            except ProviderError as e:
                if "think" not in str(e).lower():
                    raise
                self.think_off = False  # 这个模型不支持 think 参数：去掉它重试，以后也不再发
                data = self._post(f"{self.base_url}/api/chat", body, {}, timeout)
        else:
            data = self._post(f"{self.base_url}/api/chat", body, {}, timeout)
        text = (data.get("message") or {}).get("content", "")
        return Reply(text.strip(), int(data.get("prompt_eval_count") or 0), int(data.get("eval_count") or 0))

    def warm_up(self, timeout=LOCAL_TIMEOUT):
        # 不带消息的请求只加载模型、不生成回答（Ollama 的官方用法）
        self._post(f"{self.base_url}/api/chat", {"model": self.model, "messages": [], "options": {"num_ctx": self.num_ctx}}, {}, timeout)

    def pull(self, timeout: float = 3600) -> None:
        """让 Ollama 下载这个模型，下完才返回。"""
        self._post(f"{self.base_url}/api/pull", {"model": self.model, "stream": False}, {}, timeout)

    def have(self, timeout: float = 3) -> list[str]:
        """已经下载好的模型。Ollama 没开时是空的。"""
        try:
            with _NO_PROXY.open(f"{self.base_url}/api/tags", timeout=timeout) as resp:
                return [str(m.get("name")) for m in json.loads(resp.read().decode("utf-8")).get("models") or []]
        except (OSError, ValueError, AttributeError):
            return []

    def unload(self, timeout=30):
        # keep_alive 为 0：马上从显存里卸载（Ollama 的官方用法）
        self._post(f"{self.base_url}/api/chat", {"model": self.model, "messages": [], "keep_alive": 0}, {}, timeout)


class OpenAICompatible(Provider):
    name = "openai"

    def chat(self, prompt, images=None, timeout=TIMEOUT, system=None):
        images = _images(images)
        if not images:
            content = prompt
        else:
            content = [{"type": "text", "text": prompt}]
            content += [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + _b64(i)}} for i in images]
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": content}]
        body = {"model": self.model, "messages": messages, "max_tokens": self.max_tokens}
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        data = self._post(f"{self.base_url}/chat/completions", body, headers, timeout)
        try:
            text = data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError):
            raise ProviderError(tr("{h} 的回答格式看不懂", "Can't understand the answer format from {h}", h=host_of(self.base_url))) from None
        usage = data.get("usage") or {}
        return Reply(text.strip(), int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0))


class Anthropic(Provider):
    name = "anthropic"

    def chat(self, prompt, images=None, timeout=TIMEOUT, system=None):
        content = [{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": _b64(i)}}
                   for i in _images(images)]
        content.append({"type": "text", "text": prompt})
        body = {"model": self.model, "max_tokens": self.max_tokens, "messages": [{"role": "user", "content": content}]}
        if system:
            body["system"] = system
        headers = {"x-api-key": self.api_key, "anthropic-version": ANTHROPIC_VERSION}
        data = self._post(f"{self.base_url}/v1/messages", body, headers, timeout)
        text = "".join(b.get("text", "") for b in data.get("content") or [] if b.get("type") == "text")
        usage = data.get("usage") or {}
        return Reply(text.strip(), int(usage.get("input_tokens") or 0), int(usage.get("output_tokens") or 0))


PROVIDERS = {p.name: p for p in (Ollama, OpenAICompatible, Anthropic)}


def make(options: dict, post=None) -> Provider:
    """按配置创建提供方。options 里有 provider、model，可选 base_url、api_key_env、max_tokens（ollama 还有 num_ctx）。"""
    name = options.get("provider", "ollama")
    if name not in PROVIDERS:
        raise ValueError(tr("provider 只能是 {all}，现在是 {name!r}", "provider must be one of {all}, not {name!r}",
                            all=", ".join(PROVIDERS), name=name))
    kwargs = {}
    if post is not None:
        kwargs["post"] = post
    if name == "ollama":
        num_ctx = options.get("num_ctx", NUM_CTX)
        if isinstance(num_ctx, bool) or not isinstance(num_ctx, int) or num_ctx < 512:
            raise ValueError(tr("num_ctx 必须是 512 或更大的整数，现在是 {v!r}", "num_ctx must be a whole number of 512 or more, not {v!r}", v=num_ctx))
        kwargs["num_ctx"] = num_ctx
    return PROVIDERS[name](options.get("model", ""), options.get("base_url"), options.get("api_key_env"),
                           int(options.get("max_tokens", MAX_TOKENS)), **kwargs)
