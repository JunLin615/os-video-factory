"""Task routing with bounded retries and same-tier fallback; prompts are never logged."""

import os
import time

import httpx

from core.config import Provider, Routing, load_settings
from core.storage import load_environment, project_root


def _request(
    client: httpx.Client, provider: Provider, key: str, prompt: str, timeout: float
) -> str:
    prefix = provider.key_env.removesuffix("_API_KEY")
    base = (os.getenv(prefix + "_BASE_URL") or str(provider.base_url)).rstrip("/")
    model = os.getenv(prefix + "_MODEL") or provider.model
    if not model.lower().startswith(provider.model.split("-")[0].lower()):
        raise ValueError("模型覆盖值和服务池不匹配")
    if provider.api == "gemini":
        response = client.post(
            f"{base}/models/{model}:generateContent",
            headers={"x-goog-api-key": key},
            timeout=timeout,
            json={"contents": [{"role": "user", "parts": [{"text": prompt}]}]},
        )
        response.raise_for_status()
        candidate = response.json()["candidates"][0]
        if candidate.get("finishReason", "STOP") != "STOP":
            raise ValueError("incomplete generation")
        text = "".join(
            part.get("text", "")
            for part in candidate["content"]["parts"]
            if not part.get("thought")
        )
    else:
        response = client.post(
            f"{base}/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            timeout=timeout,
            json={"model": model, "messages": [{"role": "user", "content": prompt}]},
        )
        response.raise_for_status()
        choice = response.json()["choices"][0]
        if choice.get("finish_reason", "stop") != "stop":
            raise ValueError("incomplete generation")
        text = choice["message"]["content"]
    if not isinstance(text, str) or not text.strip():
        raise ValueError("empty generation")
    return text.strip()


class Router:
    def __init__(
        self, config: Routing | None = None, *, transport: httpx.BaseTransport | None = None
    ):
        if config is None:
            root = project_root()
            load_environment(root)
            config = load_settings(root).models
        self.config = config
        self.transport = transport

    def complete(self, task: str, prompt: str) -> str:
        if task not in self.config.routes or not prompt.strip():
            raise ValueError("未知任务或空输入")
        failures = []
        with httpx.Client(transport=self.transport) as client:
            for alias in self.config.routes[task]:
                name = self.config.aliases.get(alias, alias)
                provider = self.config.providers[name]
                key = os.getenv(provider.key_env, "").strip()
                if not key:
                    failures.append(f"{name}: missing {provider.key_env}")
                    continue
                for attempt in range(self.config.retries + 1):
                    try:
                        return _request(client, provider, key, prompt, self.config.timeout_s)
                    except httpx.HTTPStatusError as exc:
                        code = exc.response.status_code
                        failures.append(f"{name}: HTTP {code}")
                        if code not in (408, 429) and code < 500:
                            break
                    except (
                        httpx.TransportError,
                        ValueError,
                        KeyError,
                        TypeError,
                        IndexError,
                        AttributeError,
                    ) as exc:
                        failures.append(f"{name}: {type(exc).__name__}")
                    if attempt < self.config.retries:
                        time.sleep(min(15, self.config.backoff_s * (2**attempt)))
        raise RuntimeError("路由失败 " + ", ".join(failures))
