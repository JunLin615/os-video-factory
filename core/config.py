"""Typed configuration loaded from the checkout, independent of installed credentials."""

import re
from math import isclose
from pathlib import Path
from typing import Annotated, Literal, Self, get_args

import yaml
from pydantic import (
    ConfigDict,
    Field,
    HttpUrl,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    model_validator,
)

from core.models import Category, Contract, Id, Platform, Ratio, Text
from core.storage import project_root

PLATFORMS = set(get_args(Platform))
PERSONAS = {"c0", "c1", "c2", "c3_a", "c3_b", "c4", "c5_a", "c5_b"}
PRIMARY = {"script", "animation_code", "final_review", "visual_review"}
BULK = {
    "fact_pack",
    "dedup",
    "topic_check",
    "platform_copy",
    "pronunciation",
    "subtitles",
    "metrics",
}
TIERS = {"gemini": 1, "gpt-6.3-astra": 1, "deepseek": 2, "minimax_m": 2}
DEFAULT_VC_MODEL = "qwen-audio-3.1-tts-plus"


class Provider(Contract):
    tier: Literal[1, 2]
    api: Literal["openai", "gemini"]
    model: Text
    base_url: HttpUrl
    key_env: Annotated[str, Field(pattern=r"^[A-Z][A-Z0-9_]*_API_KEY$")]


class Routing(Contract):
    providers: dict[str, Provider]
    aliases: dict[str, str]
    routes: dict[str, list[str]]
    retries: int = Field(ge=0, le=5)
    timeout_s: PositiveFloat
    backoff_s: float = Field(ge=0, le=30)

    @model_validator(mode="after")
    def pools(self) -> Self:
        if {k: v.tier for k, v in self.providers.items()} != TIERS or self.aliases != {
            "dsf": "deepseek"
        }:
            raise ValueError("模型池或别名错误")
        for name, provider in self.providers.items():
            if (provider.api == "gemini") != (name == "gemini"):
                raise ValueError(f"{name} API 类型错误")
            if (
                not provider.model.lower().startswith(name.split("_")[0])
                or provider.base_url.username
                or provider.base_url.password
                or provider.base_url.query
            ):
                raise ValueError(f"{name} 模型或地址不符合分池约束")
        if set(self.routes) != PRIMARY | BULK:
            raise ValueError("任务路由缺失或未知")
        for task, route in self.routes.items():
            expected = {p for p, tier in TIERS.items() if tier == (1 if task in PRIMARY else 2)}
            if len(route) != 2 or {self.aliases.get(p, p) for p in route} != expected:
                raise ValueError(f"{task} 路由缺失或跨池")
        return self


class Margin(Contract):
    top: Ratio
    right: Ratio
    bottom: Ratio
    left: Ratio


class Variations(Contract):
    scale: tuple[PositiveFloat, PositiveFloat]
    brightness: tuple[float, float]
    audio_gain_db: tuple[float, float]


class RenderOptions(Contract):
    browser_gpu: Literal["auto", "on", "off"] = "auto"
    encoder_gpu: Literal["auto", "on", "off"] = "auto"
    workers: PositiveInt = 4
    fps: Literal[24, 25, 30, 50, 60] | None = None

    @property
    def browser_flag(self) -> str:
        return "--no-browser-gpu" if self.browser_gpu == "off" else "--browser-gpu"


class PublishLimits(Contract):
    """Upload fields. Editorial advice never changes the accepted length range."""

    model_config = ConfigDict(strict=True, frozen=True)
    title_required: bool = False
    title_max: PositiveInt | None = None
    short_title_required: bool = False
    short_title_min: PositiveInt | None = None
    short_title_max: PositiveInt | None = None
    category_required: bool = False
    chapters_allowed: bool = False
    description_max: PositiveInt = 1000
    tags_min: PositiveInt = 3
    tags_max: PositiveInt = 5
    tag_max: PositiveInt = 20
    cover_aspect: Literal["9:16", "16:9"]
    cover_crop: Literal["3:4", "6:7"] | None = None
    style: Text | None = None

    @model_validator(mode="after")
    def ranges(self) -> Self:
        if self.title_required and self.title_max is None:
            raise ValueError("必填标题缺少字数上限")
        low, high = self.short_title_min, self.short_title_max
        if self.short_title_required and low is None:
            raise ValueError("必填短标题缺少字数限制")
        if (low is None) != (high is None):
            raise ValueError("短标题须同时指定字数上下限")
        if (low or 0) > (high or 0) or self.tags_min > self.tags_max:
            raise ValueError("短标题或标签范围上下界反转")
        return self


# Standalone contracts must also work outside a checkout and with older profiles.
PUBLISH_DEFAULTS: dict[Platform, PublishLimits] = {
    "douyin": PublishLimits(title_max=30, cover_aspect="9:16", cover_crop="3:4"),
    "bilibili": PublishLimits(
        title_required=True,
        title_max=80,
        category_required=True,
        chapters_allowed=True,
        description_max=2000,
        tags_max=10,
        cover_aspect="16:9",
    ),
    "weixin_channels": PublishLimits(
        short_title_required=True,
        short_title_min=6,
        short_title_max=16,
        cover_aspect="9:16",
        cover_crop="6:7",
    ),
}


class PlatformProfile(Contract):
    aspect: Literal["9:16", "16:9"]
    width: PositiveInt
    height: PositiveInt
    fps: Literal[24, 25, 30, 50, 60]
    safe_margin: Margin
    duration_s: tuple[PositiveInt, PositiveInt]
    special_duration_s: tuple[PositiveInt, PositiveInt]
    lufs: float = Field(ge=-16, le=-14)
    variations: Variations
    direction: Text
    rate_pct: int = Field(ge=-30, le=30)
    publishing: PublishLimits | None = None

    @model_validator(mode="after")
    def ranges(self) -> Self:
        m = self.safe_margin
        if m.left + m.right >= 1 or m.top + m.bottom >= 1:
            raise ValueError("安全区为空")
        for low, high in [
            self.duration_s,
            self.special_duration_s,
            *self.variations.model_dump().values(),
        ]:
            if low > high:
                raise ValueError("范围上下界反转")
        return self


class Voice(Contract):
    provider: Literal["edge", "index", "cosyvoice", "openai", "dashscope_vc"]
    voice: Text
    model: Text = DEFAULT_VC_MODEL
    language: Text = "Chinese"
    rate_pct: int = Field(default=0, ge=-50, le=100)
    pitch_hz: int = Field(default=0, ge=-50, le=50)

    @model_validator(mode="after")
    def provider_rate(self) -> Self:
        if self.provider != "dashscope_vc" and not -15 <= self.rate_pct <= 30:
            raise ValueError("此语音提供方的 rate_pct 范围为 -15 到 30")
        return self


class Quota(Contract):
    per: PositiveInt
    mentions: NonNegativeInt


class Persona(Contract):
    persona_id: Id
    category: Category
    role: Text
    personality: Text
    narrative: Text
    speech_samples: list[Text] = Field(default_factory=list, max_length=5)
    banned: list[Text] = Field(min_length=1)
    css: dict[Text, Text]
    platform_css: dict[Platform, dict[Text, Text]] = Field(default_factory=dict)
    platform_theme: dict[Platform, Literal["dark", "light"]] = Field(default_factory=dict)
    tts: Voice
    bgm: Text
    os_quota: Quota
    reservoir: dict[Platform, NonNegativeInt]

    @model_validator(mode="after")
    def complete(self) -> Self:
        if len(self.speech_samples) == 1:
            raise ValueError("口语样本请提供 2 至 5 段，或留空")
        if (
            self.persona_id.split("_")[0] != self.category
            or self.os_quota.mentions > self.os_quota.per
        ):
            raise ValueError("人设分类或露出配额错误")
        tokens = {
            "--accent",
            "--foreground",
            "--background",
            "--font-family",
            "--card-style",
            "--subtitle-style",
        }
        if set(self.reservoir) != PLATFORMS or not tokens <= self.css.keys():
            raise ValueError("缺少水位或 CSS 变量")
        for key in ("--accent", "--foreground", "--background"):
            if any(not re.fullmatch("#[0-9a-fA-F]{6}", css.get(key, self.css[key]))
                   for css in (self.css, *self.platform_css.values())):
                raise ValueError(f"非法颜色 {key}")
        return self


class Structure(Contract):
    min_sentences: int = Field(ge=3)
    repeated_ratio: Ratio = Field(gt=0)
    prefix_chars: PositiveInt
    short_question_chars: PositiveInt = 8
    consecutive_questions: int = Field(default=3, ge=2)


class Dedup(Contract):
    days: PositiveInt
    ngram: PositiveInt
    jaccard: Ratio = Field(gt=0)
    cosine: Ratio = Field(gt=0)


class GateRules(Contract):
    phrases: list[Text] = Field(min_length=1)
    regex: list[Text] = Field(min_length=1)
    structure: Structure
    dedup: Dedup

    @model_validator(mode="after")
    def patterns(self) -> Self:
        for pattern in self.regex:
            try:
                re.compile(pattern)
            except re.error as exc:
                raise ValueError(f"非法正则 {pattern}") from exc
        return self


class Pronunciation(Contract):
    pinyin: Annotated[str, Field(pattern=r"^[a-zvü]+[1-5]( [a-zvü]+[1-5])*$")]
    spoken: Text | None = None


class Weights(Contract):
    completion: Ratio
    retention: Ratio
    interaction: Ratio
    follower: Ratio


class Scoring(Contract):
    min_views: PositiveInt
    viral_views: PositiveInt
    viral_quality: Ratio
    top_count: PositiveInt
    weights: Weights
    interaction_target: Ratio = Field(gt=0)
    follower_target: Ratio = Field(gt=0)

    @model_validator(mode="after")
    def thresholds(self) -> Self:
        if self.min_views > self.viral_views or not isclose(
            sum(self.weights.model_dump().values()), 1
        ):
            raise ValueError("投流门槛或权重错误")
        return self


class Settings(Contract):
    models: Routing
    platforms: dict[Platform, PlatformProfile]
    personas: dict[Id, Persona]
    rules: GateRules
    pronunciation: dict[Text, Pronunciation] = Field(min_length=1)
    scoring: Scoring

    @model_validator(mode="after")
    def matrix(self) -> Self:
        if set(self.platforms) != PLATFORMS or not PERSONAS <= self.personas.keys():
            raise ValueError("平台或人设缺失")
        for name, profile in self.platforms.items():
            expected = ("16:9", 1920, 1080) if name == "bilibili" else ("9:16", 1080, 1920)
            if (profile.aspect, profile.width, profile.height) != expected:
                raise ValueError(f"{name} 画幅或分辨率错误")
            limits = profile.publishing
            if limits and limits.model_copy(update={"style": None}) != PUBLISH_DEFAULTS[name]:
                raise ValueError(f"{name} 发布字段、字数或封面比例与平台硬限制不一致")
        m = self.platforms["douyin"].safe_margin
        if m.bottom < 0.20 or m.right < 0.15:
            raise ValueError("抖音 UI 安全区不足")
        if any(name != p.persona_id for name, p in self.personas.items()):
            raise ValueError("人设文件名应匹配 persona_id")
        for token in ("--accent", "--subtitle-style"):
            if len({p.css[token] for p in self.personas.values()}) != len(self.personas):
                raise ValueError(f"人设皮肤重复 {token}")
        if len({p.tts.voice for p in self.personas.values()}) != len(self.personas):
            raise ValueError("人设音色重复")
        return self


class UniqueLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        data = super().construct_mapping(node, deep)
        if len(data) != len(node.value):
            raise ValueError(f"YAML 键重复 {node.start_mark}")
        return data


def read_yaml(path: Path):
    try:
        return yaml.load(path.read_text(encoding="utf-8-sig"), Loader=UniqueLoader)
    except yaml.YAMLError as exc:
        raise ValueError(f"{path}: {exc}") from exc


def load_settings(root: Path | None = None) -> Settings:
    directory = (root or project_root()) / "config"
    return Settings(
        models=read_yaml(directory / "models.yaml"),
        platforms=read_yaml(directory / "platforms.yaml"),
        personas={p.stem: read_yaml(p) for p in sorted((directory / "personas").glob("*.yaml"))},
        rules=read_yaml(directory / "banned_phrases.yaml"),
        pronunciation=read_yaml(directory / "optics_pronunciation.yaml"),
        scoring=read_yaml(directory / "scoring.yaml"),
    )
