"""Wire contracts. Times are integer milliseconds, wall clocks must carry an offset."""

import json
import re
import unicodedata
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    NonNegativeInt,
    PositiveInt,
    StringConstraints,
    ValidationError,
    field_validator,
    model_validator,
)

Platform = Literal["douyin", "bilibili", "weixin_channels"]
Category = Literal["c0", "c1", "c2", "c3", "c4", "c5"]
Visual = Literal[
    "os_optics", "manim", "playwright", "hyperframes_motion", "local_broll", "local_video_gen"
]
Motion = Literal["optical_ray_diagram", "metric_chart", "spec_comparison", "media_showcase"]
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Ratio = Annotated[float, Field(ge=0, le=1)]


def portable_id(value: str) -> str:
    if re.fullmatch(r"con|prn|aux|nul|(?:com|lpt)[0-9]", value, re.IGNORECASE):
        raise ValueError("reserved filename")
    return value


Id = Annotated[
    str, StringConstraints(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}$"), AfterValidator(portable_id)
]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False)


class TopicItem(Contract):
    topic_id: Id
    category: Category
    title: Text
    pool_type: Literal["evergreen", "pulse"]
    claimed_by_persona: Id | None = None
    fact_pack_id: Id | None = None


class Source(Contract):
    source_id: Id
    title: Text
    url: HttpUrl
    locator: Text


class Parameter(Contract):
    name: Text
    value: float | Text = Field(union_mode="smart")
    unit: Text
    source_id: Id
    derivation: Text | None = None


class VisualLead(Contract):
    kind: Visual
    subject: Text
    source_id: Id


# Facts are short labels, numbers and bounds. Validate nested fields too, including source titles.
SPEECH = re.compile(
    r"[。！？!?；;“”「」\r\n]|[.](?:\s|$)|大家好|各位好|家人们|小伙伴|朋友们|"
    r"我[们来给]|咱们|你[们看猜想可知有敢会]|有没有想过|今天.{0,8}(?:讲|聊|看|带|说)|"
    r"欢迎|本期|这期|下期|接下来|先看|看这里|一起看看|别急|别眨眼|点赞|关注我|评论区|"
    r"没想到吧|想象一下|别划走|快来|有没有发现|带大家|带你|告诉你|一起来|[吗呢呀啦啊吧]$|"
    r"口播|旁白|解说词|文案|点击收藏|想知道|看完|让人惊叹|你会发现|大家注意|"
    r"\b(?:hello everyone|let['’]s|subscribe|voiceover|narration)\b",
    re.IGNORECASE,
)


def check_fact_fragment(value: object) -> None:
    if isinstance(value, dict):
        for child in value.values():
            check_fact_fragment(child)
    elif isinstance(value, list):
        for child in value:
            check_fact_fragment(child)
    elif isinstance(value, str):
        normal = unicodedata.normalize("NFKC", value)
        if len(normal) > 96 or SPEECH.search(normal) or normal.count(",") > 2:
            raise ValueError("FactPack 仅允许短事实片段，禁止口播、整句和段落")


class FactPack(Contract):
    fact_pack_id: Id
    topic_id: Id
    subject: Text
    parameters: list[Parameter] = Field(min_length=1)
    sources: list[Source] = Field(min_length=1)
    visual_leads: list[VisualLead] = Field(min_length=1)
    physical_bounds: list[Text] = Field(min_length=1)

    @model_validator(mode="after")
    def isolated_facts(self) -> Self:
        # HttpUrl objects (including their query strings) aren't text fields.
        check_fact_fragment(self.model_dump(mode="python"))
        ids = {s.source_id for s in self.sources}
        if len(ids) != len(self.sources) or any(
            x.source_id not in ids for x in [*self.parameters, *self.visual_leads]
        ):
            raise ValueError("重复或不存在的数据源引用")
        return self


class Metric(Contract):
    label: Text
    value: float | Text = Field(union_mode="smart")
    unit: str = ""
    full_scale: float | None = Field(default=None, gt=0)
    limit: float | None = None


class HudMetric(Contract):
    label: str = Field(min_length=1, max_length=10, pattern=r"^[^\r\n]+$")
    value: float = Field(strict=True, allow_inf_nan=False)
    unit: str = Field(default="", max_length=8, pattern=r"^[^\r\n]*$")


class OpticsShoot(Contract):
    """Only data accepted by the local camera. The factory owns execution and output."""

    model_config = ConfigDict(strict=True)
    kind: Literal["lens", "beam", "dmd", "glb_3d"]
    input: Text | None = None
    project: Text | None = None
    mode: Literal["auto", "wide", "tall", "square", "stage"] = "auto"
    background: str | None = Field(default=None, pattern=r"^#[0-9a-fA-F]{6}$")
    camera_motion: Literal["orbit", "push_in", "sweep"] = "orbit"
    hud_metrics: list[HudMetric] = Field(default_factory=list, max_length=2)
    theme: Literal["dark", "light"] = "light"
    start: float = Field(default=0, ge=0, lt=3600)
    take: float | None = Field(default=None, ge=0.1, le=120)
    section: int | None = Field(default=None, ge=0)
    sources: list[Id] = Field(default_factory=list)
    still_frame: float | None = Field(default=None, ge=0, lt=3600)

    @model_validator(mode="after")
    def compatible_options(self) -> Self:
        if self.kind == "glb_3d":
            if bool(self.project) == bool(self.input) or self.start or self.take is not None or self.still_frame is not None:
                raise ValueError("glb_3d 需要一个工程或运行目录，按音频单遍拍摄")
        elif self.background or self.hud_metrics or self.camera_motion != "orbit":
            raise ValueError("背景、运镜与浮标仅用于 glb_3d")
        elif self.project and (
            self.kind != "beam" or self.input or self.start
            or self.still_frame is not None or self.take is not None
        ):
            raise ValueError("project 仅用于单遍 beam 现拍，不能另设 input、start、take 或 still_frame")
        if self.sources and self.kind != "beam":
            raise ValueError("sources 只适用于 beam")
        if self.section is not None and self.kind != "lens":
            raise ValueError("section 只适用于 lens")
        if self.still_frame is not None and self.start:
            raise ValueError("still_frame 是绝对秒数，不可同时指定起点 start")
        if self.kind == "dmd":
            if self.mode in ("square", "stage") or self.start >= 16 or (self.still_frame or 0) >= 16:
                raise ValueError("DMD 只支持 wide/tall，时间须在 [0,16) 秒内")
            if self.take is not None:
                raise ValueError("DMD 使用原片时间轴，不能指定 take")
        return self


ShootSpec = OpticsShoot


class FocusBox(Contract):
    x: Ratio
    y: Ratio
    w: float = Field(gt=0, le=1)
    h: float = Field(gt=0, le=1)

    @model_validator(mode="after")
    def inside_image(self) -> Self:
        if self.x + self.w > 1 or self.y + self.h > 1:
            raise ValueError("focus_box 须完全位于原图内")
        return self


class AssetRequest(Contract):
    model_config = ConfigDict(
        json_schema_extra={
            "oneOf": [
                {"required": [key], "properties": {key: {"type": kind}}}
                for key, kind in (
                    ("source", "string"), ("library_id", "string"), ("shoot", "object")
                )
            ]
        }
    )
    source: Text | None = None
    library_id: Id | None = None
    shoot: OpticsShoot | None = None
    loop: bool = Field(default=False, strict=True)
    fit_mode: Literal["contain", "cover"] = "contain"
    fit_duration: bool = Field(default=False, strict=True)
    focus_box: FocusBox | None = None
    focus_label: Text | None = None
    show_credit: bool = Field(default=False, strict=True)
    credit_override: Text | None = None
    highlight: Text | None = None
    scroll: list[NonNegativeInt] = Field(default_factory=list)
    record: bool = False

    @field_validator("library_id", mode="wrap")
    @classmethod
    def validate_library_id(cls, value, handler):
        try:
            return handler(value)
        except ValidationError as exc:
            raise ValueError("光学素材 ID 无效，请使用素材库中的标识符") from exc

    @field_validator("shoot", mode="wrap")
    @classmethod
    def validate_shoot(cls, value, handler):
        try:
            return handler(value)
        except ValidationError as exc:
            raise ValueError(f"光学复拍参数无效，请检查字段、取值和适用机位。{exc}") from exc

    @model_validator(mode="after")
    def one_origin(self) -> Self:
        if sum(x is not None for x in (self.source, self.library_id, self.shoot)) != 1:
            raise ValueError("素材须且只能指定 source、library_id、shoot 三者之一")
        if self.focus_label and not self.focus_box:
            raise ValueError("focus_label 需要 focus_box")
        if self.loop and self.fit_duration:
            raise ValueError("单遍适配禁止循环")
        if self.loop and self.shoot and (self.shoot.project or self.shoot.kind == "glb_3d"):
            raise ValueError("工程直连现拍禁止循环")
        return self


# Keep the existing Python import and JSON Schema definition stable.
AssetSpec = AssetRequest


class Shot(Contract):
    segment_id: Id
    narration: Text
    visual_instruction: Text
    visual_type: Visual
    duration_ms: PositiveInt
    emotion: Text
    rate_pct: int = Field(default=0, ge=-50, le=100)
    pause_after_ms: int = Field(default=220, ge=0, le=1500)
    motion: Motion | None = None
    ray_view: Literal["spherical", "vignetting"] = "spherical"
    headline: Text | None = None
    annotation: Text | None = None
    metrics: list[Metric] = Field(default_factory=list, max_length=4)
    indicators: list[Metric] = Field(default_factory=list, max_length=4)
    f_number: float = Field(default=4, gt=0, le=128)
    asset: AssetSpec | None = None

    @model_validator(mode="after")
    def optics_only(self) -> Self:
        if self.asset and self.asset.source is None and self.visual_type != "os_optics":
            raise ValueError("library_id 和 shoot 仅适用于 os_optics")
        return self


class ReferenceCard(Contract):
    paper_title: Text
    journal: Text
    doi: Text | None = None
    tools: list[Text] = Field(default_factory=lambda: ["os-optics"])
    note: Text | None = None
    duration_ms: int = Field(default=2000, ge=1500, le=3500)


class VideoScript(Contract):
    script_id: Id
    topic_id: Id
    persona_id: Id
    platform: Platform
    subject: Text | None = None
    hook: Text | None = None
    cover_note: Text | None = None
    title: Text | None = None
    description: Text | None = None
    tags: list[Text] = Field(default_factory=list)
    pinned_comment: Text | None = None
    created_at: AwareDatetime = Field(default_factory=lambda: datetime.now(UTC))
    segments: list[Shot] = Field(min_length=1)
    reference_card: ReferenceCard | None = None

    @model_validator(mode="after")
    def unique_segments(self) -> Self:
        if len({s.segment_id for s in self.segments}) != len(self.segments):
            raise ValueError("重复分镜 ID")
        return self

    @property
    def narration(self) -> str:
        return "\n".join(s.narration for s in self.segments)


class Span(Contract):
    segment_id: Id
    start_ms: NonNegativeInt
    end_ms: PositiveInt
    text: Text

    @model_validator(mode="after")
    def positive_span(self) -> Self:
        if self.end_ms <= self.start_ms:
            raise ValueError("时间区间必须为正")
        return self


class WordTiming(Span):
    pass


class SegmentTiming(Span):
    sentences: list[Span] = Field(default_factory=list)


def check_spans(items: list[Span], low: int, high: int) -> None:
    for item in items:
        if not low <= item.start_ms < item.end_ms <= high:
            raise ValueError("时间戳越界、逆序或重叠")
        low = item.end_ms


class AudioTimeline(Contract):
    script_id: Id
    audio_path: Text
    duration_ms: PositiveInt
    words: list[WordTiming]
    segments: list[SegmentTiming] = Field(min_length=1)

    @model_validator(mode="after")
    def consistent(self) -> Self:
        check_spans(self.segments, 0, self.duration_ms)
        check_spans(self.words, 0, self.duration_ms)
        by_id = {s.segment_id: s for s in self.segments}
        if len(by_id) != len(self.segments):
            raise ValueError("重复分镜 ID")
        for segment in self.segments:
            check_spans(segment.sentences, segment.start_ms, segment.end_ms)
            if any(t.segment_id != segment.segment_id for t in segment.sentences):
                raise ValueError("句子不属于该分镜")
        for word in self.words:
            parent = by_id.get(word.segment_id)
            if not parent or not parent.start_ms <= word.start_ms < word.end_ms <= parent.end_ms:
                raise ValueError("词时间戳不属于该分镜")
        return self


class DispatchManifest(Contract):
    video_id: Id
    persona_id: Id
    platform: Platform
    video_path: Text
    title: Text
    description: Text
    tags: list[Text] = Field(min_length=1)
    pinned_comment: Text
    publish_start: AwareDatetime
    publish_end: AwareDatetime
    fingerprint_summary: Text
    sha256: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")] | None = None

    @model_validator(mode="after")
    def window(self) -> Self:
        if self.publish_start >= self.publish_end:
            raise ValueError("发布窗口结束时间必须晚于开始时间")
        return self


class Decision(StrEnum):
    ORGANIC = "organic_stop"
    SMALL = "small_boost_top"
    HEAVY = "heavy_boost_viral"
    CAMPAIGN = "campaign_blanket"


class Metrics48hRecord(Contract):
    batch_id: Id
    video_id: Id
    persona_id: Id
    platform: Platform
    campaign: bool = False
    elapsed_hours: float = Field(ge=0)
    views: NonNegativeInt
    completion_rate: Ratio
    retention_5s: Ratio
    interactions: NonNegativeInt
    new_followers: NonNegativeInt
    decision: Decision | None = None

    @model_validator(mode="after")
    def matured(self) -> Self:
        if not self.campaign and self.elapsed_hours < 48:
            raise ValueError("自然流发酵未满 48 小时")
        if self.new_followers > self.views or (
            not self.views and (self.interactions or self.completion_rate or self.retention_5s)
        ):
            raise ValueError("播放量与互动或涨粉数据矛盾")
        return self


CONTRACTS = (
    TopicItem,
    FactPack,
    VideoScript,
    WordTiming,
    SegmentTiming,
    AudioTimeline,
    DispatchManifest,
    Metrics48hRecord,
)


def export_schemas(directory: Path = Path("schemas")) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for contract in CONTRACTS:
        path = directory / f"{contract.__name__}.schema.json"
        schema = {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            **contract.model_json_schema(),
        }
        path.write_text(
            json.dumps(schema, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
        )
        paths.append(path)
    return paths
