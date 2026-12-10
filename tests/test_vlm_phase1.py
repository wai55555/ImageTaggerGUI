"""VLM Phase 0/1 backend unit tests (260901_VLM_spec.md 12.1).

Offline only - no network, no API keys. Run:  python -m pytest -q tests/test_vlm_phase1.py
"""
import io
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from PIL import Image

import vlm_models as M
import vlm_profiles as P
import vlm_image as IMG
import vlm_errors as E
import vlm_protocols as PROTO
import vlm_connections as C
import vlm_persistence as PERS
import vlm_router as R
import vlm_ratelimit as RL


def test_prompt_building():
    base = P.GenerationProfile()
    sp = P.build_system_prompt(base)
    assert "highly detailed natural-language" in sp
    assert "Write the output in English." in sp
    assert "as many sentences as necessary" in sp          # automatic
    assert "no bullet lists" in sp.lower() or "no bullet" in sp.lower()  # markdown disabled
    assert "unambiguously clear" in sp                     # explicit_only

    three = P.GenerationProfile(sentence_mode=P.SentenceMode.S3)
    assert "approximately 3 sentences" in P.build_system_prompt(three)
    assert "exactly" not in P.build_system_prompt(three).lower()

    one = P.GenerationProfile(sentence_mode=P.SentenceMode.S1)
    assert "approximately 1 sentence." in P.build_system_prompt(one)

    md_ok = P.GenerationProfile(markdown=P.MarkdownMode.ALLOWED)
    assert "no bullet" not in P.build_system_prompt(md_ok).lower()

    no_id = P.GenerationProfile(character_name_mode=P.CharacterNameMode.DO_NOT_IDENTIFY)
    assert "Do not state any character name" in P.build_system_prompt(no_id)

    custom = P.GenerationProfile(custom_system_prompt="JUST DO IT")
    assert P.build_system_prompt(custom) == "JUST DO IT"

    # from_mapping clamps / falls back
    g = P.GenerationProfile.from_mapping({"detail_level": "bogus", "max_output_tokens": 999999,
                                          "sentence_mode": "3", "markdown": "allowed"})
    assert g.detail_level is P.DetailLevel.MAXIMUM_DETAIL
    assert g.max_output_tokens == 32768
    assert g.sentence_mode is P.SentenceMode.S3
    assert g.markdown is P.MarkdownMode.ALLOWED
    print("  prompt building: OK")


def test_prompt_modes_are_distinct_and_factual():
    dataset = P.GenerationProfile(prompt_mode=P.PromptMode.DATASET_LONG)
    dataset_system = P.build_system_prompt(dataset)
    assert "training caption" in dataset_system
    assert "Transcribe readable text exactly" in dataset_system
    assert P.build_user_prompt(dataset) == "Create a training caption for this image."
    assert "as many sentences as necessary" not in dataset_system

    tags = P.GenerationProfile(prompt_mode=P.PromptMode.SHORT_TAGS)
    tags_system = P.build_system_prompt(tags)
    assert "comma-separated visual tags" in tags_system
    assert "Output only tags separated by commas" in tags_system
    assert P.build_user_prompt(tags) == "Convert this image into concise comma-separated tags."
    assert "no explanation" in tags_system

    mapped = P.GenerationProfile.from_mapping({"prompt_mode": "short_tags"})
    assert mapped.prompt_mode is P.PromptMode.SHORT_TAGS
    assert P.GenerationProfile.from_mapping({"prompt_mode": "invalid"}).prompt_mode is P.PromptMode.STANDARD


def test_extract_by_path():
    obj = {"choices": [{"message": {"content": "hello"}, "finish_reason": "stop"}],
           "usage": {"prompt_tokens": 5}}
    assert PROTO.extract_by_path(obj, "choices[0].message.content") == "hello"
    assert PROTO.extract_by_path(obj, "choices[0].finish_reason") == "stop"
    assert PROTO.extract_by_path(obj, "usage.prompt_tokens") == 5
    assert PROTO.extract_by_path(obj, "choices[1].message.content") is None
    assert PROTO.extract_by_path(obj, "choices[0].missing") is None
    assert PROTO.extract_by_path(obj, "") is None
    nested = {"a": {"b": [[{"c": 1}]]}}
    assert PROTO.extract_by_path(nested, "a.b[0][0].c") == 1
    print("  extract_by_path: OK")


def _prepared():
    return IMG.PreparedImage(data=b"\xff\xd8\xff", mime_type="image/jpeg")


def test_protocol_parse():
    op = PROTO.OpenAIChatCompletionsProtocol()
    ok = op.parse_response(200, {"choices": [{"message": {"content": " a caption "},
                                              "finish_reason": "stop"}],
                                 "usage": {"prompt_tokens": 10, "completion_tokens": 20}}, "")
    assert ok.ok and ok.text == "a caption" and ok.completion_tokens == 20

    empty = op.parse_response(200, {"choices": [{"message": {"content": ""}}]}, "")
    assert not empty.ok and empty.error.reason is E.VlmErrorReason.EMPTY_RESPONSE

    filt = op.parse_response(200, {"choices": [{"finish_reason": "content_filter",
                                               "message": {"content": ""}}]}, "")
    assert filt.error.reason is E.VlmErrorReason.CONTENT_POLICY

    e429 = op.parse_response(429, {"error": {"code": "rate_limit"}}, "too many")
    assert e429.error.reason is E.VlmErrorReason.RATE_LIMITED

    e401 = op.parse_response(401, {}, "bad key")
    assert e401.error.reason is E.VlmErrorReason.AUTH_ERROR

    gm = PROTO.GeminiGenerateContentProtocol()
    gok = gm.parse_response(200, {"candidates": [{"content": {"parts": [{"text": "desc"}]},
                                                  "finishReason": "STOP"}],
                                  "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 7}}, "")
    assert gok.ok and gok.text == "desc" and gok.completion_tokens == 7

    gblock = gm.parse_response(200, {"promptFeedback": {"blockReason": "SAFETY"}}, "")
    assert gblock.error.reason is E.VlmErrorReason.CONTENT_POLICY

    # thinking model: parts[0] is an empty thought, the answer is in a later part
    gthink = gm.parse_response(200, {"candidates": [{"content": {"parts": [
        {"text": "", "thought": True},
        {"text": "a solid grey square"},
    ]}, "finishReason": "STOP"}]}, "")
    assert gthink.ok and gthink.text == "a solid grey square", gthink.text

    # only a thought part, no answer -> still EMPTY_RESPONSE
    gthink_only = gm.parse_response(200, {"candidates": [{"content": {"parts": [
        {"text": "", "thought": True}]}, "finishReason": "MAX_TOKENS"}]}, "")
    assert not gthink_only.ok and gthink_only.error.reason is E.VlmErrorReason.EMPTY_RESPONSE

    # A custom Gemini extraction path must not be masked by a normal candidate part.
    gm.default_text_path = "custom.caption"
    gcustom = gm.parse_response(200, {
        "candidates": [{"content": {"parts": [{"text": "normal candidate"}]}}],
        "custom": {"caption": "custom caption"},
    }, "")
    assert gcustom.ok and gcustom.text == "custom caption"
    gcustom_missing = gm.parse_response(200, {
        "candidates": [{"content": {"parts": [{"text": "normal candidate"}]}}],
    }, "")
    assert not gcustom_missing.ok and gcustom_missing.error.reason is E.VlmErrorReason.EMPTY_RESPONSE

    responses = PROTO.OpenAIResponsesProtocol()
    rok = responses.parse_response(200, {
        "status": "completed",
        "output": [{"type": "message", "content": [
            {"type": "output_text", "text": "first "},
            {"type": "output_text", "text": "caption"}]}],
        "usage": {"input_tokens": 11, "output_tokens": 22}}, "")
    assert rok.ok and rok.text == "first caption" and rok.completion_tokens == 22

    anthropic = PROTO.AnthropicMessagesProtocol()
    aok = anthropic.parse_response(200, {
        "content": [{"type": "text", "text": "Claude "},
                    {"type": "text", "text": "caption"}],
        "stop_reason": "end_turn", "usage": {"input_tokens": 12, "output_tokens": 23}}, "")
    assert aok.ok and aok.text == "Claude caption" and aok.prompt_tokens == 12
    assert anthropic.parse_response(401, {"error": {"type": "authentication_error"}},
                                    "bad key").error.reason is E.VlmErrorReason.AUTH_ERROR
    print("  protocol parse (chat/responses/anthropic/gemini): OK")


def test_protocol_build_request():
    spec = PROTO.VlmCallSpec(model_id="m", system_prompt="sys", user_prompt="u",
                             image=_prepared(), profile=P.GenerationProfile(temperature=0.4))
    op = PROTO.OpenAIChatCompletionsProtocol()
    req = op.build_request("http://localhost:1234/v1", "KEY", spec)
    assert req.url.endswith("/v1/chat/completions")
    assert req.headers["Authorization"] == "Bearer KEY"
    assert req.json_body["model"] == "m"
    assert req.json_body["messages"][1]["content"][1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert req.json_body["temperature"] == 0.4
    assert req.json_body["max_tokens"] == 3072

    gm = PROTO.GeminiGenerateContentProtocol()
    greq = gm.build_request("https://x/v1beta", "GKEY", spec)
    assert greq.url == "https://x/v1beta/models/m:generateContent"
    assert greq.headers["x-goog-api-key"] == "GKEY"
    assert greq.json_body["contents"][0]["parts"][1]["inlineData"]["mimeType"] == "image/jpeg"

    responses = PROTO.OpenAIResponsesProtocol()
    rreq = responses.build_request("https://api.openai.com/v1", "OKEY", spec)
    assert rreq.url == "https://api.openai.com/v1/responses"
    assert rreq.headers["Authorization"] == "Bearer OKEY"
    assert rreq.json_body["store"] is False
    assert rreq.json_body["input"][0]["content"][1]["type"] == "input_image"

    anthropic = PROTO.AnthropicMessagesProtocol()
    areq = anthropic.build_request("https://api.anthropic.com/v1", "AKEY", spec)
    assert areq.url == "https://api.anthropic.com/v1/messages"
    assert areq.headers["x-api-key"] == "AKEY"
    assert areq.headers["anthropic-version"] == "2023-06-01"
    source = areq.json_body["messages"][0]["content"][0]["source"]
    assert source["type"] == "base64" and source["media_type"] == "image/jpeg"

    rendered = PROTO.render_template('{"m":"{{model}}","p":"{{system_prompt}}"}', spec)
    assert rendered == '{"m":"m","p":"sys"}'
    print("  protocol build_request + template: OK")


def test_error_classification():
    def mk(reason):
        return E.VlmAttemptError(reason)
    assert mk(E.VlmErrorReason.TIMEOUT).classify(consecutive_timeouts=1) is E.VlmErrorClass.RETRY_SAME
    # retry_same_max=1（既定）を使い切った直後（1画像分＝consecutive_timeouts=2）は
    # まだ FAILOVER。間欠的に遅い／たまたま1枚だけ運悪くタイムアウトしただけの
    # 健全な接続まで即座に締め出さないため、閾値は「2画像分」にしている
    # （2026-09 VLM デバッグ: 実機で Gemini が4枚中2枚成功していたのに、1画像分の
    # 失敗だけで除外され、後続7枚が一度も試行されず打ち切られた事故を踏まえた）。
    assert mk(E.VlmErrorReason.TIMEOUT).classify(consecutive_timeouts=2) is E.VlmErrorClass.FAILOVER
    assert mk(E.VlmErrorReason.TIMEOUT).classify(consecutive_timeouts=3) is E.VlmErrorClass.FAILOVER
    # 2画像分（(retry_same_max+1)×2 = 4）に達して初めて EXCLUDE。壊れた接続を
    # 毎画像フルに再試行し続ける無駄は、2画像分の犠牲で確実に止める。
    assert mk(E.VlmErrorReason.TIMEOUT).classify(consecutive_timeouts=4) is E.VlmErrorClass.EXCLUDE
    # 再試行は使い切っていても、セッション全体としてはまだ1回しかタイムアウトして
    # いない（consecutive_timeouts が閾値未満）場合は、まだ EXCLUDE せず FAILOVER。
    assert mk(E.VlmErrorReason.TIMEOUT).classify(consecutive_timeouts=1, already_retried_same=True) is E.VlmErrorClass.FAILOVER
    assert mk(E.VlmErrorReason.TIMEOUT).classify(
        consecutive_timeouts=2, same_retries=1, retry_same_max=2) is E.VlmErrorClass.RETRY_SAME
    # retry_same_max=2 なら閾値は6（=2画像分＝(2+1)×2）。5ではまだ FAILOVER。
    assert mk(E.VlmErrorReason.TIMEOUT).classify(
        consecutive_timeouts=5, same_retries=2, retry_same_max=2) is E.VlmErrorClass.FAILOVER
    assert mk(E.VlmErrorReason.TIMEOUT).classify(
        consecutive_timeouts=6, same_retries=2, retry_same_max=2) is E.VlmErrorClass.EXCLUDE
    # retry_same_max=0（カスタム接続のスピンボックスは下限0）なら1画像1試行なので
    # 閾値は2。max(1, ...) でクランプしていた頃は4になり、コメントの「2画像分」と
    # 食い違って除外が2枚ぶん遅れていた（260922 PR#27 レビュー指摘）。基準は
    # vlm_transport の max_same_conn_attempts = max(0, retry_same_max) + 1。
    assert mk(E.VlmErrorReason.TIMEOUT).classify(
        consecutive_timeouts=1, same_retries=0, retry_same_max=0) is E.VlmErrorClass.FAILOVER
    assert mk(E.VlmErrorReason.TIMEOUT).classify(
        consecutive_timeouts=2, same_retries=0, retry_same_max=0) is E.VlmErrorClass.EXCLUDE
    assert mk(E.VlmErrorReason.RATE_LIMITED).classify() is E.VlmErrorClass.FAILOVER
    assert mk(E.VlmErrorReason.SERVER_ERROR).classify() is E.VlmErrorClass.RETRY_SAME
    assert mk(E.VlmErrorReason.SERVER_ERROR).classify(already_retried_same=True) is E.VlmErrorClass.FAILOVER
    assert mk(E.VlmErrorReason.AUTH_ERROR).classify() is E.VlmErrorClass.EXCLUDE
    assert mk(E.VlmErrorReason.MODEL_UNSUPPORTED).classify() is E.VlmErrorClass.EXCLUDE
    assert mk(E.VlmErrorReason.CONTENT_POLICY).classify() is E.VlmErrorClass.FAILOVER
    assert mk(E.VlmErrorReason.PROMPT_FORMAT_ERROR).classify() is E.VlmErrorClass.STOP_JOB
    assert mk(E.VlmErrorReason.EMPTY_RESPONSE).classify() is E.VlmErrorClass.RETRY_SAME
    assert E.reason_from_http_status(429) is E.VlmErrorReason.RATE_LIMITED
    assert E.reason_from_http_status(503) is E.VlmErrorReason.SERVER_ERROR
    assert E.reason_from_http_status(404) is E.VlmErrorReason.MODEL_UNSUPPORTED
    # Cloudflare の「プラン外モデル」403 はキー不正ではない。
    entitlement = ("AiError: Model @cf/thinkingmachines/inkling-2-small is not "
                   "available on the Workers Free plan. Upgrade to access this model")
    assert E.is_model_entitlement_block(entitlement)
    assert E.reason_from_http_status(
        403, entitlement) is E.VlmErrorReason.MODEL_UNSUPPORTED
    assert E.reason_from_http_status(403, "invalid api key") is E.VlmErrorReason.AUTH_ERROR
    assert E.reason_from_provider_code(
        "forbidden", entitlement) is E.VlmErrorReason.MODEL_UNSUPPORTED
    assert not E.is_model_entitlement_block("model not found")
    assert E.reason_from_http_status(
        400, "messages[1].content must be a string") is E.VlmErrorReason.PROMPT_FORMAT_ERROR
    assert E.reason_from_http_status(
        400, "invalid image data") is E.VlmErrorReason.BAD_RESPONSE
    print("  error classification: OK")


def test_newline_join_and_dedup():
    assert PERS.combine_caption("", "cap", "APPEND") == "cap"
    assert PERS.combine_caption("tags", "", "APPEND") == "tags"
    assert PERS.combine_caption("tags", "cap", "APPEND") == "tags\ncap"
    assert PERS.combine_caption("tags", "cap", "PREPEND") == "cap\ntags"
    assert PERS.combine_caption("tags", "cap", "OVERWRITE") == "cap"
    assert PERS.combine_caption("tags", "cap", "bogus") == "cap"  # -> OVERWRITE

    assert PERS.caption_already_present("a\nmy caption\nb", "my caption")
    assert PERS.caption_already_present("my caption", "my caption")
    assert not PERS.caption_already_present("a\nb", "my caption")
    # 改行コードは正規化して判定する（CRLF の既存 .txt / CRLF のキャプション両方向）。
    assert PERS.caption_already_present("a\r\nmy caption\r\nb", "my caption")   # CRLF file + LF caption
    assert PERS.caption_already_present("a\nline1\nline2\nb", "line1\r\nline2")  # LF file + CRLF caption
    assert PERS.caption_already_present("line1\r\nline2", "line1\nline2")        # whole-body, mixed
    print("  newline join + dedup: OK")


def test_atomic_save():
    d = Path(tempfile.mkdtemp())
    # new file
    p = d / "img1.txt"
    out = PERS.save_caption(p, "brand new caption", "OVERWRITE")
    assert out.written and out.previous_content is None and p.read_text(encoding="utf-8") == "brand new caption"

    # append to existing
    p2 = d / "img2.txt"
    p2.write_text("1girl, solo", encoding="utf-8")
    out2 = PERS.save_caption(p2, "a long natural caption", "APPEND")
    assert out2.written and p2.read_text(encoding="utf-8") == "1girl, solo\na long natural caption"

    # duplicate append -> skipped, file unchanged
    out3 = PERS.save_caption(p2, "a long natural caption", "APPEND")
    assert not out3.written and out3.skipped_reason == "duplicate"
    assert p2.read_text(encoding="utf-8") == "1girl, solo\na long natural caption"

    # overwrite identical -> no_change
    p3 = d / "img3.txt"
    p3.write_text("same", encoding="utf-8")
    out4 = PERS.save_caption(p3, "same", "OVERWRITE")
    assert not out4.written and out4.skipped_reason == "no_change"

    # CRLF の既存 .txt は APPEND しても改行規約を保持する（黙って LF 化しない）。
    # undo スナップショットは LF 正規化して返す。
    p5 = d / "img5.txt"
    p5.write_bytes(b"1girl, solo\r\ntag2\r\n")
    out5 = PERS.save_caption(p5, "a fresh natural caption", "APPEND")
    assert out5.written
    disk = p5.read_bytes()
    assert b"\r\n" in disk and b"\r\r\n" not in disk
    assert disk == b"1girl, solo\r\ntag2\r\na fresh natural caption"
    assert "\r" not in (out5.previous_content or "")  # LF snapshot for undo
    assert "\r" not in out5.new_content
    # 同じキャプションの再 APPEND は CRLF ファイルでも重複として弾く
    out5b = PERS.save_caption(p5, "a fresh natural caption", "APPEND")
    assert not out5b.written and out5b.skipped_reason == "duplicate"

    # 生成キャプションに \r\n が混じっていても保存が失敗しない（LF に正規化して扱う）。
    p6 = d / "img6.txt"
    out6 = PERS.save_caption(p6, "first line\r\nsecond line\r\n", "OVERWRITE")
    assert out6.written and p6.read_bytes() == b"first line\nsecond line"

    # no leftover temp files
    assert not list(d.glob("*.vlmtmp"))

    # unreadable existing file raises (caller must treat as error, not overwrite)
    p4 = d / "img4.txt"
    p4.write_bytes(b"\xff\xfe\x00bad")
    try:
        PERS.save_caption(p4, "cap", "APPEND")
        assert False, "expected read error"
    except UnicodeDecodeError:
        pass
    print("  atomic save (new/append/dup/no-change/unreadable): OK")


def test_ratelimit():
    now = 1_000_000.0
    st = RL.RateLimitState("c1")
    RL.update_from_429(st, {"Retry-After": "30"}, now=now)
    assert st.cooldown_until_utc == now + 30 and st.source == "header"

    st2 = RL.RateLimitState("c2")
    RL.update_from_429(st2, {"x-ratelimit-reset": str(now + 45)}, now=now)
    assert abs(st2.cooldown_until_utc - (now + 45)) < 1 and st2.source == "header"

    st3 = RL.RateLimitState("c3")
    RL.update_from_429(st3, {}, now=now)
    assert st3.cooldown_until_utc == now + RL.ESTIMATED_COOLDOWN_DEFAULT_S and st3.source == "estimated"

    st4 = RL.RateLimitState("c4")
    RL.update_from_429(st4, {"Retry-After": "99999"}, now=now)
    assert st4.cooldown_until_utc == now + RL.ESTIMATED_COOLDOWN_CAP_S  # capped

    # 不正な x-ratelimit-reset（NaN / inf / 負値）は明示リセット扱いにせず、
    # 推測クールダウンへ倒す。in_cooldown() が True になること。
    for bad in ("nan", "inf", "-inf", "-100"):
        st_bad = RL.RateLimitState("cb")
        RL.update_from_429(st_bad, {"x-ratelimit-reset": bad}, now=now)
        assert st_bad.source == "estimated", bad
        assert st_bad.cooldown_until_utc == now + RL.ESTIMATED_COOLDOWN_DEFAULT_S, bad
        assert st_bad.in_cooldown(now + 1), bad

    # 既に過ぎた epoch のリセット値も無効。推測クールダウンへ倒す。
    big_now = 2_000_000_000.0
    st_exp = RL.RateLimitState("ce")
    RL.update_from_429(st_exp, {"x-ratelimit-reset": str(big_now - 500)}, now=big_now)
    assert st_exp.source == "estimated"
    assert st_exp.in_cooldown(big_now + 1)

    assert st.in_cooldown(now + 10) and not st.in_cooldown(now + 31)
    RL.clear(st)
    assert not st.in_cooldown(now + 10)
    print("  ratelimit cooldown: OK")


def _make_img(w, h, mode="RGB", color=(120, 60, 30)):
    return Image.new(mode, (w, h), color)


def test_image_preprocess():
    # landscape resize to long edge
    prepared = IMG.prepare_image(_make_img(4000, 2000),
                                 IMG.ImagePreprocessConfig(max_long_edge=1000, fmt="jpeg"))
    reopened = Image.open(io.BytesIO(prepared.data))
    assert reopened.size == (1000, 500)
    assert prepared.mime_type == "image/jpeg"
    assert prepared.data_url.startswith("data:image/jpeg;base64,")
    assert len(prepared.base64) > 0

    # small image is not upscaled
    small = IMG.prepare_image(_make_img(100, 80), IMG.ImagePreprocessConfig(max_long_edge=1000))
    assert Image.open(io.BytesIO(small.data)).size == (100, 80)

    # RGBA is flattened onto the configured color, output is RGB
    rgba = _make_img(50, 50, "RGBA", (0, 0, 0, 0))
    flat = IMG.prepare_image(rgba, IMG.ImagePreprocessConfig(fmt="png", flatten_rgba_color=(255, 255, 255)))
    out = Image.open(io.BytesIO(flat.data))
    assert out.mode == "RGB" and out.getpixel((0, 0)) == (255, 255, 255)
    assert flat.mime_type == "image/png"

    # bytes input
    buf = io.BytesIO()
    _make_img(30, 30).save(buf, format="PNG")
    b = IMG.prepare_image(buf.getvalue())
    assert b.mime_type in ("image/jpeg", "image/png")
    print("  image preprocess: OK")


def test_connection_locality():
    assert C.resolve_custom_kind(C.ConnectionLocality.AUTO, "http://localhost:1234/v1") is C.ConnectionKind.CUSTOM_LOCAL
    assert C.resolve_custom_kind(C.ConnectionLocality.AUTO, "http://192.168.1.9:8000") is C.ConnectionKind.CUSTOM_LOCAL
    assert C.resolve_custom_kind(C.ConnectionLocality.AUTO, "http://172.16.9.4:8000") is C.ConnectionKind.CUSTOM_LOCAL
    assert C.resolve_custom_kind(C.ConnectionLocality.AUTO, "http://[fe80::1]:8000") is C.ConnectionKind.CUSTOM_LOCAL
    assert C.resolve_custom_kind(C.ConnectionLocality.AUTO, "http://10.example.com/v1") is C.ConnectionKind.CUSTOM_EXTERNAL
    assert C.resolve_custom_kind(C.ConnectionLocality.AUTO, "https://api.openai.com/v1") is C.ConnectionKind.CUSTOM_EXTERNAL
    assert C.resolve_custom_kind(C.ConnectionLocality.AUTO, "") is C.ConnectionKind.CUSTOM_EXTERNAL  # unknown -> external
    assert C.resolve_custom_kind(C.ConnectionLocality.LOCAL, "https://api.openai.com/v1") is C.ConnectionKind.CUSTOM_LOCAL

    low = C.VlmConnection.from_mapping({
        "connection_id": "low", "image": {"max_long_edge": 1}})
    high = C.VlmConnection.from_mapping({
        "connection_id": "high", "image": {"max_long_edge": 99999}})
    unset = C.VlmConnection.from_mapping({"connection_id": "unset"})
    assert low.image_max_long_edge == 256
    assert high.image_max_long_edge == 8192
    assert unset.image_max_long_edge is None

    print("  connection locality: OK")


def test_captioner_manifest_controls_decoder_cache_shape():
    import caption_core

    cfg = caption_core.build_captioner_config(Path("custom-captioner"), {
        "captioner": {
            "decoder_layers": 8,
            "decoder_attention_heads": 16,
            "d_model": 1024,
        },
    })
    assert cfg.decoder_layers == 8
    assert cfg.decoder_attention_heads == 16
    assert cfg.decoder_head_dim == 64


def test_missing_provider_error_codes_stay_empty():
    protocols = (
        PROTO.OpenAIResponsesProtocol(),
        PROTO.AnthropicMessagesProtocol(),
        PROTO.GeminiGenerateContentProtocol(),
    )
    for protocol in protocols:
        parsed = protocol.parse_response(400, {"error": {}}, "bad request")
        assert parsed.error is not None
        assert parsed.error.provider_code == ""


def test_failed_undo_and_redo_remain_retryable():
    from undo_manager import UndoManager

    class FailingAction:
        def undo(self):
            return False

        def redo(self):
            return False

        def description(self):
            return "failing action"

    action = FailingAction()
    manager = UndoManager()
    manager.push(action)
    assert manager.undo() is False
    assert manager.undo_stack == [action]

    manager.undo_stack.clear()
    manager.redo_stack.append(action)
    assert manager.redo() is False
    assert manager.redo_stack == [action]


def test_catalog_capability_classification_covers_all_builtin_providers():
    """Static fallbacks cover metadata-less APIs; explicit metadata stays authoritative."""
    expected = {
        "gemini": ["gemini-2.5-pro", "gemini-3.8-flash", "gemma-4-31b-it"],
        "cloudflare": ["@cf/google/gemma-3-12b-it", "@cf/meta/llama-3.2-11b-vision-instruct"],
        # qwen/qwen3.6-27b and meta-llama/llama-4-scout-17b-16e-instruct were
        # removed from Groq's known-VLM catalog: confirmed live (2026-09-22)
        # absent from Groq's real 13-model /models list.
        "groq": ["qwen/qwen3.8-27b"],
        "nvidia": ["google/gemma-4-26b-it", "google/gemma-4-31b-it",
                    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
                    "nvidia/nemotron-nano-12b-v2-vl"],
        "openai": ["gpt-4.1", "gpt-5.5", "o4-mini"],
        "anthropic": ["claude-fable-5-1", "claude-opus-5", "claude-sonnet-5",
                      "claude-haiku-4-5-20251001"],
    }
    for provider, model_ids in expected.items():
        assert all(M.classify_model_capability(provider, mid)[0] is True
                   for mid in model_ids), (provider, model_ids)
    assert M.classify_model_capability("nvidia", "nvidia/llama-3.2-nemoretriever-1b-vlm-embed-v1")[0] is False
    assert M.classify_model_capability("groq", "groq/compound-mini")[0] is False

    image_text = {"architecture": {"input_modalities": ["text", "image"],
                                    "output_modalities": ["text"]}}
    text_only = {"architecture": {"input_modalities": ["text"],
                                   "output_modalities": ["text"]}}
    empty_input = {"architecture": {"input_modalities": [],
                                     "output_modalities": ["text"]}}
    image_generation = {
        "architecture": {"input_modalities": ["text", "image"],
                          "output_modalities": ["text", "image"]},
        "description": "image generation model",
    }
    assert M.classify_model_capability("openrouter", "vendor/vlm", image_text)[0] is True
    assert M.classify_model_capability("openrouter", "vendor/text", text_only)[0] is False
    assert M.classify_model_capability("openrouter", "vendor/empty", empty_input)[0] is False
    assert M.classify_model_capability("openrouter", "vendor/image", image_generation)[0] is False
    assert M.is_vlm_model_id(None, "gemini", "gemini-2.0-flash") is True
    assert M.is_vlm_model_id(None, "nvidia", "nvidia/nemotron-nano-12b-v2-vl") is True
    assert M.is_vlm_model_id(None, "gemini", "gemini-2.5-flash-image") is False
    assert M.is_vlm_model_id(None, "cloudflare", "@cf/mistral/mistral-small-3.1-24b-instruct") is False
    print("  capability catalog: all enabled providers + metadata: OK")




def test_plan_entitlement_is_only_a_403_model_error():
    import vlm_errors as E
    entitlement = ("AiError: Model @cf/thinkingmachines/inkling-2-small is not "
                   "available on the Workers Free plan")
    assert E.reason_from_http_status(403, entitlement) is E.VlmErrorReason.MODEL_UNSUPPORTED
    assert E.reason_from_http_status(401, entitlement) is E.VlmErrorReason.AUTH_ERROR
    feature_plan = "This feature is not available on your plan"
    assert E.is_model_entitlement_block(feature_plan) is False
    assert E.reason_from_http_status(403, feature_plan) is E.VlmErrorReason.AUTH_ERROR


def test_scalar_custom_prompts_json_is_treated_as_empty():
    import vlm_profiles
    for raw in ("123", "null", "true", '{"id": "p"}'):
        assert vlm_profiles.parse_custom_prompts(raw) == []


def test_numeric_429_is_rate_limited_before_entitlement():
    import vlm_errors as E
    message = "Rate limit exceeded; higher throughput requires a paid plan"
    assert E.reason_from_provider_code("429", message) is E.VlmErrorReason.RATE_LIMITED
    assert E.reason_from_provider_code("403", message) is E.VlmErrorReason.AUTH_ERROR


def test_numeric_403_uses_entitlement_message_for_model_error():
    import vlm_errors as E
    msg = "Model x is not available on the Workers Free plan"
    assert E.reason_from_provider_code("403", msg) is E.VlmErrorReason.MODEL_UNSUPPORTED
    assert E.reason_from_provider_code("401", msg) is E.VlmErrorReason.AUTH_ERROR
