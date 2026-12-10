"""Inline guest media round trips through PTB, with HTTP as the test boundary."""

import base64
import json
from pathlib import Path

import pytest
from telegram import Bot
from telegram.ext import ExtBot
from telegram.request import BaseRequest

from gateway.platforms.event import MessageType
from plugins.platforms.telegram.telegram_guest_media import send_guest_file, send_guest_image_file, send_guest_images
from tests.gateway.test_telegram_guest_overlay import GuestAdapter, raw_summon, raw_update


_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jC1sAAAAASUVORK5CYII="
)
_RICH_TEXT = "| Name | Value |\n| --- | --- |\n| Test | 42 |"


class GuestRequest(BaseRequest):
    def __init__(self, *, reject_rich=False):
        self.reject_rich = reject_rich
        self.calls = []

    @property
    def read_timeout(self):
        return 10

    async def initialize(self):
        pass

    async def shutdown(self):
        pass

    async def do_request(self, url, method, request_data=None, **_):
        endpoint = url.rsplit("/", 1)[-1]
        data = request_data.json_parameters if request_data is not None else {}
        self.calls.append((endpoint, data))
        if self.reject_rich and "rich_message" in data:
            return 400, json.dumps({"ok": False, "error_code": 400,
                                    "description": "Bad Request: rich_message is not supported"}).encode()
        if endpoint == "reply.png":
            return 200, _PNG
        if endpoint == "own.txt":
            return 200, b"example document"
        result = True
        if endpoint == "getMe":
            result = {"id": 123, "is_bot": True, "first_name": "Hermes", "username": "hermes_bot"}
        if endpoint == "answerGuestQuery":
            result = {"inline_message_id": "inline-" + data["guest_query_id"]}
        if endpoint == "getFile":
            file_id = data["file_id"]
            result = {"file_id": file_id, "file_unique_id": "unique-" + file_id, "file_path": file_id}
            if file_id == "oversize.txt":
                result["file_size"] = 1000000000
        if endpoint in {"sendPhoto", "sendDocument", "sendVideo"}:
            kind = endpoint[4:].lower()
            media = {"file_id": "cached-" + kind, "file_unique_id": "unique-" + kind}
            if kind in {"photo", "video"}:
                media.update(width=12, height=12)
            if kind == "video":
                media["duration"] = 1
            result = {"message_id": len(self.calls), "date": 1700000000,
                      "chat": {"id": int(data["chat_id"]), "type": "private"},
                      kind: [media] if kind == "photo" else media}
        return 200, json.dumps({"ok": True, "result": result}).encode()


async def guest_adapter(request, *, bot_type=ExtBot, dm_allowed=True, **extra):
    adapter = GuestAdapter(rich_messages=True, **extra)
    adapter._bot = bot_type("123:test", request=request)
    await adapter._bot.initialize()
    request.calls.clear()
    adapter.set_authorization_check(
        lambda user_id, chat_type, chat_id: user_id == "101" and (
            chat_id.startswith("guest:") or (dm_allowed and chat_id == user_id and chat_type == "dm")))
    return adapter


@pytest.mark.asyncio
async def test_guest_placeholder_precedes_download_and_replied_photo_keeps_text_type():
    request = GuestRequest()
    adapter = await guest_adapter(request)
    handled = []

    async def handle(event):
        assert request.calls[0][0] == "answerGuestQuery"
        handled.append(event)

    adapter.handle_message = handle
    reply = raw_summon(message_id=55, text=None, caption="Look at this", photo=[{"file_id": "reply.png"}])
    await adapter._handle_guest_update(raw_update(reply_to_message=reply), None)
    event = handled[0]
    assert event.message_type is MessageType.TEXT
    assert len(event.media_urls) == 1
    assert event.media_urls == event.reply_to_media_urls
    assert event.media_types == ["image/png"]
    assert Path(event.media_urls[0]).exists()
    assert event.reply_to_text == "Look at this"
    assert [endpoint for endpoint, _ in request.calls] == ["answerGuestQuery", "getFile", "reply.png"]
    result = json.loads(request.calls[0][1]["result"])
    markdown = result["input_message_content"]["rich_message"]["markdown"]
    assert markdown == "![⚪️](tg://emoji?id=5229176979856572490) Думаю..."

    await adapter._handle_guest_update(raw_update(
        query="document", text=None, caption="Read this", document={"file_id": "own.txt"}), None)
    document = handled[1]
    assert document.message_type is MessageType.DOCUMENT
    assert document.text.startswith("Read this")
    assert document.media_types == ["text/plain"]
    assert not document.reply_to_media_urls
    assert Path(document.media_urls[0]).read_bytes() == b"example document"


@pytest.mark.asyncio
async def test_rich_thinking_falls_back_to_one_html_line():
    request = GuestRequest()
    adapter = await guest_adapter(request, guest_mode_thinking_text="Working <now>")
    original = request.do_request

    async def reject_rich_article(url, method, request_data=None, **kwargs):
        data = request_data.json_parameters
        if url.endswith("/answerGuestQuery") and "rich_message" in json.loads(data["result"])["input_message_content"]:
            request.calls.append(("answerGuestQuery", data))
            return 400, b'{"ok":false,"error_code":400,"description":"Bad Request: unsupported rich_message"}'
        return await original(url, method, request_data, **kwargs)

    request.do_request = reject_rich_article
    adapter.handle_message = lambda _event: _done()
    await adapter._handle_guest_update(raw_update(), None)
    contents = [json.loads(data["result"])["input_message_content"] for _, data in request.calls]
    assert len(contents) == 2
    assert contents[1]["parse_mode"] == "HTML"
    assert contents[1]["message_text"] == '<tg-emoji emoji-id="5229176979856572490">⚪️</tg-emoji> Working &lt;now&gt;'


async def _done():
    pass


@pytest.mark.asyncio
@pytest.mark.parametrize("bot_type", [Bot, ExtBot])
async def test_final_guest_reply_and_attachments_edit_one_inline_bubble(bot_type, tmp_path):
    request = GuestRequest()
    adapter = await guest_adapter(request, bot_type=bot_type)
    adapter.handle_message = lambda _event: _done()
    await adapter._handle_guest_update(raw_update(), None)
    assert (await adapter._send_guest_text("summon-a", _RICH_TEXT)).success
    content = json.loads(request.calls[-1][1]["rich_message"])
    assert "Test | 42" in content["markdown"]

    image = tmp_path / "image.png"
    image.write_bytes(_PNG)
    document = tmp_path / "file.md"
    document.write_text("test")
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"synthetic-video")
    audio = tmp_path / "voice.ogg"
    audio.write_bytes(b"synthetic-audio")

    assert (await send_guest_image_file(adapter, "summon-a", image, caption="Image")).success
    endpoint, photo = request.calls[-1]
    assert endpoint == "editMessageMedia"
    assert json.loads(photo["media"]) == {
        "type": "photo", "media": "cached-photo", "caption": _RICH_TEXT + "\n\nImage",
    }
    assert (await send_guest_file(adapter, "summon-a", document, name="report.md")).success
    assert (await send_guest_file(adapter, "summon-a", video, kind="video")).success
    assert (await send_guest_file(adapter, "summon-a", audio)).success
    endpoint, final = request.calls[-1]
    assert endpoint == "editMessageText"
    assert final["inline_message_id"] == "inline-summon-a"
    blocks = json.loads(final["rich_message"])["blocks"]
    assert [(block["type"], block[block["type"]]["media"])
            for block in blocks if block["type"] != "paragraph"] == [
        ("photo", "cached-photo"), ("document", "cached-document"),
        ("video", "cached-video"), ("document", "cached-document"),
    ]
    staging = [(method, payload) for method, payload in request.calls if method.startswith("send")]
    assert [method for method, _ in staging] == ["sendPhoto", "sendDocument", "sendVideo", "sendDocument"]
    assert all(payload["chat_id"] == "101" and payload["disable_notification"] == "true" for _, payload in staging)
    assert all(payload["disable_content_type_detection"] == "true"
               for method, payload in staging if method == "sendDocument")
    deletes = [payload for method, payload in request.calls if method == "deleteMessage"]
    assert len(deletes) == 4 and all(payload["chat_id"] == "101" for payload in deletes)
    calls = len(request.calls)
    assert (await adapter._send_guest_text("summon-a", "interim", interim=True)).success
    assert len(request.calls) == calls


@pytest.mark.asyncio
@pytest.mark.parametrize(("kind", "endpoint"), [("document", "sendDocument"), ("video", "sendVideo")])
async def test_single_guest_document_or_video_uses_real_inputmedia(kind, endpoint, tmp_path):
    request = GuestRequest()
    adapter = await guest_adapter(request)
    adapter.handle_message = lambda _event: _done()
    await adapter._handle_guest_update(raw_update(), None)
    path = tmp_path / "attachment"
    path.write_bytes(b"synthetic")
    assert (await send_guest_file(adapter, "summon-a", path, kind=kind)).success
    assert [method for method, _ in request.calls] == ["answerGuestQuery", endpoint, "deleteMessage", "editMessageMedia"]
    assert json.loads(request.calls[-1][1]["media"]) == {"type": kind, "media": "cached-" + kind}


@pytest.mark.asyncio
async def test_local_media_requires_dm_authorization_even_when_guest_ingress_is_allowed(tmp_path):
    request = GuestRequest()
    adapter = await guest_adapter(request, dm_allowed=False)
    adapter.handle_message = lambda _event: _done()
    await adapter._handle_guest_update(raw_update(), None)
    path = tmp_path / "document.md"
    path.write_text("private file")
    assert not (await send_guest_file(adapter, "summon-a", path)).success
    assert [method for method, _ in request.calls] == ["answerGuestQuery"]


@pytest.mark.asyncio
async def test_guest_getfile_size_resolves_missing_media_size_before_downloading():
    request = GuestRequest()
    adapter = await guest_adapter(request)
    handled = []

    async def handle(event):
        handled.append(event)

    adapter.handle_message = handle
    await adapter._handle_guest_update(raw_update(document={"file_id": "oversize.txt"}), None)
    assert [endpoint for endpoint, _ in request.calls] == ["answerGuestQuery", "getFile"]
    assert handled[0].media_urls == []
    assert "attachment too large" in handled[0].text


@pytest.mark.asyncio
async def test_guest_rich_media_refusal_keeps_first_attachment_through_real_ptb():
    request = GuestRequest(reject_rich=True)
    adapter = await guest_adapter(request)
    adapter.handle_message = lambda _event: _done()
    await adapter._handle_guest_update(raw_update(), None)
    result = await send_guest_images(adapter, "summon-a", [("cached-first", ""), ("cached-second", "")])
    assert result.success
    assert [endpoint for endpoint, _ in request.calls] == ["answerGuestQuery", "editMessageText", "editMessageMedia"]
    media = json.loads(request.calls[-1][1]["media"])
    assert media["media"] == "cached-first"
    assert "1 из 2" in media["caption"]
