"""serve/inkling.py - Inkling 2's chat output format for the server.

Inkling 2 writes its turn as typed blocks, each opened by the model header and a content kind, closed by
`<|end_message|>`:

    <|message_model|><|content_thinking|>what to think<|end_message|>
    <|message_model|><|content_text|>the answer<|end_message|>
    <|message_model|>web_search<|content_invoke_tool_json|>{"name":"web_search","args":{"q":"x"}}<|end_message|>
    <|content_model_end_sampling|>

Every marker is one CONTROL token of the model's own tokenizer (200001, 200008, 200010, 200006, ...), so it arrives as
its own piece of text.  A server that does not know the format shows those markers in the chat and reads the thinking as
the answer (the MR-7b chat report).  `InklingTranslator` rewrites the stream into the Qwen form the server already reads,
the way serve/dsml.py does for DeepSeek's tool calls:

    <|content_thinking|>...<|end_message|>            -> the reasoning, ended by `</think>`
    <|content_text|>...<|end_message|>                -> the answer
    <|content_invoke_tool_json|>{...}<|end_message|>  -> `<tool_call><function=NAME><parameter=P>VALUE...`

so `OutputParser` (serve/frontend.py) keeps the thinking/answer split, the streaming tool arguments and the
declared-name rules, and no marker reaches the client.  Everything after `<|content_model_end_sampling|>` is dropped:
when the engine missed that stop token the model went on writing turn after turn (the same chat report), and no later
turn may be shown as this reply.
"""
from __future__ import annotations

import json
import re

from serve.frontend import CALL_END, CALL_START, FUNC_END, FUNC_START, PARAM_END, PARAM_START, Event, OutputParser, \
    lenient_json

MESSAGE_MODEL = "<|message_model|>"
MESSAGE_USER = "<|message_user|>"
MESSAGE_SYSTEM = "<|message_system|>"
MESSAGE_TOOL = "<|message_tool|>"
CONTENT_THINKING = "<|content_thinking|>"
CONTENT_TEXT = "<|content_text|>"
CONTENT_INVOKE_TOOL_JSON = "<|content_invoke_tool_json|>"
CONTENT_INVOKE_TOOL_TEXT = "<|content_invoke_tool_text|>"
CONTENT_TOOL_ERROR = "<|content_tool_error|>"
CONTENT_XML = "<|content_xml|>"
CONTENT_IMAGE = "<|content_image|>"
END_MESSAGE = "<|end_message|>"
CONTENT_END_SAMPLING = "<|content_model_end_sampling|>"
END_OF_TEXT = "<|endoftext|>"
BEGIN_OF_TEXT = "<|begin_of_text|>"

#: The text the server writes when a thinking budget closes the thinking: it ends the block and opens the next one,
#: whose content marker (or call name) the model then writes.
REASONING_WRAP_UP = ("\n\nI have thought about this long enough; time to give my answer.\n" + END_MESSAGE
                     + MESSAGE_MODEL)
#: ... and when a reply ended inside the thinking with no answer (reasoning_close_retry): the answer block is opened too.
REASONING_CLOSE = "\n" + END_MESSAGE + "\n" + MESSAGE_MODEL + CONTENT_TEXT

#: The thinking is closed by this text in front of the answer: `</think>` for the parser, and never a marker.
THINK_END = "</think>\n"

#: Every marker the model's tokenizer has.  A tag outside this set (and outside `<|unused_NNNNNN|>`) is ordinary text:
#: a reply that talks about another model's tokens must keep them.
MARKERS = frozenset({
    MESSAGE_MODEL, MESSAGE_USER, MESSAGE_SYSTEM, MESSAGE_TOOL,
    CONTENT_THINKING, CONTENT_TEXT, CONTENT_INVOKE_TOOL_JSON, CONTENT_INVOKE_TOOL_TEXT, CONTENT_TOOL_ERROR,
    CONTENT_XML, CONTENT_IMAGE, END_MESSAGE, CONTENT_END_SAMPLING, END_OF_TEXT, BEGIN_OF_TEXT,
})
MARKER_MAX = max(len(m) for m in MARKERS)

_TAG = re.compile(r"<\|[A-Za-z0-9_]+\|>")
_HEADER_MAX = 64              # a tool name is short and has no space: longer text after the header is prose
TOOL_MAX = 1 << 20            # the most of a tool block held while its JSON is read
_UNUSED = "<|unused"


def _is_marker(tag: str) -> bool:
    """A tag the model's own tokenizer writes: one of its markers, or one of its `<|unused_NNNNNN|>` slots."""
    return tag in MARKERS or tag.startswith(_UNUSED)


def _could_be_marker(text: str) -> bool:
    """`text` starts at a marker's '<' and has no complete marker yet: could more text make one?"""
    if len(text) > MARKER_MAX:
        return False
    if not text.startswith("<|"):
        return "<|".startswith(text)                 # "<" may still become "<|"
    body = text[2:]
    if "<" in body or ">" in body:
        return False
    tail = body.rpartition("|")[2]                  # the name being written after the last '|'
    if "unused".startswith(tail) or tail.startswith("unused_"):
        return True                                  # <|unused_200054|> is one marker too
    return any(tag.startswith(text) for tag in MARKERS)


def tool_block_text(payload: str, header_name: str) -> tuple[str | None, str]:
    """An Inkling tool block's JSON -> (the call's name, the same call in the Qwen form OutputParser reads).

    `{"name": N, "args": {...}}` (also "arguments" or "parameters", an arguments object sent as a JSON string), with the
    name from the JSON or, when it has none, from the header (`<|message_model|>NAME<|content_invoke_tool_json|>`).
    (None, the text as written) when it is not a call, so a malformed block is shown as the text it is."""
    try:
        obj = json.loads(payload)
    except ValueError:
        try:
            obj = lenient_json(payload)
        except (ValueError, RecursionError):
            return None, payload
    if not isinstance(obj, dict):
        return None, payload
    name = obj.get("name") if isinstance(obj.get("name"), str) else ""
    name = name.strip() or header_name.strip()
    if not name or any(c in name for c in "<>\r\n"):
        return None, payload
    args = obj.get("args", obj.get("arguments", obj.get("parameters", {})))
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            return None, payload
    if args is None:
        args = {}
    if not isinstance(args, dict):
        return None, payload
    parts = [CALL_START, "\n", FUNC_START, name, ">\n"]
    for key, value in args.items():
        text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
        parts += [PARAM_START, str(key), ">\n", text, "\n", PARAM_END, "\n"]
    parts += [FUNC_END, "\n", CALL_END, "\n"]
    return name, "".join(parts)


class InklingTranslator:
    """Inkling 2's block stream -> the Qwen text OutputParser reads, a delta at a time.

    `is_callable` (OutputParser's `_callable`) decides a tool block: a call for a declared tool is a call, anything else
    is the JSON the model wrote.  `on_unread` counts a call for a tool the request did not declare, as OutputParser does.
    """

    def __init__(self, is_callable=None, on_unread=None):
        self.buf = ""                    # text received but not read yet (a marker may still be arriving)
        self.state = "start"             # start | header | thinking | text | tool | after | ended
        self.header = ""                 # the name between <|message_model|> and the block's content marker
        self.tool = ""                   # a tool block's JSON, read when the block ends
        self.visible = False             # the parser has been put in the answer's state (`</think>` was written)
        self.is_callable, self.on_unread = is_callable, on_unread

    @property
    def held(self) -> str:
        """Text held back because it may be the start of a marker."""
        return self.buf

    def feed(self, delta: str) -> str:
        self.buf += delta
        return self._run(final=False)

    def flush(self) -> str:
        """The end of the turn: whatever is held is handed over, and an open block is closed."""
        out = [self._run(final=True)]
        if self.state == "thinking":
            out.append(self._open_content())
        elif self.state == "tool":
            self._flush_tool(out)
        elif self.state == "header":
            self._flush_header(out)
        self.buf = ""
        return "".join(out)

    def _flush_header(self, out: list[str]) -> None:
        """The header's name, when nothing opened a block after it: the model wrote a bare answer."""
        header, self.header = self.header, ""
        if header.strip():
            out.append(self._open_content())
            out.append(header)
            self.state = "text"

    # ------------------------------------------------------------------------------------------------
    def _run(self, final: bool) -> str:
        out: list[str] = []
        while self.buf:
            i = self.buf.find("<")
            if i < 0:
                self._text(self.buf, out)
                self.buf = ""
                break
            if i:
                self._text(self.buf[:i], out)
                self.buf = self.buf[i:]
            if self.buf.startswith("<|"):
                m = _TAG.match(self.buf)
                if m is not None:
                    tag = m.group(0)
                    if not _is_marker(tag):
                        self._text(tag, out)         # another model's token, written into the reply: text
                        self.buf = self.buf[m.end():]
                        continue
                    self.buf = self.buf[m.end():]
                    self._marker(tag, out)
                    continue
                if not final and _could_be_marker(self.buf):
                    break                        # a marker still arriving: held, so none of it is shown
            elif not final and "<|".startswith(self.buf):
                break                            # a lone "<": it may be the start of a marker
            self._text("<", out)
            self.buf = self.buf[1:]
        return "".join(out)

    def _text(self, text: str, out: list[str]) -> None:
        if not text or self.state == "ended":
            return
        if self.state == "tool":
            self.tool += text
            if len(self.tool) > TOOL_MAX:        # not a call after all: show it as text and go on
                out.append(self._open_content())
                out.append(self.tool)
                self.tool = ""
                self.state = "text"
            return
        if self.state == "thinking":
            out.append(text)
            return
        if self.state == "header":
            self.header += text
            if len(self.header) > _HEADER_MAX or any(c in self.header for c in "\r\n ") or "\t" in self.header:
                out.append(self._open_content())     # prose, not a tool name: the answer started here
                out.append(self.header)
                self.header = ""
                self.state = "text"
            return
        if self.state in ("start", "after"):
            out.append(self._open_content())          # an answer written without the block markers
            if self.state == "after" and not text.strip():
                return                                # the layout between two blocks
            self.state = "text"
        out.append(text)

    def _marker(self, tag: str, out: list[str]) -> None:
        if self.state == "ended" or tag.startswith(_UNUSED):
            return
        if tag == MESSAGE_MODEL:
            if self.state == "thinking":
                out.append(self._open_content())
            elif self.state == "tool":
                self._flush_tool(out)
            self.state, self.header = "header", ""     # a name left by an earlier header was metadata: dropped
        elif tag in (MESSAGE_USER, MESSAGE_SYSTEM, MESSAGE_TOOL):
            # another turn's role header: the model is writing the conversation, not this reply
            if self.state == "tool":
                self._flush_tool(out)
            elif self.state == "header":
                self.header = ""
            self.state = "ended"
        elif tag == CONTENT_THINKING:
            if self.state == "tool":
                self._flush_tool(out)
            self.header = ""
            self.state = "text" if self.visible else "thinking"
        elif tag == CONTENT_TEXT:
            if self.state == "tool":
                self._flush_tool(out)
            self.header = ""
            out.append(self._open_content())
            self.state = "text"
        elif tag == CONTENT_INVOKE_TOOL_JSON:
            if self.state == "thinking":
                out.append(self._open_content())
            elif self.state == "tool":
                self._flush_tool(out)
            self.state, self.tool = "tool", ""
        elif tag in (CONTENT_INVOKE_TOOL_TEXT, CONTENT_TOOL_ERROR, CONTENT_XML):
            if self.state == "tool":
                self._flush_tool(out)
            self.header = ""
            out.append(self._open_content())
            self.state = "text"
        elif tag == CONTENT_IMAGE:
            # the template writes `<|content_image|><|unused_NNNNNN|><|end_message|>` for a picture, which nothing here
            # can draw: the marker is dropped and any text of its block is kept as the answer's
            self.header = ""
            out.append(self._open_content())
            self.state = "text"
        elif tag in (END_MESSAGE, CONTENT_END_SAMPLING):
            if self.state == "thinking":
                out.append(self._open_content())
            elif self.state == "tool":
                self._flush_tool(out)
            elif self.state == "header":
                self._flush_header(out)
            self.state = "ended" if tag == CONTENT_END_SAMPLING else "after"
        elif tag == END_OF_TEXT:
            self.state = "ended"
        # BEGIN_OF_TEXT and the unused ids: dropped here, nothing to do

    def _open_content(self) -> str:
        """The text that ends the reasoning and starts the answer, once: `</think>` in front of the first answer text.

        The newline after the tag matters: OutputParser treats a `</think>` right after a quote or a backtick (#537) as
        the model quoting the tag, and only a line break after it settles that it is the end."""
        if self.visible:
            return ""
        self.visible = True
        return THINK_END

    def _flush_tool(self, out: list[str]) -> None:
        payload, self.tool = self.tool.strip(), ""
        out.append(self._open_content())
        name, text = tool_block_text(payload, self.header)
        self.header = ""
        if name is not None and self.is_callable is not None and not self.is_callable(name):
            if self.on_unread is not None:
                self.on_unread(name)
            name, text = None, payload
        if text:
            out.append(text)
        self.state = "after"


class InklingOutputParser(OutputParser):
    """OutputParser for Inkling 2: its typed blocks are the reasoning, the answer and the calls they name.

    The parser itself always runs in its thinking mode - the model may think even when the request asked for none -
    and the reasoning is left out of the events then; a turn that gave no answer hands its thinking over as the answer
    (as serve/dsml.py does), so a client never gets an empty reply."""

    def __init__(self, *args, thinking: bool = True, **kwargs):
        super().__init__(*args, thinking=True, **kwargs)
        self.thinking_wanted = thinking
        self.inkling = InklingTranslator(self._callable, self._unread)
        self.reasoning_text: list[str] = []
        self.answered = False

    def _unread(self, name: str) -> None:
        self.unread += 1
        if len(self.unread_names) < 5:
            self.unread_names.append(name[:80])

    def _watch(self, events: list[Event]) -> list[Event]:
        out = []
        for ev in events:
            if ev.kind == "reasoning":
                if ev.text:
                    self.reasoning_text.append(ev.text)
                if not self.thinking_wanted:
                    continue                    # the request asked for no thinking: it is not shown
            elif ev.kind in ("tool_start", "tool_call") or (ev.kind == "content" and (ev.text or "").strip()):
                self.answered = True
            out.append(ev)
        return out

    def feed(self, delta: str):
        return self._watch(super().feed(self.inkling.feed(delta)))

    def finish(self, reason: str | None = None):
        rest = self.inkling.flush()
        out = self._watch(super().feed(rest) if rest else [])
        out += self._watch(super().finish(reason))
        text = "".join(self.reasoning_text).strip()
        if reason in (None, "stop") and text and not self.answered:
            # the turn ended inside its thinking with no answer: the text IS the answer (a streaming client gets it
            # twice, once as reasoning and once as content; the non-streaming collectors drop the identical reasoning)
            self.answered = True
            out.append(Event("content", text))
        if text and not self.thinking_wanted:
            # the thinking was not shown at all, so there is no copy for the collectors to drop: the reasoning events
            # above were filtered out, not sent
            self.reasoning_text = []
        return out

    @property
    def clean(self) -> bool:
        """No tag or marker held anywhere: a clean point to close the thinking at."""
        return not self.buf and not self.inkling.held


def to_inkling_force(force: str | None) -> str | None:
    """forced_call's opening of a call in the Qwen form -> the same opening in Inkling 2's spelling.

    `<tool_call>\\n<function=NAME>\\n` -> `NAME<|content_invoke_tool_json|>`.  No model header goes in front of it: the
    prompt the server wrote already ends with `<|message_model|>` (the template's generation prompt), and the thinking
    budget's wrap-up (REASONING_WRAP_UP) opens one where the header is wanted."""
    if not force:
        return force
    marker = "<function="
    at = force.find(marker)
    name = force[at + len(marker):] if at >= 0 else ""
    name = name.split(">", 1)[0].split("\n", 1)[0].strip()
    return f"{name}{CONTENT_INVOKE_TOOL_JSON}"
