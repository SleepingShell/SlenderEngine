"""The chat templates' Jinja dialect: the tags, filters and helpers transformers gives a chat template.

A template from the Hub is written for transformers' apply_chat_template, not for plain Jinja.  Inkling 2 Mini's wraps
its assistant turn in `{% generation %}...{% endgeneration %}` (the block transformers reads the assistant's tokens
from), which plain Jinja refuses with "Encountered unknown tag 'generation'" at start-up.  These tests pin the block's
passthrough semantics and keep the render of the templates already in service byte for byte as it was.

    python -m unittest serve.test_chat_template -v
"""
from __future__ import annotations

import json
import os
import unittest
from pathlib import Path

from serve.frontend import ChatTemplate, chat_template_globals, template_environment

ROOT = Path(__file__).resolve().parents[1]
QWEN = ROOT / "serve" / "chat_template.jinja"
DS41 = ROOT / "serve" / "fixtures" / "deepseek41" / "chat_template.jinja"
QWEN_GOLDEN = ROOT / "serve" / "chat_golden.json"
DS41_GOLDEN = ROOT / "serve" / "fixtures" / "deepseek41" / "golden.json"

# The model's own template, exported with its tokenizer (run-inkling.bat's model).  The pack lives outside the repo:
# STRATA_INKLING_TOKENIZER names it, else the sibling data folder setup.py uses is looked for, else the tests skip.

def _inkling_pack() -> Path:
    candidates = [os.environ.get("STRATA_INKLING_TOKENIZER"),
                  ROOT.parent / "Strata-data" / "models" / "inkling2-mini" / "tokenizer",
                  ROOT.parent / "Strata-data" / "packs" / "inkling2-mini" / "tokenizer"]
    for candidate in candidates:
        if candidate and (Path(candidate) / "chat_template.jinja").exists():
            return Path(candidate)
    return Path(candidates[-1])


INKLING = _inkling_pack()


class GenerationBlock(unittest.TestCase):
    """`{% generation %}` renders its body and nothing else, wherever the template puts it."""

    def render(self, source: str, **kwargs) -> str:
        env = template_environment()
        return env.from_string(source).render(**kwargs)

    def test_the_body_is_rendered_in_place(self):
        for source in ("a{% generation %}b{% endgeneration %}c",
                       "a{%- generation -%}b{%- endgeneration -%}c",
                       "{% generation %}b{% endgeneration %}",
                       "{% generation %}{{ 1 + 1 }}{% endgeneration %}"):
            with self.subTest(source=source):
                self.assertIn("b" if "1 + 1" not in source else "2", self.render(source))

    def test_the_block_takes_the_tag_option_like_any_tag(self):
        # `{%- generation -%}` (Inkling 2 Mini's spelling) trims on both sides, and the text outside stays untouched
        self.assertEqual(self.render("a \n {%- generation -%} b {%- endgeneration -%} \n c"), "abc")

    def test_the_body_may_hold_any_template_code(self):
        source = ("{% generation %}{% for m in messages %}{{ m.role }}:{{ m.content }};{% endfor %}"
                  "{% endgeneration %}")
        self.assertEqual(self.render(source, messages=[{"role": "user", "content": "hi"}]),
                         "user:hi;")

    def test_many_blocks_and_nesting(self):
        self.assertEqual(self.render("{% generation %}a{% endgeneration %}"
                                     "{% generation %}b{% endgeneration %}"), "ab")
        self.assertEqual(self.render("{% generation %}{% generation %}x"
                                     "{% endgeneration %}{% endgeneration %}"), "x")

    def test_a_block_inside_a_macro_and_a_loop(self):
        source = ("{% macro turn(x) %}{% generation %}<{{ x }}>{% endgeneration %}{% endmacro %}"
                  "{% for x in items %}{{ turn(x) }}{% endfor %}")
        self.assertEqual(self.render(source, items=[1, 2]), "<1><2>")

    def test_an_unclosed_block_is_a_template_error(self):
        import jinja2
        with self.assertRaises(jinja2.exceptions.TemplateSyntaxError):
            self.render("{% generation %}a")

    def test_the_closing_tag_on_its_own_is_unknown(self):
        import jinja2
        with self.assertRaises(jinja2.exceptions.TemplateSyntaxError):
            self.render("{% endgeneration %}")


class Helpers(unittest.TestCase):
    """transformers' globals beside Jinja's own, and the sandbox kept."""

    def test_strftime_now_formats_the_current_time(self):
        import re
        out = chat_template_globals()["strftime_now"]("%Y-%m-%d")
        self.assertRegex(out, re.compile(r"^\d{4}-\d{2}-\d{2}$"))

    def test_namespace_shape_and_sandbox(self):
        env = template_environment()
        self.assertEqual(env.from_string("{% set n = namespace(v=1) %}{% set n.v = n.v + 1 %}{{ n.v }}").render(), "2")
        # the sandbox is not opened by the extension: an attribute that reaches a type or a method is refused, and an
        # attribute it will not resolve renders empty rather than handing the template the object
        import jinja2
        for source in ("{{ ''.__class__.__mro__[1].__subclasses__() }}", "{{ [].append(1) }}",
                       "{{ 'x'.__class__.__base__ }}"):
            with self.subTest(source=source):
                with self.assertRaises(jinja2.exceptions.SecurityError):
                    env.from_string(source).render()
        self.assertEqual(env.from_string("{{ ''.__class__ }}").render(), "")      # undefined, never the type

    def test_the_environment_matches_transformers(self):
        env = template_environment()
        self.assertTrue(env.trim_blocks and env.lstrip_blocks)
        names = {ext.__class__.__name__ for ext in env.extensions.values()} | set(env.extensions)
        self.assertIn("GenerationBlock", names)
        self.assertTrue(any("loopcontrols" in n or n == "LoopControlExtension" for n in names))


class InklingTemplate(unittest.TestCase):
    """Inkling 2 Mini's template compiles (it did not: the `generation` tag) and renders its turn as written."""

    @classmethod
    def setUpClass(cls):
        if not (INKLING / "chat_template.jinja").exists():
            raise unittest.SkipTest(f"{INKLING / 'chat_template.jinja'} not found (set STRATA_INKLING_TOKENIZER)")
        cls.tpl = ChatTemplate(INKLING / "chat_template.jinja")

    def test_the_assistant_turn_between_the_generation_tags_is_rendered(self):
        prompt = self.tpl.render([
            {"role": "user", "content": "What is 2+2?"},
            {"role": "assistant", "content": "4", "reasoning_content": "2 + 2 = 4."},
            {"role": "user", "content": "and 3+3?"}])
        self.assertIn("<|message_model|><|content_thinking|>2 + 2 = 4.<|end_message|>"
                      "<|message_model|><|content_text|>4<|end_message|><|content_model_end_sampling|>", prompt)
        # the next user turn follows the assistant's end-of-sampling marker, in order
        self.assertLess(prompt.index("<|content_model_end_sampling|>"), prompt.index("<|message_user|><|content_text|>and 3+3?"))
        self.assertNotIn("generation", prompt)

    def test_the_effort_turn_opens_the_prompt(self):
        prompt = self.tpl.render([{"role": "user", "content": "hi"}])
        self.assertTrue(prompt.startswith("<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>"))

    def test_an_assistant_turn_with_a_call_renders_inside_the_block(self):
        prompt = self.tpl.render([
            {"role": "user", "content": "run it"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "call_1", "function": {"name": "run", "arguments": {"b": 2, "a": 1}}}]}])
        self.assertIn('<|message_model|>run<|content_invoke_tool_json|>'
                      '{"name":"run","args":{"a":1,"b":2}}<|end_message|>', prompt)
        self.assertTrue(prompt.endswith("<|content_model_end_sampling|>"))

    def test_a_template_error_is_a_request_error(self):
        from serve.frontend import TemplateRequestError
        for messages, needle in (([{"role": "bogus", "content": "x"}], "Unknown message role"),
                                 ([{"role": "user", "content": [{"type": "audio", "audio_url": "a.wav"}]}],
                                  "does not accept audio")):
            with self.subTest(needle=needle):
                with self.assertRaises(TemplateRequestError) as caught:
                    self.tpl.render(messages)
                self.assertIn(needle, str(caught.exception))

    def test_tools_declare_and_render(self):
        tools = [{"type": "function", "function": {"name": "run", "description": "Run a command",
                                                   "parameters": {"type": "object", "properties": {}}}}]
        prompt = self.tpl.render([{"role": "user", "content": "hi"}], tools=tools)
        self.assertIn('"name":"run"', prompt)
        self.assertIn("tool_declare", prompt)


class InServiceTemplatesUnchanged(unittest.TestCase):
    """The templates this server already serves render exactly as before the extension: Jinja's block and variable
    syntax, trimming and the sandbox are the same, and the block is only added to an environment that never sees the
    tag in them.  The goldens are the packs' own (rendered by transformers and llama.cpp on the check-in machine)."""

    def test_qwen_golden(self):
        tpl = ChatTemplate(QWEN)
        cases = json.loads(QWEN_GOLDEN.read_text(encoding="utf-8"))
        self.assertEqual(len(cases), 10)
        for case in cases:
            kwargs = {k: v for k, v in case.items()
                      if k in ("add_generation_prompt", "enable_thinking", "reasoning_effort")}
            with self.subTest(case=case["name"]):
                if case["error"]:
                    self.skipTest("the golden records a refusal")     # not one of the pack's ten usable cases
                self.assertEqual(tpl.render(case["messages"], tools=case.get("tools"), **kwargs), case["hf"])

    def test_deepseek_golden(self):
        from serve.frontend import openai_to_messages
        tpl = ChatTemplate(DS41)
        cases = json.loads(DS41_GOLDEN.read_text(encoding="utf-8"))
        self.assertTrue(cases)
        for case in cases:
            messages, tools, kwargs = openai_to_messages(case["request"])
            with self.subTest(case=case["id"] + " " + case["mode"]):
                self.assertEqual(tpl.render(messages, tools=tools, **kwargs), case["text"])

    def test_a_template_without_the_tag_has_an_identical_output(self):
        # the extension is inert: the same source renders the same text through Jinja's own environment
        import jinja2
        plain = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
        source = "{% for m in messages %}{{ m.role }}:{{ m.content | upper }}\n{% endfor %}"
        messages = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]
        self.assertEqual(template_environment().from_string(source).render(messages=messages),
                         plain.from_string(source).render(messages=messages))


if __name__ == "__main__":
    unittest.main()
