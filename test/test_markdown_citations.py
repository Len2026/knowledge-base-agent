"""离线 Markdown 引用边界、严格快照与已提交结果。"""

import pytest
from test_business_diagnostics import run as run
from test_business_index import lab as lab
from test_business_release import site as site
from test_sse_api import _events, _replayed
from test_sse_protocol import _result, _stream, _texts
from test_stage3_integration import block_network as block_network
from test_stage6_api import SECRET
from test_stage6_integration import _body, _create, _status, _url
from test_stage7_personal_integration import _POS, _case, _Personal
from test_stage7_sse_integration import _rejected

from knowledge_base_agent.agent import citations
from knowledge_base_agent.api.sse import StreamProtocolError
from knowledge_base_agent.core.exceptions import AgentError

_FENCED = "正文 [S1]\n\n```ts\nconst label = '[S2]';\n```"


@pytest.mark.parametrize(
    "answer",
    [
        _FENCED,
        "```\n[S2]\n```\n\n正文 [S1]",
        "> ~~~text\r\n> [S2]\r\n> ~~~\r\n\r\n正文 [S1]",
        "正文 [S1]\n\n    [S2]",
        "正文 [S1]，示例 ``a ` [S2]``",
        "正文 [S1]&#93; 和 &#91;[S1]",
        "正文 [S1]，查看 [示例 [S2]](data:text/plain,example)",
        "正文 [S1]，查看 [示例 [S2] 说明](https://example.org/page)",
        "[相关 **[S2]** 资料][note]，正文 [S1]\n\n[note]: /example",
        "[S2][] 和 [S2]，正文 [S1]\n\n[S2]: /example",
        r"示例 \[S2] \[S2\] [S2\] \\[S2] 正文 [S1]",
        "示例 &#91;S2] &#x5B;S2&#93; &lbrack;S2&rbrack; [S&#50;] 正文 [S1]",
        r"正文 \*[S1]&amp;[S1]，示例 &#91;S2\]",
        "正文 [S1]\n\n~~~\n[S2] [S9]",
        "正文 [S1]，`[S9]` 和 [示例 [S0]](/doc)",
    ],
)
def test_only_original_prose_can_supply_refs(answer: str) -> None:
    assert citations.scan_citations(answer) == (("S1",), True)
    assert "".join(_texts(_result(answer, 1), searched=True)) == answer


def test_first_use_across_markup_and_unresolved_labels() -> None:
    answer = "`[S1]` **[S2]** 后文 [S1][S2]，~~[S5]~~ [S1]"
    assert citations.scan_citations(answer) == (("S2", "S1", "S5"), True)
    assert "".join(_texts(_result(answer, 2, 1, 5), searched=True)) == answer


@pytest.mark.parametrize(
    "bad", ["[S0]", "[S6]", "[S01]", "[s2]", "［Ｓ２］", "[S\u200b2]", "[[S2]]", "[S2"]
)
def test_malformed_prose_after_code_is_still_rejected(bad: str) -> None:
    answer = _FENCED + "\n\n" + bad
    with pytest.raises(AgentError) as error:
        citations.scan_citations(answer)
    assert error.value.code == "AGENT_INVALID_CITATION"
    with pytest.raises(StreamProtocolError):
        _texts(_result(answer, 1), searched=True)


@pytest.mark.parametrize(
    ("answer", "refs"),
    [
        (_FENCED, (1, 2)),
        (_FENCED, (2,)),
        ("回答 [S1] `[S3]` [S2]", (1,)),
        ("回答 [S2] `[S3]` [S1]", (1, 2)),
        ("`[S1]`", (1,)),
        ("[S1] &#91;S2]", (1,)),
    ],
)
def test_inconsistent_snapshot_rejected_before_iterator(answer: str, refs: tuple[int, ...]) -> None:
    result = _result(answer, *refs)
    stream = _stream(result)
    stream.start()
    stream.tool_start()
    stream.tool_end("hits")
    with pytest.raises(StreamProtocolError):
        stream.complete(result)


def test_parser_failure_never_falls_back_to_regex(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(answer: str) -> None:
        raise ValueError(SECRET)

    monkeypatch.setattr(citations._MARKDOWN, "parse", fail)
    with pytest.raises(AgentError) as error:
        citations.scan_citations(_FENCED)
    assert error.value.code == "AGENT_INVALID_CITATION" and SECRET not in str(error.value)
    with pytest.raises(StreamProtocolError) as protocol:
        _texts(_result(_FENCED, 1), searched=True)
    assert SECRET not in str(protocol.value)


@_case
async def test_fenced_example_completes_with_one_committed_source(flow: _Personal) -> None:
    flow.activate()
    flow.evidence(_FENCED)
    body = _body(_POS)
    async with flow.open() as client:
        sid = await _create(client)
        url = _url(sid) + "/stream"
        events = _events(await client.post(url, json=body))
        assert [name for name, _ in events] == [
            "start",
            "tool_start",
            "tool_end",
            "delta",
            "completed",
        ]
        result = events[-1][1]["result"]
        assert result["answer"] == events[3][1]["text"] == _FENCED
        assert [source["ref"] for source in result["sources"]] == ["S1"]
        assert (await _status(client, sid, body))["result"] == result
        _replayed(await client.post(url, json=body), result)
    assert flow.site.r.models.queries == [_POS]


@_case
async def test_examples_alone_cannot_authorize_an_uncited_answer(flow: _Personal) -> None:
    flow.activate()
    flow.evidence(SECRET + r" `[S1]` [示例 [S1]](/note) \[S1] &#91;S1]")
    await _rejected(flow, "AGENT_INVALID_CITATION", ["tool_start", "tool_end"])


@_case
async def test_invalid_prose_after_example_withholds_all_deltas(flow: _Personal) -> None:
    flow.activate()
    flow.evidence(SECRET * 10 + _FENCED + "\n\n正文 [S9]")
    await _rejected(flow, "AGENT_INVALID_CITATION", ["tool_start", "tool_end"])
