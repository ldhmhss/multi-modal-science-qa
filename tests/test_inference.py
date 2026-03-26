from __future__ import annotations

from src.inference import LocalModelClient, build_prompt
from src.mcp_tools import ModelInferenceService, mcp_model_inference
from src.schemas import PromptBuildRequest


def test_prompt_builder_need1() -> None:
    prompt = build_prompt(
        PromptBuildRequest(
            need_type="need1",
            payload={
                "user_standard_question": "这些州中哪一个最靠北？",
                "retrieved_parent_content": "question/lecture/solution block",
            },
        )
    )
    assert "【用户标准化提问】" in prompt
    assert "【检索到的父块内容】" in prompt


def test_mcp_model_inference_stub_mode() -> None:
    service = ModelInferenceService(client=LocalModelClient(mode="stub"))
    response = mcp_model_inference(
        {
            "prompt": "【用户标准化提问】：测试题\n【任务要求】：输出答案",
            "max_length": 128,
            "temperature": 0.3,
        },
        service=service,
    )
    assert response["code"] == 200
    assert "Fallback推理" in (response.get("inference_result") or "")
