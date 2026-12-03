from types import SimpleNamespace

import pytest

from agent.llm_client import GeminiAdapter, GroqAdapter, LLMError, _status_code


def _response(*, decision="NO_CHANGE", candidates=None, usage=True):
    arguments = {
        "decision": decision,
        "diagnosis": "The plan shows no bounded rewrite opportunity.",
        "evidence": ["The supplied plan is the retrieved evidence."],
        "candidates": candidates or [],
        "uncertainties": [],
    }
    return SimpleNamespace(
        function_calls=[SimpleNamespace(name="submit_diagnosis", args=arguments)],
        usage_metadata=SimpleNamespace(prompt_token_count=120, candidates_token_count=40, total_token_count=160) if usage else None,
        response_id="response-123",
        model_version="gemini-3.8-flash",
    )


class FakeModels:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def generate_content(self, **kwargs):
        self.requests.append(kwargs)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def test_manual_function_call_returns_arguments_metadata_and_tokens():
    models = FakeModels([_response()])
    adapter = GeminiAdapter(api_key="test-only", client=SimpleNamespace(models=models), model="gemini-3.8-flash")
    result = adapter.diagnose("retrieved evidence")
    assert result.function_name == "submit_diagnosis"
    assert result.arguments["decision"] == "NO_CHANGE"
    assert result.token_usage == {"input": 120, "output": 40, "total": 160}
    assert result.response_id == "response-123"
    request = models.requests[0]
    assert request["model"] == "gemini-3.8-flash"
    assert request["config"].tool_config.function_calling_config.mode == "ANY"


def test_missing_usage_is_recorded_as_null():
    models = FakeModels([_response(usage=False)])
    result = GeminiAdapter(api_key="test-only", client=SimpleNamespace(models=models)).diagnose("evidence")
    assert result.token_usage is None


def test_rate_limit_retries_once_and_records_attempts(monkeypatch):
    class RateLimited(Exception):
        code = 429

    monkeypatch.setattr("agent.llm_client.time.sleep", lambda _seconds: None)
    models = FakeModels([RateLimited(), _response()])
    result = GeminiAdapter(api_key="test-only", client=SimpleNamespace(models=models)).diagnose("evidence")
    assert len(result.attempts) == 2
    assert result.attempts[0]["error_code"] == "RATE_LIMITED"
    assert result.attempts[1]["status"] == "OK"


def test_provider_503_is_reported_as_busy_after_retry(monkeypatch):
    class ServerUnavailable(Exception):
        code = 503

    monkeypatch.setattr("agent.llm_client.time.sleep", lambda _seconds: None)
    models = FakeModels([ServerUnavailable(), ServerUnavailable()])
    with pytest.raises(LLMError) as error:
        GeminiAdapter(api_key="test-only", client=SimpleNamespace(models=models)).diagnose("evidence")
    assert error.value.code == "BUSY"
    assert [attempt["provider_status_code"] for attempt in error.value.attempts] == [503, 503]


def test_missing_key_returns_configuration_error(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(LLMError, match="GEMINI_API_KEY"):
        GeminiAdapter(api_key="")


def test_malformed_response_does_not_become_free_text_diagnosis():
    models = FakeModels([SimpleNamespace(function_calls=[], usage_metadata=None)])
    with pytest.raises(LLMError) as error:
        GeminiAdapter(api_key="test-only", client=SimpleNamespace(models=models)).diagnose("evidence")
    assert error.value.code == "MODEL_PROTOCOL_ERROR"


def _groq_response():
    args = '{"decision":"NO_CHANGE","diagnosis":"No bounded rewrite.","evidence":["plan"],"candidates":[],"uncertainties":[]}'
    function = SimpleNamespace(name="submit_diagnosis", arguments=args)
    message = SimpleNamespace(tool_calls=[SimpleNamespace(function=function)])
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message)],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        model="openai/gpt-oss-120b",
        id="groq-response-1",
        _request_id="groq-request-1",
        headers={"retry-after": "2", "x-ratelimit-remaining-requests": "7"},
    )


class _GroqCompletions:
    def __init__(self, responses):
        self.responses = list(responses)

    def create(self, **kwargs):
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def _groq_client(responses):
    return SimpleNamespace(chat=SimpleNamespace(completions=_GroqCompletions(responses)))


def _provider_error(status, *, code="rate_limit_exceeded", body=None, headers=None, message="provider failure"):
    error = RuntimeError(message)
    error.status_code = status
    error.code = code
    error.body = body or {"error": {"type": "rate_limit_error", "code": code, "message": message}}
    error.response = SimpleNamespace(status_code=status, headers=headers or {"retry-after": "3", "x-request-id": "provider-123"})
    error.request_id = "provider-123"
    return error


def test_status_code_prefers_numeric_status_over_provider_code():
    error = _provider_error(429, code="rate_limit_exceeded")
    assert _status_code(error) == 429


def test_groq_rate_limit_honors_retry_after_and_preserves_diagnostics(monkeypatch):
    delays = []
    monkeypatch.setattr("agent.llm_client.time.sleep", delays.append)
    adapter = GroqAdapter(api_key="test-only", client=_groq_client([_provider_error(429), _groq_response()]))
    result = adapter.diagnose("evidence")
    assert result.attempts[0]["error_code"] == "RATE_LIMIT_ERROR"
    assert result.attempts[0]["provider_status_code"] == 429
    assert result.attempts[0]["diagnostics"]["provider_request_id"] == "provider-123"
    assert delays == [3.0]
    assert result.diagnostics["provider_request_id"] == "groq-request-1"
    assert result.attempts[-1]["provider_headers"]["retry-after"] == "2"


def test_groq_authentication_error_is_not_retried(monkeypatch):
    delays = []
    monkeypatch.setattr("agent.llm_client.time.sleep", delays.append)
    adapter = GroqAdapter(api_key="test-only", client=_groq_client([_provider_error(401, code="invalid_api_key")]))
    with pytest.raises(LLMError) as error:
        adapter.diagnose("evidence")
    assert error.value.code == "MODEL_ERROR"
    assert len(error.value.attempts) == 1
    assert delays == []


def test_groq_daily_quota_is_deferred_without_repeated_retry(monkeypatch):
    delays = []
    monkeypatch.setattr("agent.llm_client.time.sleep", delays.append)
    error_response = _provider_error(429, code="quota_exceeded", body={"error": {"type": "daily_quota_exceeded", "code": "RPD", "message": "daily quota exhausted; reset tomorrow"}}, headers={"x-ratelimit-reset-requests": "1d"}, message="Bearer super-secret")
    adapter = GroqAdapter(api_key="test-only", client=_groq_client([error_response]))
    with pytest.raises(LLMError) as error:
        adapter.diagnose("Bearer super-secret evidence")
    assert error.value.code == "RATE_LIMIT_ERROR"
    assert len(error.value.attempts) == 1
    assert error.value.attempts[0]["deferred"] is True
    assert "super-secret" not in error.value.attempts[0]["diagnostics"]["message"]
    assert delays == []


def test_groq_429_billing_url_remains_retryable(monkeypatch):
    delays = []
    monkeypatch.setattr("agent.llm_client.time.sleep", delays.append)
    error_response = _provider_error(429, body={"error": {"type": "tokens", "code": "rate_limit_exceeded", "message": "TPM limit; see https://console.groq.com/settings/billing"}}, headers={"retry-after": "2", "x-ratelimit-remaining-tokens": "10", "x-ratelimit-reset-tokens": "3s"})
    result = GroqAdapter(api_key="test-only", client=_groq_client([error_response, _groq_response()])).diagnose("evidence")
    assert result.attempts[0]["error_code"] == "RATE_LIMIT_ERROR"
    assert delays == [2.0]


def test_genuine_billing_error_is_permanent(monkeypatch):
    delays = []
    monkeypatch.setattr("agent.llm_client.time.sleep", delays.append)
    error_response = _provider_error(402, code="billing_error", body={"error": {"type": "billing", "code": "billing_error", "message": "payment required"}})
    with pytest.raises(LLMError) as error:
        GroqAdapter(api_key="test-only", client=_groq_client([error_response])).diagnose("evidence")
    assert error.value.attempts[0]["provider_status_code"] == 402
    assert len(error.value.attempts) == 1
    assert delays == []


def test_token_limit_wait_uses_reset_window_when_longer_than_retry_after(monkeypatch):
    delays = []
    monkeypatch.setattr("agent.llm_client.time.sleep", delays.append)
    error_response = _provider_error(429, body={"error": {"type": "tokens", "code": "rate_limit_exceeded", "message": "Used 7900, Requested 500"}}, headers={"retry-after": "2", "x-ratelimit-remaining-tokens": "100", "x-ratelimit-reset-tokens": "7s"}, message="Used 7900, Requested 500")
    result = GroqAdapter(api_key="test-only", client=_groq_client([error_response, _groq_response()])).diagnose("evidence")
    assert result.attempts[0]["token_capacity_wait_seconds"] == 7.0
    assert delays == [7.0]
